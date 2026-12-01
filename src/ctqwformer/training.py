"""Validation-selected graph classification with an independent outer holdout."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from .config import validate_config
from .data import dataset_fingerprint, make_splits
from .model import CTQWFormer


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def source_manifest():
    root = Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))}


@torch.no_grad()
def evaluate(model, graphs, device, batch_size):
    model.eval()
    total_loss, correct, count = 0., 0, 0
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        logits = model(batch)
        labels = batch.y.view(-1).long()
        total_loss += F.cross_entropy(logits, labels, reduction='sum').item()
        correct += int((logits.argmax(-1) == labels).sum())
        count += labels.numel()
    if not count:
        raise ValueError('Cannot evaluate an empty split')
    return total_loss / count, correct / count


def run_training(dataset, config, output, fold_indices=None):
    """Train fresh models per outer fold. Refuse to overwrite any existing run."""
    validate_config(config)
    config = deepcopy(config)
    config['dataset']['root'] = str(config['dataset']['root'])
    settings = config['training']
    labels = []
    for index, graph in enumerate(dataset):
        label = getattr(graph, 'y', None)
        if not isinstance(label, torch.Tensor) or label.numel() != 1 or label.dtype == torch.bool:
            raise ValueError(f'Graph {index} requires one finite integer class label')
        value = label.item()
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value != int(value):
            raise ValueError(f'Graph {index} requires one finite integer class label')
        labels.append(int(value))
    classes = sorted(set(labels))
    if classes != list(range(len(classes))):
        raise ValueError('Graph labels must be contiguous integers starting at zero')
    widths = {graph.x.shape[1] for graph in dataset}
    if len(widths) != 1:
        raise ValueError('All graphs must have the same node feature width')
    input_dim = widths.pop()
    splits = make_splits(labels, folds=settings['folds'], seed=settings['seed'], val_fraction=settings['val_fraction'])
    selected = list(range(len(splits))) if fold_indices is None else list(fold_indices)
    if not selected or len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < len(splits) for i in selected):
        raise ValueError('fold_indices must contain unique, valid zero-based fold numbers')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing run: {output}')
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if settings['device'] == 'auto' else settings['device']
    torch.device(device)  # fail before creating artifacts for malformed device strings
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    torch.set_num_threads(settings['threads'])
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = dataset_fingerprint(dataset)
    save_json(output / 'config.json', config)
    save_json(output / 'splits.json', splits)
    manifest = source_manifest()
    save_json(output / 'source_manifest.json', manifest)
    save_json(output / 'environment.json', {
        'torch': str(torch.__version__), 'device': str(device),
        'cuda_version': torch.version.cuda, 'numpy': np.__version__,
        'python': platform.python_version(),
        'torch_geometric': __import__('torch_geometric').__version__,
        'scikit_learn': __import__('sklearn').__version__,
        'pyyaml': __import__('yaml').__version__,
        'note': 'Seeds do not guarantee bitwise equivalence across devices or library versions.',
    })
    rows = []
    for fold in selected:
        seed_everything(settings['seed'] + fold)
        split = splits[fold]
        train = [dataset[i] for i in split['train']]
        val = [dataset[i] for i in split['val']]
        test = [dataset[i] for i in split['test']]
        model = CTQWFormer(input_dim, len(classes), **config['model']).to(device)
        # Optional dynamics networks consume initialization RNG. Reset here so
        # equal-shape fixed/learned cells share stochastic training masks.
        seed_everything(settings['seed'] + fold)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=3)
        loader = DataLoader(train, batch_size=settings['batch_size'], shuffle=True,
                            generator=torch.Generator().manual_seed(settings['seed'] + fold))
        fold_path = output / f'fold_{fold}'
        fold_path.mkdir()
        best_loss, best_epoch, stale = float('inf'), 0, 0
        start = time.perf_counter()
        with (fold_path / 'history.jsonl').open('w', encoding='utf-8') as history:
            for epoch in range(1, settings['epochs'] + 1):
                model.train()
                loss_sum, count = 0., 0
                for batch in loader:
                    batch = batch.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(batch)
                    loss = F.cross_entropy(logits, batch.y.view(-1).long())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss at fold {fold}, epoch {epoch}')
                    loss.backward()
                    optimizer.step()
                    n = batch.y.numel()
                    loss_sum += loss.item() * n
                    count += n
                val_loss, val_accuracy = evaluate(model, val, device, settings['batch_size'])
                if not np.isfinite(val_loss):
                    raise FloatingPointError('Non-finite validation loss')
                scheduler.step(val_loss)
                history.write(json.dumps({'epoch': epoch, 'train_loss': loss_sum / count,
                                          'val_loss': val_loss, 'val_accuracy': val_accuracy,
                                          'lr': optimizer.param_groups[0]['lr']}, allow_nan=False) + '\n')
                history.flush()
                if val_loss < best_loss:
                    best_loss, best_epoch, stale = val_loss, epoch, 0
                    torch.save({'model_state': model.state_dict(), 'epoch': epoch,
                                'val_loss': best_loss, 'input_dim': input_dim, 'num_classes': len(classes),
                                'model_config': config['model']}, fold_path / 'best.pt')
                else:
                    stale += 1
                if stale >= settings['patience']:
                    break
        checkpoint = torch.load(fold_path / 'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state'])
        test_loss, test_accuracy = evaluate(model, test, device, settings['batch_size'])
        row = {'fold': fold, 'seed': settings['seed'] + fold, 'best_epoch': best_epoch,
               'best_val_loss': best_loss, 'test_loss': test_loss, 'test_accuracy': test_accuracy,
               'train_graphs': len(train), 'val_graphs': len(val), 'test_graphs': len(test),
               'epochs_completed': epoch, 'runtime_seconds': time.perf_counter() - start}
        rows.append(row)
        save_json(fold_path / 'metrics.json', row)
        print(f'Fold {fold}: epoch={best_epoch}, test_accuracy={test_accuracy:.4f}', flush=True)
    summary = {'dataset': config['dataset']['name'], 'dataset_fingerprint': fingerprint,
               'graphs': len(dataset), 'input_dim': input_dim, 'classes': len(classes),
               'folds': rows, 'requested_folds': selected, 'total_outer_folds': len(splits),
               'complete_cross_validation': len(rows) == len(splits),
               'mean_test_accuracy': float(np.mean([r['test_accuracy'] for r in rows])),
               'std_test_accuracy_ddof0': float(np.std([r['test_accuracy'] for r in rows], ddof=0)),
               'protocol': 'stratified_outer_cv_inner_validation_loss_selection',
               'status': 'complete', 'scope': 'corrected_release; historical scores are not reproduced'}
    save_json(output / 'summary.json', summary)
    return summary


def summarize_runs(root):
    """Aggregate completed child runs, retaining protocol and completeness flags."""
    root = Path(root)
    rows = []
    for path in sorted(root.rglob('summary.json')):
        entry = json.loads(path.read_text(encoding='utf-8'))
        if entry.get('status') != 'complete' or 'folds' not in entry:
            continue
        rows.append({'run': path.parent.relative_to(root).as_posix(), 'dataset': entry['dataset'],
                     'observed_folds': len(entry['folds']), 'total_outer_folds': entry['total_outer_folds'],
                     'complete_cross_validation': entry['complete_cross_validation'],
                     'mean_test_accuracy': entry['mean_test_accuracy'],
                     'std_test_accuracy_ddof0': entry['std_test_accuracy_ddof0'],
                     'dataset_fingerprint': entry['dataset_fingerprint'], 'protocol': entry['protocol']})
    plan_path = root / 'suite_plan.json'
    if plan_path.is_file():
        planned = json.loads(plan_path.read_text(encoding='utf-8'))
        expected = {entry['name'] for entry in planned['variants']}
        observed = {row['run'] for row in rows}
        missing = sorted(expected - observed)
        partial = sorted(row['run'] for row in rows if not row['complete_cross_validation'])
        save_json(root / 'aggregate_status.json', {
            'expected_variants': sorted(expected), 'completed_variants': sorted(observed),
            'missing_variants': missing, 'partial_cross_validation': partial,
            'planned_runs_completed': not missing,
            'full_cross_validation_complete': not missing and not partial,
            'scope': 'Partial metrics are retained; missing planned runs are not results.',
        })
    if not rows:
        raise ValueError(f'No completed runs under {root}')
    target = root / 'aggregate.csv'
    with target.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target, rows

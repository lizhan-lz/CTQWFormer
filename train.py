"""Train CTQWFormer on TU graph classification datasets."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from data import SUPPORTED_DATASETS, load_dataset, make_splits
from model import CTQWFormer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=SUPPORTED_DATASETS, default='MUTAG')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--output', default='outputs/train')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--fold', type=int, help='Run one zero-based fold; default: all folds')
    parser.add_argument('--val-fraction', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--weight-decay', type=float, default=0.)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--num-layers', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=.3)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--delta-t', type=float, default=1.)
    parser.add_argument('--hamiltonian-hidden-dim', type=int, default=16)
    parser.add_argument('--dynamics', choices=['ctqw', 'heat', 'rw'], default='ctqw')
    parser.add_argument('--fixed', action='store_true', help='Use fixed unit edge weights')
    parser.add_argument('--no-attention-bias', action='store_true')
    parser.add_argument('--no-sequence', action='store_true')
    parser.add_argument('--temporal-mode', choices=['gru', 'mlp', 'repeated_final'], default='gru')
    parser.add_argument('--fusion', choices=['cat', 'sum'], default='cat')
    args = parser.parse_args(argv)
    positive = ('epochs', 'batch_size', 'patience', 'threads', 'hidden_dim', 'num_layers',
                'heads', 'num_steps', 'hamiltonian_hidden_dim')
    if any(getattr(args, key) < 1 for key in positive) or args.folds < 2:
        parser.error('Counts must be positive and folds must be at least 2')
    if args.fold is not None and not 0 <= args.fold < args.folds:
        parser.error('--fold must be in [0, folds)')
    if not 0 <= args.seed < 2**32 - args.folds:
        parser.error('seed must be a nonnegative 32-bit integer with room for fold offsets')
    numbers = (args.lr, args.weight_decay, args.dropout, args.val_fraction, args.delta_t)
    if not all(np.isfinite(x) for x in numbers) or args.lr <= 0 or args.weight_decay < 0:
        parser.error('Invalid learning rate, weight decay or nonfinite parameter')
    if not 0 < args.val_fraction < 1 or not 0 <= args.dropout < 1 or args.delta_t <= 0:
        parser.error('Invalid validation fraction, dropout or time interval')
    if args.hidden_dim % args.heads:
        parser.error('hidden-dim must be divisible by heads')
    if args.dynamics == 'rw' and args.delta_t != int(args.delta_t):
        parser.error('Random-walk delta-t must be an integer hop interval')
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


@torch.no_grad()
def evaluate(model, graphs, device, batch_size):
    model.eval()
    loss, correct = 0., 0
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        logits = model(batch)
        loss += F.cross_entropy(logits, batch.y.view(-1).long(), reduction='sum').item()
        correct += int((logits.argmax(-1) == batch.y.view(-1)).sum())
    if not graphs:
        raise ValueError('Cannot evaluate an empty split')
    return loss / len(graphs), correct / len(graphs)


def run(args, dataset=None):
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output is not empty: {output}')
    dataset = load_dataset(args.dataset, args.data_root) if dataset is None else dataset
    labels = []
    for index, graph in enumerate(dataset):
        if graph.y is None or graph.y.numel() != 1 or graph.y.dtype == torch.bool:
            raise ValueError(f'Graph {index} needs one integer class label')
        value = graph.y.item()
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value != int(value):
            raise ValueError(f'Graph {index} needs one finite integer class label')
        labels.append(int(value))
    if sorted(set(labels)) != list(range(len(set(labels)))):
        raise ValueError('Class labels must be consecutive integers starting at zero')
    widths = {graph.x.size(1) for graph in dataset}
    if len(widths) != 1:
        raise ValueError('Graphs must share the same node feature width')
    input_dim, num_classes = widths.pop(), len(set(labels))
    splits = make_splits(labels, args.folds, args.seed, args.val_fraction)
    folds = range(args.folds) if args.fold is None else [args.fold]
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    torch.device(device)
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(args.threads)
    model_config = {key: getattr(args, key) for key in (
        'hidden_dim', 'num_layers', 'heads', 'dropout', 'num_steps', 'delta_t',
        'hamiltonian_hidden_dim', 'dynamics', 'temporal_mode', 'fusion')}
    model_config.update(learnable=not args.fixed, use_attention_bias=not args.no_attention_bias,
                        use_sequence_model=not args.no_sequence)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'args.json', vars(args))
    save_json(output / 'splits.json', splits)
    results = []
    for fold in folds:
        seed_everything(args.seed + fold)
        model = CTQWFormer(input_dim, num_classes, **model_config).to(device)
        seed_everything(args.seed + fold)
        train, val, test = ([dataset[i] for i in splits[fold][key]] for key in ('train', 'val', 'test'))
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed + fold))
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=3)
        best_loss, best_epoch, stale, history = float('inf'), 0, 0, []
        checkpoint = output / f'fold_{fold}.pt'
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.
            for batch in loader:
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(batch), batch.y.view(-1).long())
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch.num_graphs
            val_loss, val_accuracy = evaluate(model, val, device, args.batch_size)
            if not np.isfinite(val_loss):
                raise FloatingPointError('Nonfinite validation loss')
            scheduler.step(val_loss)
            history.append({'epoch': epoch, 'train_loss': total_loss / len(train),
                            'val_loss': val_loss, 'val_accuracy': val_accuracy})
            print(f'Fold {fold} epoch {epoch}: train_loss={total_loss / len(train):.4f} val_loss={val_loss:.4f}', flush=True)
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                torch.save({'model_state': model.state_dict(), 'input_dim': input_dim,
                            'num_classes': num_classes, 'model_config': model_config,
                            'epoch': epoch, 'val_loss': val_loss}, checkpoint)
            else:
                stale += 1
            if stale >= args.patience:
                break
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['model_state'])
        test_loss, test_accuracy = evaluate(model, test, device, args.batch_size)
        results.append({'fold': fold, 'best_epoch': best_epoch, 'val_loss': best_loss,
                        'test_loss': test_loss, 'test_accuracy': test_accuracy, 'history': history})
        print(f'Fold {fold}: test_accuracy={test_accuracy:.4f}', flush=True)
    summary = {'dataset': args.dataset, 'folds': results, 'total_folds': args.folds,
               'complete_cross_validation': len(results) == args.folds,
               'mean_accuracy': float(np.mean([r['test_accuracy'] for r in results])),
               'std_accuracy_ddof0': float(np.std([r['test_accuracy'] for r in results]))}
    save_json(output / 'results.json', summary)
    print(f"{len(results)}/{args.folds} folds: {summary['mean_accuracy']:.4f} +/- {summary['std_accuracy_ddof0']:.4f}")
    return summary


if __name__ == '__main__':
    run(parse_args())

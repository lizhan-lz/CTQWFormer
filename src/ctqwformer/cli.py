"""Command-line entry points. Data and training imports are lazy for --help."""
import argparse
import json
from pathlib import Path
import re

import yaml

from .config import load_config, merge_config


DATASETS = ('MUTAG', 'PTC_MR', 'PROTEINS', 'DD', 'IMDB-BINARY', 'IMDB-MULTI')


def configured(args):
    config = load_config(args.config)
    if args.dataset:
        config['dataset']['name'] = args.dataset
    if args.data_root:
        config['dataset']['root'] = args.data_root
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.device:
        config['training']['device'] = args.device
    return merge_config(config, {})


def expand_suite(config, suite_path, group=None):
    spec = yaml.safe_load(Path(suite_path).read_text(encoding='utf-8'))
    if not isinstance(spec, dict) or set(spec) != {'variants'} or not isinstance(spec['variants'], list):
        raise ValueError('Suite must contain a variants list')
    plans, names = [], set()
    for entry in spec['variants']:
        if not isinstance(entry, dict) or set(entry) != {'name', 'group', 'overrides'}:
            raise ValueError('Every variant requires name, group and overrides')
        name = entry['name']
        if not isinstance(name, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', name) or name in names:
            raise ValueError(f'Invalid or duplicate suite variant: {name}')
        names.add(name)
        if not isinstance(entry['overrides'], dict) or set(entry['overrides']) - {'model'}:
            raise ValueError('Paired suite overrides may change only model settings')
        if group is None or entry['group'] == group:
            variant = merge_config(config, entry['overrides'])
            plans.append({'name': name, 'group': entry['group'], 'config': variant})
    if not plans:
        raise ValueError(f'No variants selected for group {group}')
    return plans


def main(argv=None):
    parser = argparse.ArgumentParser(description='CTQWFormer corrected research release')
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo', help='Small CPU synthetic integration run; no downloads')
    demo.add_argument('--output', default='outputs/demo')
    demo.add_argument('--seed', type=int, default=42)
    download = commands.add_parser('download', help='Download TU data and verify preprocessing')
    download.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    download.add_argument('--data-root', default='data')
    for command in ('train', 'suite'):
        sub = commands.add_parser(command)
        sub.add_argument('--config', help='YAML overrides; internal defaults used when omitted')
        sub.add_argument('--dataset', choices=DATASETS)
        sub.add_argument('--data-root')
        sub.add_argument('--output', default=f'outputs/{command}')
        sub.add_argument('--epochs', type=int, help='Explicit budget override; saved in run config')
        sub.add_argument('--device', help='auto, cpu or a PyTorch CUDA device')
        sub.add_argument('--fold', type=int, action='append', help='Zero-based outer fold; repeat to select several')
        if command == 'suite':
            sub.add_argument('--suite', required=True, help='YAML ablation variants')
            sub.add_argument('--group', help='Run a single suite group')
            sub.add_argument('--dry-run', action='store_true', help='Print resolved configs without loading data')
    summary = commands.add_parser('summarize', help='Aggregate completed runs as CSV')
    summary.add_argument('root')
    args = parser.parse_args(argv)
    try:
        if args.command == 'suite':
            config = configured(args)
            plans = expand_suite(config, args.suite, args.group)
            if args.dry_run:
                print(json.dumps({'variants': plans, 'selected_folds': args.fold}, indent=2))
                return 0
        from .data import load_dataset, make_synthetic_dataset
        from .training import run_training, save_json, summarize_runs
        if args.command == 'demo':
            config = load_config()
            config['dataset']['name'] = 'SYNTHETIC'
            config['model'].update(hidden_dim=16, num_layers=1, heads=2, num_steps=2, dropout=0.)
            config['training'].update(epochs=2, folds=2, val_fraction=.25, batch_size=4,
                                      patience=2, device='cpu', seed=args.seed)
            result = run_training(make_synthetic_dataset(seed=args.seed, graphs_per_class=12), config, args.output)
            print('Synthetic integration evidence only; this is not a benchmark result.')
            print(json.dumps(result, indent=2))
        elif args.command == 'download':
            inventory = []
            for name in args.datasets:
                graphs = load_dataset(name, args.data_root)
                inventory.append({'name': name, 'graphs': len(graphs),
                                  'input_dim': int(graphs[0].x.shape[1]),
                                  'classes': len({int(g.y.item()) for g in graphs}),
                                  'max_nodes': max(int(g.num_nodes) for g in graphs)})
            print(json.dumps(inventory, indent=2))
        elif args.command == 'train':
            config = configured(args)
            data = load_dataset(config['dataset']['name'], config['dataset']['root'])
            result = run_training(data, config, args.output, fold_indices=args.fold)
            print(json.dumps(result, indent=2))
        elif args.command == 'suite':
            output = Path(args.output)
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(f'Refusing to overwrite suite: {output}')
            data = load_dataset(config['dataset']['name'], config['dataset']['root'])
            output.mkdir(parents=True, exist_ok=True)
            save_json(output / 'suite_plan.json', {'variants': plans, 'selected_folds': args.fold})
            for entry in plans:
                print(f"Running {entry['name']}", flush=True)
                run_training(data, entry['config'], output / entry['name'], fold_indices=args.fold)
            path, _ = summarize_runs(output)
            print(f'Saved {path}')
        else:
            path, rows = summarize_runs(args.root)
            report = {'path': str(path), 'runs': rows}
            status_path = Path(args.root) / 'aggregate_status.json'
            if status_path.is_file():
                report['suite_status'] = json.loads(status_path.read_text(encoding='utf-8'))
            print(json.dumps(report, indent=2))
    except (ValueError, FileExistsError, RuntimeError, OSError) as exc:
        parser.exit(2, f'ctqwformer: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

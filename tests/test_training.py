"""Integration checks for independent holdout evaluation and saved artifacts."""
import copy
import json

import pytest
import torch


def test_config_rejects_silent_protocol_changes():
    from ctqwformer.config import load_config, validate_config

    config = load_config()
    wrong = copy.deepcopy(config)
    wrong['training']['monitor'] = 'test_accuracy'
    with pytest.raises(ValueError, match='Unknown'):
        validate_config(wrong)
    wrong = copy.deepcopy(config)
    wrong['model']['hidden_dim'] = 63
    with pytest.raises(ValueError, match='heads'):
        validate_config(wrong)
    wrong = copy.deepcopy(config)
    wrong['training']['folds'] = 1
    with pytest.raises(ValueError, match='folds'):
        validate_config(wrong)


def test_training_rejects_fractional_graph_class_labels(tmp_path):
    from ctqwformer.config import load_config
    from ctqwformer.data import make_synthetic_dataset
    from ctqwformer.training import run_training

    data = make_synthetic_dataset(graphs_per_class=12)
    for graph in data:
        graph.y = torch.tensor([.2 if graph.y.item() == 0 else 1.8])
    config = load_config()
    config['training'].update(folds=2, val_fraction=.25, epochs=1)
    with pytest.raises(ValueError, match='integer'):
        run_training(data, config, tmp_path)
    assert not list(tmp_path.iterdir())


def test_fixed_and_learned_cells_start_with_same_training_randomness(tmp_path, monkeypatch):
    from ctqwformer.config import load_config
    from ctqwformer.data import make_synthetic_dataset
    import ctqwformer.training as training

    data = make_synthetic_dataset(graphs_per_class=12)
    config = load_config()
    config['model'].update(hidden_dim=8, heads=2, num_layers=1, num_steps=2)
    config['training'].update(folds=2, val_fraction=.25, epochs=1, batch_size=4)
    states = []
    factory = training.CTQWFormer

    def record_first_training_rng(*args, **kwargs):
        model = factory(*args, **kwargs)
        captured = []
        def record(module, inputs):
            if module.training and not captured:
                captured.append(True)
                states.append(torch.random.get_rng_state().clone())
        model.register_forward_pre_hook(record)
        return model

    monkeypatch.setattr(training, 'CTQWFormer', record_first_training_rng)
    for learned in (False, True):
        config['model']['learnable'] = learned
        training.run_training(data, config, tmp_path / str(learned), fold_indices=[0])
    assert len(states) == 2
    assert torch.equal(states[0], states[1])


@pytest.mark.parametrize('literal', ['false', '0', '[]', '""'])
def test_non_mapping_yaml_cannot_silently_launch_default_training(tmp_path, literal):
    from ctqwformer.config import load_config
    path = tmp_path / 'bad.yaml'
    path.write_text(literal)
    with pytest.raises(ValueError, match='mapping'):
        load_config(path)


def test_training_restores_validation_selected_checkpoint_and_tests_once(tmp_path, monkeypatch):
    from ctqwformer.config import load_config
    from ctqwformer.data import make_synthetic_dataset
    import ctqwformer.training as training

    data = make_synthetic_dataset(seed=7, graphs_per_class=12)
    config = load_config()
    config['dataset']['root'] = tmp_path / 'data'
    config['model'].update(hidden_dim=8, heads=2, num_layers=1, num_steps=2, dropout=0.)
    config['training'].update(folds=2, val_fraction=.25, epochs=2, batch_size=4, patience=2)
    observations = []
    original = training.evaluate

    def record(model, graphs, device, batch_size):
        observations.append(tuple(id(g) for g in graphs))
        return original(model, graphs, device, batch_size)

    monkeypatch.setattr(training, 'evaluate', record)
    summary = training.run_training(data, config, tmp_path, fold_indices=[0])
    split = json.loads((tmp_path / 'splits.json').read_text())[0]
    test_ids = tuple(id(data[i]) for i in split['test'])
    assert observations.count(test_ids) == 1
    record = summary['folds'][0]
    history = [json.loads(line) for line in (tmp_path / 'fold_0/history.jsonl').read_text().splitlines()]
    best = min(history, key=lambda row: row['val_loss'])
    assert record['best_epoch'] == best['epoch']
    assert record['best_val_loss'] == pytest.approx(best['val_loss'])
    checkpoint = torch.load(tmp_path / 'fold_0/best.pt', weights_only=True, map_location='cpu')
    from ctqwformer.model import CTQWFormer
    restored = CTQWFormer(data[0].x.size(1), 2, **config['model'])
    restored.load_state_dict(checkpoint['model_state'])
    restored.eval()
    _, accuracy = original(restored, [data[i] for i in split['test']], 'cpu', 4)
    assert record['test_accuracy'] == pytest.approx(accuracy)
    assert len(summary['dataset_fingerprint']) == 64
    assert (tmp_path / 'source_manifest.json').is_file()
    with pytest.raises(FileExistsError):
        training.run_training(data, config, tmp_path, fold_indices=[0])


def test_summarize_exposes_missing_planned_variants(tmp_path):
    from ctqwformer.training import save_json, summarize_runs

    save_json(tmp_path / 'suite_plan.json', {'variants': [{'name': 'first'}, {'name': 'missing'}]})
    child = tmp_path / 'first'
    child.mkdir()
    save_json(child / 'summary.json', {
        'status': 'complete', 'folds': [{'fold': 0}], 'dataset': 'SYNTHETIC',
        'total_outer_folds': 10, 'complete_cross_validation': False,
        'mean_test_accuracy': .5, 'std_test_accuracy_ddof0': 0.,
        'dataset_fingerprint': 'test-only', 'protocol': 'test-only',
    })
    path, rows = summarize_runs(tmp_path)
    assert path.is_file() and len(rows) == 1
    status = json.loads((tmp_path / 'aggregate_status.json').read_text())
    assert status['missing_variants'] == ['missing']
    assert status['partial_cross_validation'] == ['first']
    assert status['planned_runs_completed'] is False

import json

import pytest

from ctqwformer.cli import expand_suite, main
from ctqwformer.config import load_config


def test_dry_run_resolves_six_cell_dynamics_without_loading_data(capsys):
    assert main(['suite', '--suite', 'configs/ablations.yaml', '--group', 'dynamics', '--dry-run']) == 0
    plan = json.loads(capsys.readouterr().out)
    cells = {(r['config']['model']['dynamics'], r['config']['model']['learnable']) for r in plan['variants']}
    assert cells == {(d, learn) for d in ('ctqw', 'heat', 'rw') for learn in (False, True)}
    assert all(r['config']['training']['seed'] == 42 for r in plan['variants'])


def test_suite_cannot_escape_output_directory(tmp_path):
    suite = tmp_path / 'suite.yaml'
    suite.write_text('variants:\n  - name: ../outside\n    group: test\n    overrides: {}\n')
    with pytest.raises(ValueError, match='Invalid'):
        expand_suite(load_config(), suite)


def test_defaults_and_reference_yaml_match():
    assert load_config('configs/default.yaml') == load_config()


def test_suite_cannot_mislabel_loaded_dataset_or_change_paired_splits(tmp_path):
    suite = tmp_path / 'suite.yaml'
    suite.write_text('variants:\n  - name: mislabeled\n    group: test\n    overrides: {dataset: {name: DD}}\n')
    with pytest.raises(ValueError, match='model'):
        expand_suite(load_config(), suite)


def test_unselected_discrete_rw_variant_does_not_block_continuous_time_study():
    config = load_config()
    config['model']['delta_t'] = .5
    variants = expand_suite(config, 'configs/ablations.yaml', group='time')
    assert len(variants) == 6
    assert all(entry['config']['model']['delta_t'] == .5 for entry in variants)

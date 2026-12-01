# Evaluation protocol

This release uses a corrected evaluation protocol. It is not the historical protocol in which the held-out fold was consulted every epoch for best-accuracy selection.

## Dataset and split construction

Load graphs in dataset order and retain their zero-based indices. Preprocessing preserves every nonempty graph; graph-size filtering is not part of the protocol. Use the same dataset fingerprint and feature schema for paired runs.

For a configured seed and fold count:

1. Construct `StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)` from graph labels.
2. For each outer fold, reserve its held-out indices as test data.
3. Split the remaining indices with stratified `train_test_split(test_size=val_fraction, random_state=seed + fold + 1)` into training and validation, where `fold` is the zero-based outer-fold index. The inner split uses a one-based offset.
4. Save the ordered train, validation, and test indices.

The default is ten outer folds, `seed: 42`, and `val_fraction: 0.1`. The validation fraction is a fraction of the outer training partition. Splits must be disjoint and cover the dataset. If class counts cannot support the requested stratification, fail and select an explicit, documented configuration instead of silently changing the split rule.

## Training and checkpoint selection

The train split supplies gradient updates. The validation split supplies checkpoint selection and early stopping, based on strictly decreasing validation loss; a tie retains the earlier checkpoint and counts toward patience. Restore the selected checkpoint before the final evaluation of that fold's test set. Test labels must not guide epoch selection, scheduler decisions, parameter selection, or recovery choices.

Adam uses the configured learning rate and weight decay. `ReduceLROnPlateau` monitors validation loss with factor `0.5` and scheduler patience `3`. This scheduler patience is separate from the configured early-stopping patience. Model initialization and the shuffled training DataLoader use `seed + fold`, with a zero-based fold offset.

Learnable propagation is computed inside the training graph and its parameters belong to the optimizer. Do not precompute and detach a supposedly learnable Hamiltonian. Fixed propagation is an explicit control.

Seeds control pseudorandom initialization and splits. Exact floating-point reproducibility across PyTorch versions, devices, or platforms is not assumed. Record the resolved execution environment and device when comparing runs.

## Complete and partial results

One eligible cross-validation result consists of exactly one restored-checkpoint test evaluation for every declared outer fold. Report fold accuracies, their arithmetic mean, and their population standard deviation (`ddof=0`). This standard deviation describes variation across folds; it is not a standard error or variation across independently repeated training seeds.

A selected single fold, interrupted run, synthetic demonstration, or reduced-epoch smoke run is incomplete benchmark evidence. Report it as such. A suite summary must not turn missing folds into zeros or present a partial set as a completed ten-fold result.

Do not select a winning hyperparameter configuration on the same outer test scores used for the final claim. The supplied configuration and ablation suite describe declared experiments, not nested hyperparameter optimization. A study that searches configurations needs a separate, explicit selection protocol.

## Artifacts and provenance

Generated artifacts belong under the chosen output directory and are excluded from Git. The run layout is:

```text
run/
  config.json              # Effective dataset/model/training settings
  splits.json              # Ordered train/val/test indices for all outer folds
  source_manifest.json     # SHA-256 hashes of package Python sources
  environment.json         # Resolved device and recorded library versions
  fold_0/
    history.jsonl          # Training/validation metrics by epoch
    best.pt                # Validation-selected model checkpoint
    metrics.json           # Restored-checkpoint test score and fold metadata
  ...
  summary.json             # Dataset fingerprint, feature width, folds and status
```

A suite also writes `suite_plan.json` and a CSV summary, `aggregate.csv`. Accuracies are stored as fractions in `[0, 1]`; multiply by 100 when displaying percentages. Partial runs retain `complete_cross_validation: false`, including in the aggregate CSV. The field `status: complete` means the requested work completed, not that all outer folds were requested.

Preserve these artifacts together with the documented preprocessing schema; a single mean without its fold evidence is insufficient. The dataset fingerprint binds preprocessed model inputs, rather than all raw files or unrelated PyG attributes. `environment.json` is a compact execution record rather than a complete dependency lockfile.

Use distinct output roots for smoke runs, ablations, parameter studies, and formal experiments. Preserve failed runs and their diagnostics. Resource failures must not silently trigger graph removal, a smaller batch, fewer time points, a different seed, or another propagation operator.

## Interpretation limits

All propagation in this repository is classically simulated. Tests of probability conservation, permutation behavior, gradients, and tensor shapes validate implementation properties. They do not establish benchmark superiority, quantum advantage, or a theoretical graph-distinguishing guarantee.

Fixed-versus-learnable comparisons change operator trainability. GRU-versus-MLP and branch-removal comparisons can change capacity. The repeated-final control preserves the sampled-sequence length while removing time variation from its input; it does not make every computational property identical. Interpret each contrast according to the variables it changes.

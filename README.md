# CTQWFormer

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --dataset MUTAG
python train.py --dataset MUTAG --fold 0 --epochs 2 --output outputs/smoke
python train.py --help
```

TU datasets download automatically to `data/`. Supported datasets: MUTAG, PTC_MR, PROTEINS, DD, IMDB-BINARY and IMDB-MULTI.

Validation loss selects the checkpoint; the outer test fold is evaluated once after restoration. Checkpoints, split indices, arguments and results are saved under `outputs/`.

Optional ablation flags: `--no-attention-bias`, `--no-sequence`, `--fixed`, `--dynamics heat`, `--dynamics rw`, `--temporal-mode mlp`, `--temporal-mode repeated_final`, `--fusion sum`.

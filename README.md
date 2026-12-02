# UCS

Prompt-free segmentation of curvilinear structures (vessels, wires, cracks, roads, ...)
built on Segment Anything (SAM ViT-L) with lightweight adapters in the image encoder.

The model is trained with iterative point prompts but **evaluated without any prompt**
(`point_num=0`, `iter_point=0`): given only an image it predicts the structure mask.
This repository contains the code, the evaluation protocol and the trained weights.

## What is in here

| file | description |
|---|---|
| `train.py` | training (SAM ViT-L + adapters, mixed precision, iterative point prompts) |
| `test.py` | evaluation / inference, saves prediction PNGs |
| `metrics.py` | IoU, Dice, F1, precision, recall and centerline Dice (cLDice) |
| `DataLoader.py` | training and testing datasets |
| `utils.py`, `interface.py`, `PCA.py` | losses, prompt sampling, model interface, PCA utilities |
| `run_all_datasets.py` | evaluate one checkpoint on every dataset, writes a CSV |
| `run_all_tests.py` | evaluate every checkpoint on one dataset (epoch selection) |
| `segment_anything/` | SAM (ViT-L) with the adapter layers |

## Installation

```bash
pip install -r requirements.txt
# PyTorch with the CUDA build that matches your driver, e.g.
# pip install torch==2.7.1 torchvision --index-url https://download.pytorch.org/whl/cu128
```

Tested with Python 3.11, PyTorch 2.7.1 + cu128, on a single 24 GB GPU.

## Data format

Each dataset is a directory with images, masks and a JSON index:

```
datasets/<name>/
├── images/                 # *.jpg / *.png
├── masks/                  # *.png, {0,255}
├── label2image_test.json   # {"file_name": {"image": "images/x.jpg", "label": "masks/x.png"}}
└── image2label_train.json  # same format, used by train.py
```

`OCTA500_3M` and `OCTA500_6M` keep the same layout one level deeper, under `test/`
(that is what `run_all_datasets.py` expects). `label2image_test.json` is the index used by
`test.py`, so a new dataset only needs this file plus the two folders.

Evaluation sets used in the paper: DCA1, DSCA, FIVES, GAPS, OCTA500_3M, OCTA500_6M, ROAD,
STARE, branch, crack, floor, leaf, scratch, soil, tyre, wire (1 374 images in total).

## Weights

| checkpoint | size | link |
|---|---|---|
| `sam_l_1024_halfadap_pca_ldsbmt_20.pth` (ours, epoch 20) | 1.3 GB | [Google Drive](https://drive.google.com/file/d/1uXuzrjnR7YnC7h9e3o5LHMOj08Nwnifn/view) · [direct download](https://drive.google.com/uc?export=download&id=1uXuzrjnR7YnC7h9e3o5LHMOj08Nwnifn) |
| `sam_vit_l_0b3195.pth` (original SAM ViT-L) | 1.2 GB | [official](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth) |

Put them here (the defaults in `test.py` and `train.py` already point at these paths):

```
weight/models/sam/sam_l_1024_halfadap_pca_ldsbmt_20.pth
sam_pth/sam_vit_l_0b3195.pth
```

MD5 of `sam_l_1024_halfadap_pca_ldsbmt_20.pth`: `53f53ff8e39259d539d8fad7f9028ae3`

## Inference / evaluation

Single dataset (prompt-free is the default):

```bash
python test.py \
    --data_path datasets/wire \
    --sam_checkpoint weight/models/sam/sam_l_1024_halfadap_pca_ldsbmt_20.pth \
    --metrics iou dice f1 pre rec cldice \
    --save_pred True
```

Predictions go to `results/<run_name>/iter0_danet19_on_best/`. Add `--iter_point 8`
to run the iterative point-prompt variant instead of the prompt-free one.

All 16 datasets in one go (writes `results/all_datasets_metrics.csv`):

```bash
python run_all_datasets.py
```

## Results

Prompt-free evaluation, Dice / cLDice per dataset (`results/all_datasets_metrics.csv`,
`results/metrics_f1_pre_rec_cldice.csv`):

| dataset | n | Dice | IoU | Precision | Recall | cLDice |
|---|---|---|---|---|---|---|
| DCA1 | 33 | 0.737 | 0.586 | 0.614 | 0.929 | 0.864 |
| DSCA | 45 | 0.506 | 0.355 | 0.410 | 0.797 | 0.349 |
| FIVES | 200 | 0.752 | 0.615 | 0.882 | 0.661 | 0.773 |
| GAPS | 27 | 0.317 | 0.196 | 0.765 | 0.211 | 0.462 |
| OCTA500_3M | 50 | 0.831 | 0.711 | 0.836 | 0.827 | 0.864 |
| OCTA500_6M | 100 | 0.817 | 0.692 | 0.839 | 0.798 | 0.842 |
| ROAD | 49 | 0.430 | 0.281 | 0.467 | 0.436 | 0.491 |
| STARE | 20 | 0.804 | 0.673 | 0.786 | 0.827 | 0.852 |
| branch | 119 | 0.597 | 0.438 | 0.775 | 0.520 | 0.692 |
| crack | 105 | 0.571 | 0.416 | 0.656 | 0.558 | 0.641 |
| floor | 103 | 0.534 | 0.368 | 0.585 | 0.521 | 0.575 |
| leaf | 102 | 0.390 | 0.256 | 0.419 | 0.408 | 0.409 |
| scratch | 102 | 0.522 | 0.369 | 0.632 | 0.470 | 0.582 |
| soil | 100 | 0.546 | 0.387 | 0.608 | 0.544 | 0.608 |
| tyre | 118 | 0.468 | 0.322 | 0.403 | 0.687 | 0.572 |
| wire | 101 | 0.588 | 0.433 | 0.683 | 0.555 | 0.659 |
| **macro avg** | 1374 | **0.588** | 0.444 | 0.648 | 0.609 | 0.640 |

## Notes

* Checkpoints are not tracked in git; weights live on the Drive folder linked above.
* `train.py` uses `torch.amp.autocast('cuda')`; if the loss collapses to 0, switch the
  autocast dtype to `bfloat16`.

## Citation

If you find this code useful, please cite the paper (BibTeX to be added).

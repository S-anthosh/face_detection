# Face Classification on the Pins Dataset (Pure PyTorch)

Semester project for the Deep Learning course at VSB-TUO. A residual CNN is built **from scratch in pure PyTorch** (no pretrained weights, no high-level training frameworks) to identify people from face photos.

- **Milestone 1:** custom Dataset/DataLoader, baseline CNN, manual training loop, overfit sanity check
- **Milestone 2:** residual architecture, augmentation (Mixup / CutMix), OneCycleLR, proper train/val/test evaluation, ablation study, failure analysis

## Results

Final model (40 epochs, checkpoint with the best validation macro-F1). The test set was evaluated **once**.

| Split | Loss | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Validation | 0.664 | 0.859 | 0.864 | 0.861 | 0.859 |
| Test | 0.681 | 0.868 | 0.875 | 0.870 | 0.870 |

All metrics are macro-averaged over 37 classes.

### Ablation (15 epochs each, same split and seed)

| Run | Model | Val F1 | Test Acc | Test Prec | Test Rec | Test F1 |
|---|---|---|---|---|---|---|
| A | Baseline CNN (Milestone 1) | 0.440 | 0.430 | 0.456 | 0.429 | 0.434 |
| B | ResNet, no augmentation | 0.649 | 0.644 | 0.694 | 0.645 | 0.646 |
| C | ResNet + augmentation + OneCycleLR | 0.678 | 0.633 | 0.649 | 0.635 | 0.631 |
| D | C + Mixup / CutMix | 0.568 | 0.556 | 0.566 | 0.560 | 0.547 |

**What the ablation shows**
- The architecture gives the largest gain (test F1 0.434 → 0.646). The baseline overfits strongly (train loss 0.76 vs val loss 2.50 after 15 epochs).
- Within 15 epochs, augmentation and Mixup/CutMix did **not** improve test scores. Strong regularisation probably needs a longer schedule.
- The 40-epoch final model reaches test F1 0.870, but no 40-epoch ablation was run, so this gain cannot be attributed to a single component.

### Failure analysis
- Hardest test images: very dark photo, sunglasses, extreme side view with a hat, grayscale profile.
- Weakest classes by test F1: Richard Harmon (0.68), Maria Pedraza (0.72), Millie Bobby Brown (0.77).
- Most confused pair: Millie Bobby Brown → Elizabeth Olsen (3 images).

## Dataset

[Pins Face Recognition](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) (Kaggle): 105 people, 17,534 images.

To keep training fast, a **subset of whole classes** is used: classes are chosen at random (seeded) and added with *all* of their images until about 6,000 images are reached.

- Used: **5,906 images, 37 classes** (~160 images per class)
- Stratified split 70 / 15 / 15: **4,118 train / 866 val / 922 test**
- Train + val are used for training and model selection; the test set is never touched during training
- Split indices are saved to `outputs/split.json`

Set `TARGET_IMAGES = None` in the notebook to use the full dataset.

## Model

ResNet-style CNN written from scratch (2.8M parameters, vs 4.8M for the Milestone 1 baseline).

| Stage | Output shape |
|---|---|
| Input | (B, 3, 96, 96) |
| Stem conv 3×3, stride 2 + BN + ReLU | (B, 32, 48, 48) |
| Stage 1: 2 residual blocks | (B, 32, 48, 48) |
| Stage 2: 2 residual blocks, stride 2 | (B, 64, 24, 24) |
| Stage 3: 2 residual blocks, stride 2 | (B, 128, 12, 12) |
| Stage 4: 2 residual blocks, stride 2 | (B, 256, 6, 6) |
| Global average pooling | (B, 256) |
| Dropout + Linear | (B, 37) |

Residual block: `y = ReLU(BN(conv(BN(conv(x)))) + shortcut(x))`, so `dy/dx = dF/dx + I` keeps gradients flowing.

## Training setup

- Augmentation: RandomResizedCrop, horizontal flip, ColorJitter, RandomErasing, Mixup / CutMix
- Regularisation: BatchNorm, Dropout 0.3, label smoothing 0.1, weight decay (AdamW, not applied to BN / bias)
- Optimisation: AdamW, OneCycleLR (peak LR 2e-3), gradient clipping (max norm 1.0)
- 40 epochs, batch size 64, input 96×96, seed 42
- Model selection and early stopping on validation macro-F1
- Metrics (accuracy, precision, recall, F1) implemented from a confusion matrix and cross-checked against scikit-learn

## Repository structure

```
.
├── milestone1_v2.py        # Milestone 1: pipeline + baseline CNN (train/val/test split, metrics)
├── milestone2_6k.ipynb     # Milestone 2: full notebook (data, model, training, evaluation, ablation)
├── outputs/                # logs (CSV), curves, confusion matrix, split.json
└── README.md
```

## How to run

1. Install dependencies (Python 3.11):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   pip install matplotlib pillow scikit-learn notebook
   ```
2. Download the dataset from Kaggle and set `ROOT` in the first cell of the notebook to the `105_classes_pins_dataset` folder.
3. Open `milestone2_6k.ipynb` and run all cells.
   - Set `QUICK_TEST = True` first (2 epochs) to check that everything runs.
   - Set `RUN_ABLATION = False` to skip the ablation study.

A CUDA GPU is recommended (about 13 s per epoch on [your GPU]); the notebook also runs on CPU but is much slower.

## Limitations

- Single run per configuration (one seed), so small differences in the ablation are within noise.
- Only 37 of the 105 classes are used.
- The model is trained from scratch on ~110 training images per person; a pretrained backbone (Option A) would likely do better.
- Near-duplicate images of the same person may exist in the dataset, which can slightly inflate validation and test scores.

## Acknowledgements

Dataset: Pins Face Recognition by Burak (Kaggle).

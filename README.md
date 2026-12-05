# hama-blood-mnist

Solutions for the Kaggle competition **proba-hama**: classifying the 8 cell types of the BloodMNIST dataset (28×28 RGB blood-cell images).
The metric is accuracy.

## Submissions

Each submission has its own folder in `src/hama_blood_mnist/`, with a standalone notebook and a README that describes it. Each notebook can be pasted into a Kaggle GPU notebook and run it as is.

| # | Notebook | Model | Input size | Epochs / fold | What changes |
|---|----------|-------|-----------|---------------|--------------|
| 01 | [submission-01](src/hama_blood_mnist/submission-01/) | ResNeXt-50 32x4d (SWSL) | 224 px | 60 | Baseline: longer schedule |
| 02 | [submission-02](src/hama_blood_mnist/submission-02/) | ResNeXt-50 32x4d (SWSL) | 224 px | 40 | Same as 01 with a shorter schedule (~2/3 of the GPU time) |

### Shared pipeline
- ImageNet-pretrained timm backbone, fine-tuned on `train.npz` only (no external data).
- 28×28 images are upsampled on the GPU (bilinear) to the input size.
- 5-fold stratified CV (seed 42). The out-of-fold accuracy is the score we trust. The test prediction averages the 5 fold models.
- GPU augmentation: flips, 90° rotations, small affine transforms, colour jitter, and mixup/CutMix on half of the batches.
- AdamW, cosine schedule with warmup, label smoothing 0.1, weight EMA, mixed precision.
- 8-view test-time augmentation.

## Running on Kaggle
New Notebook → Add Input → competition `proba-hama`. Set the accelerator to **GPU T4** and turn **Internet on** (it downloads the pretrained weights). Then Run All.
The notebook writes `submission.csv`, plus per-run out-of-fold and test predictions, to `/kaggle/working`.

## Local setup
```bash
uv sync
```

# Submission 01: ResNeXt-50 (SWSL) @ 224 px, 60 epochs

The longer schedule: **60 epochs** per fold. This is the more thorough run, but it takes about 1.5× the GPU time of submission 02.

**Shared pipeline** (identical in every submission):
- Backbone: `resnext50_32x4d.fb_swsl_ig1b_ft_in1k` (timm, ImageNet-pretrained, semi-weakly supervised on IG-1B), fine-tuned on `train.npz` only.
- The 28×28 images are upsampled on the GPU to **224×224** before the network.
- 5-fold stratified cross-validation (seed 42). The test prediction is the average of the 5 fold models.
- GPU augmentation: flips, 90° rotations, small rotation/zoom/shift, light colour jitter, and mixup or CutMix on half of the batches.
- AdamW (lr 5e-4, wd 0.05), cosine schedule with 10% warmup, label smoothing 0.1, weight EMA (0.998), batch 64, mixed precision.
- 8-view test-time augmentation (flips/rotations), softmax probabilities averaged.

**How to run:** open `submission-01.ipynb` in a Kaggle notebook with the `proba-hama` competition as input, GPU T4, Internet on. Run All. Writes `submission.csv` to `/kaggle/working`.

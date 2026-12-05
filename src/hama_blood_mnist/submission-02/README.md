# Submission 02: ResNeXt-50 (SWSL) @ 224 px, 40 epochs

Same model and pipeline as submission 01, but the schedule is shortened to **40 epochs** per fold (instead of 60). It checks whether the shorter cosine schedule keeps the accuracy while using about two thirds of the GPU time.

**Shared pipeline** (identical in every submission):
- Backbone: `resnext50_32x4d.fb_swsl_ig1b_ft_in1k` (timm, ImageNet-pretrained, semi-weakly supervised on IG-1B), fine-tuned on `train.npz` only.
- The 28×28 images are upsampled on the GPU to **224×224** before the network.
- 5-fold stratified cross-validation (seed 42). The test prediction is the average of the 5 fold models.
- GPU augmentation: flips, 90° rotations, small rotation/zoom/shift, light colour jitter, and mixup or CutMix on half of the batches.
- AdamW (lr 5e-4, wd 0.05), cosine schedule with 10% warmup, label smoothing 0.1, weight EMA (0.998), batch 64, mixed precision.
- 8-view test-time augmentation (flips/rotations), softmax probabilities averaged.

**How to run:** open `submission-02.ipynb` in a Kaggle notebook with the `proba-hama` competition as input, GPU T4, Internet on. Run All. Writes `submission.csv` to `/kaggle/working`.

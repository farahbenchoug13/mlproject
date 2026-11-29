# 04 · Data optimisation

**Goal:** improve the models through the data, and keep only what really helps.

| Problem seen | Idea | Name |
|---|---|---|
| Wrong or ambiguous labels | Find suspicious training labels with an out-of-fold model and remove them (max 5% per class) | B1 label filtering |
| Imbalance (angry = 13%) | Show each emotion equally often | B2 balanced sampler |
| Overfitting | TrivialAugmentWide + random erasing | B3 strong augmentation |
| Unstable predictions | Average the photo and its mirror | B4 test-time augmentation |

**Ablation (B5):** ResNet-50, 4 epochs, one change at a time; an idea is kept only if validation macro F1 rises by at least 0.005.

| Run | Δ validation macro F1 | Kept? |
|---|---|---|
| plain | 0 (val 0.545) | reference |
| + label filtering | −0.001 | no |
| + balanced sampler | +0.003 | no |
| **+ strong augmentation** | **+0.010** | **yes** |

**Optimised recipe:** `{filter: no, sampler: no, strong augmentation: YES, TTA: no}`.

The first version of the label audit was over-confident (741 photos flagged, 301 of them angry); it was fixed with much stronger regularisation and a 5% cap per class. The fixed audit still finds real errors (a panda, seals, cats, a cartoon).

## Is the gain real? Three more seeds

| Seed | Val gain | Test plain | Test strong | **Test gain** | Angry F1 gain |
|---|---|---|---|---|---|
| 1 | +0.008 | 0.552 | 0.572 | **+0.020** | +0.015 |
| 2 | +0.001 | 0.567 | 0.570 | **+0.003** | +0.013 |
| 3 | −0.008 | 0.563 | 0.572 | **+0.008** | +0.004 |
| **Mean** | +0.000 ± 0.008 | | | **+0.010 ± 0.009 (3/3)** | **+0.011 (3/3)** |

Strong augmentation wins on the test set for every seed; on validation the effect is within noise. The test set was only used to **check** the decision, never to make it.

## Files

- [`histories/abl_plain_seed1_ablation.csv`](histories/abl_plain_seed1_ablation.csv)
- [`histories/abl_plain_seed2_ablation.csv`](histories/abl_plain_seed2_ablation.csv)
- [`histories/abl_plain_seed3_ablation.csv`](histories/abl_plain_seed3_ablation.csv)
- [`histories/abl_strong_augmentation_seed1_ablation.csv`](histories/abl_strong_augmentation_seed1_ablation.csv)
- [`histories/abl_strong_augmentation_seed2_ablation.csv`](histories/abl_strong_augmentation_seed2_ablation.csv)
- [`histories/abl_strong_augmentation_seed3_ablation.csv`](histories/abl_strong_augmentation_seed3_ablation.csv)
- [`probs/abl_plain_seed1_ablation.npy`](probs/abl_plain_seed1_ablation.npy)
- [`probs/abl_plain_seed2_ablation.npy`](probs/abl_plain_seed2_ablation.npy)
- [`probs/abl_plain_seed3_ablation.npy`](probs/abl_plain_seed3_ablation.npy)
- [`probs/abl_strong_augmentation_seed1_ablation.npy`](probs/abl_strong_augmentation_seed1_ablation.npy)
- [`probs/abl_strong_augmentation_seed2_ablation.npy`](probs/abl_strong_augmentation_seed2_ablation.npy)
- [`probs/abl_strong_augmentation_seed3_ablation.npy`](probs/abl_strong_augmentation_seed3_ablation.npy)
- [`results_opt.csv`](results_opt.csv)
- [`tables/ablation_seeds.csv`](tables/ablation_seeds.csv)

## Figures

**Strong augmentation over 3 seeds resnet 50 4 epochs**

![Strong augmentation over 3 seeds resnet 50 4 epochs](figures/073_strong_augmentation_over_3_seeds_resnet_50_4_epochs.png)

**Ablation: change in validation macro F1 vs plain, and test F1 per emotion**

![Ablation: change in validation macro F1 vs plain, and test F1 per emotion](figures/01_ablation.png)

**Label audit, first version: probability of each photo's own label (over-confident)**

![Label audit, first version: probability of each photo's own label (over-confident)](figures/02_suhist.png)

**Most suspicious training labels, first version**

![Most suspicious training labels, first version](figures/03_sugallery_old.png)

**Most suspicious training labels after the fix (stronger regularisation, 5% cap per class)**

![Most suspicious training labels after the fix (stronger regularisation, 5% cap per class)](figures/04_sugallery_fixed.png)

**Balanced sampler: what the model sees during one epoch**

![Balanced sampler: what the model sees during one epoch](figures/05_sampler.png)

**Basic vs strong augmentation on the same photo**

![Basic vs strong augmentation on the same photo](figures/06_strong_aug.png)


---
[⬅ Back to Part 2 overview](../README.md)

# 03 · Clean data, BEFORE optimisation

All 10 models retrained on Farah's clean crops and official split, scored on the same **1,986 test images**.

| Model | Family | Accuracy | Macro F1 | F1 angry | F1 happy | F1 relaxed | F1 sad |
|---|---|---|---|---|---|---|---|
| **ViT fine-tuned** | deep learning | 0.593 | **0.576** | 0.47 | 0.68 | 0.52 | 0.63 |
| ResNet-50 fine-tuned | deep learning | 0.572 | 0.556 | 0.43 | 0.65 | 0.55 | 0.60 |
| EfficientNet-B0 fine-tuned | deep learning | 0.533 | 0.511 | 0.35 | 0.62 | 0.50 | 0.57 |
| ResNet-50 frozen + LogReg | transfer (frozen) | 0.440 | 0.414 | 0.23 | 0.52 | 0.42 | 0.50 |
| TinyCNN (from scratch) | deep learning | 0.396 | 0.377 | 0.20 | 0.48 | 0.42 | 0.41 |
| Random forest on colours | classic ML | 0.388 | 0.307 | 0.04 | 0.50 | 0.27 | 0.42 |
| Linear SVM on HOG | classic ML | 0.329 | 0.304 | 0.15 | 0.41 | 0.30 | 0.35 |
| LogReg on pixels | classic ML | 0.289 | 0.277 | 0.17 | 0.35 | 0.28 | 0.31 |
| k-NN on pixels | classic ML | 0.314 | 0.275 | 0.11 | 0.40 | 0.27 | 0.32 |
| Dummy (lazy guesser) | classic ML | 0.313 | 0.119 | 0.00 | 0.48 | 0.00 | 0.00 |

**Training recipe (deep models):** class-weighted cross-entropy with label smoothing 0.1, AdamW + One-Cycle, best epoch kept on validation, seed 42. ViT 4 epochs, ResNet-50 and EfficientNet-B0 6, TinyCNN 12.

## Findings
- **The model ladder:** lazy guesser 0.12 → hand-made features 0.31 → CNN from scratch 0.38 → frozen ImageNet features 0.41 → fine-tuned CNN 0.56 → fine-tuned ViT 0.58.
- **t-SNE:** frozen ResNet features group dogs by **breed, colour and pose**, not emotion, which is why fine-tuning is needed.
- **Learning curves:** training accuracy keeps rising (0.8–0.95) while validation flattens after 2–3 epochs: overfitting, strongest for EfficientNet-B0.
- **Raw vs clean:** clean scores are slightly lower (ViT 0.593 → 0.576) because near-duplicate leakage and background shortcuts are gone: a more honest exam.

## Files

- [`histories/efficientnet_b0_fine_tuned_before.csv`](histories/efficientnet_b0_fine_tuned_before.csv)
- [`histories/resnet50_fine_tuned_before.csv`](histories/resnet50_fine_tuned_before.csv)
- [`histories/tinycnn_from_scratch_before.csv`](histories/tinycnn_from_scratch_before.csv)
- [`histories/vit_fine_tuned_before.csv`](histories/vit_fine_tuned_before.csv)
- [`probs/dummy_lazy_guesser_before.npy`](probs/dummy_lazy_guesser_before.npy)
- [`probs/efficientnet_b0_fine_tuned_before.npy`](probs/efficientnet_b0_fine_tuned_before.npy)
- [`probs/k_nn_on_pixels_before.npy`](probs/k_nn_on_pixels_before.npy)
- [`probs/linear_svm_on_hog_before.npy`](probs/linear_svm_on_hog_before.npy)
- [`probs/logreg_on_pixels_before.npy`](probs/logreg_on_pixels_before.npy)
- [`probs/random_forest_on_colors_before.npy`](probs/random_forest_on_colors_before.npy)
- [`probs/resnet50_fine_tuned_before.npy`](probs/resnet50_fine_tuned_before.npy)
- [`probs/resnet50_frozen_logreg_before.npy`](probs/resnet50_frozen_logreg_before.npy)
- [`probs/tinycnn_from_scratch_before.npy`](probs/tinycnn_from_scratch_before.npy)
- [`probs/vit_fine_tuned_before.npy`](probs/vit_fine_tuned_before.npy)
- [`results_before.csv`](results_before.csv)
- [`split_used.csv`](split_used.csv)

## Figures

**Classic ml who gets confused with whom**

![Classic ml who gets confused with whom](figures/046_classic_ml_who_gets_confused_with_whom.png)

**Test images on the first 2 pca directions**

![Test images on the first 2 pca directions](figures/047_test_images_on_the_first_2_pca_directions.png)

**Eigendogs the main pixel patterns lighting and background not emotions**

![Eigendogs the main pixel patterns lighting and background not emotions](figures/048_eigendogs_the_main_pixel_patterns_lighting_and_background_not_emotions.png)

**Tinycnn from scratch before loss**

![Tinycnn from scratch before loss](figures/049_tinycnn_from_scratch_before_loss.png)

**32 learned first layer filters edge and color detectors**

![32 learned first layer filters edge and color detectors](figures/050_32_learned_first_layer_filters_edge_and_color_detectors.png)

**Feature maps layer 1 sees edges layer 2 sees bigger patterns**

![Feature maps layer 1 sees edges layer 2 sees bigger patterns](figures/051_feature_maps_layer_1_sees_edges_layer_2_sees_bigger_patterns.png)

**T sne of raw pixels**

![T sne of raw pixels](figures/052_t_sne_of_raw_pixels.png)

**T sne cluster 0 what do these dogs have in common**

![T sne cluster 0 what do these dogs have in common](figures/053_t_sne_cluster_0_what_do_these_dogs_have_in_common.png)

**T sne cluster 1 what do these dogs have in common**

![T sne cluster 1 what do these dogs have in common](figures/054_t_sne_cluster_1_what_do_these_dogs_have_in_common.png)

**T sne cluster 2 what do these dogs have in common**

![T sne cluster 2 what do these dogs have in common](figures/055_t_sne_cluster_2_what_do_these_dogs_have_in_common.png)

**T sne cluster 3 what do these dogs have in common**

![T sne cluster 3 what do these dogs have in common](figures/056_t_sne_cluster_3_what_do_these_dogs_have_in_common.png)

**Resnet50 fine tuned before loss**

![Resnet50 fine tuned before loss](figures/057_resnet50_fine_tuned_before_loss.png)

**Efficientnet b0 fine tuned before loss**

![Efficientnet b0 fine tuned before loss](figures/058_efficientnet_b0_fine_tuned_before_loss.png)

**Vit fine tuned before loss**

![Vit fine tuned before loss](figures/059_vit_fine_tuned_before_loss.png)


---
[⬅ Back to Part 2 overview](../README.md)

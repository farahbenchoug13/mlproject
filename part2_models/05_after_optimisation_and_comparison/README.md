# 05 · AFTER optimisation and comparison

Every model was scored on the same 1,986 test images before (clean) and after (clean + strong augmentation). Classic models and the frozen ResNet use fixed features, so augmentation does not change them.

| Model | Macro F1 before | Macro F1 after | Δ | Angry F1 before | Angry F1 after |
|---|---|---|---|---|---|
| **ViT fine-tuned** | 0.576 | **0.579** | +0.003 | 0.473 | 0.464 |
| ResNet-50 fine-tuned | 0.556 | 0.558 | +0.002 | 0.434 | 0.438 |
| EfficientNet-B0 fine-tuned | 0.511 | 0.515 | +0.005 | 0.353 | 0.382 |
| ResNet-50 frozen + LogReg | 0.414 | 0.414 | 0 | 0.227 | 0.227 |
| TinyCNN (from scratch) | 0.377 | 0.336 | **−0.041** | 0.197 | 0.156 |
| Random forest on colours | 0.307 | 0.307 | 0 | 0.043 | 0.043 |
| Linear SVM on HOG | 0.304 | 0.304 | 0 | 0.154 | 0.154 |
| LogReg on pixels | 0.277 | 0.277 | 0 | 0.168 | 0.168 |
| k-NN on pixels | 0.275 | 0.275 | 0 | 0.110 | 0.110 |
| Dummy (lazy guesser) | 0.119 | 0.119 | 0 | 0.000 | 0.000 |

## Findings
- **All three pretrained networks improve** (+0.002 to +0.005); with the 3-seed check in part 04, that is 6 out of 6 comparisons in the same direction: a small but consistent gain of about +0.01.
- **EfficientNet-B0 gains most on angry (+0.029)**: it was the network that overfitted the most.
- **The optimised ViT overfits less**: training accuracy 0.73 instead of 0.81 at epoch 4, flat validation loss.
- **TinyCNN gets worse**: it was not overfitting, it was still learning; harder photos only made learning harder.
- The gain is modest because the main limit is the ambiguity of the labels and of still photos, not the variety of the training photos.

## Files

- [`all_results_full.csv`](all_results_full.csv)
- [`histories/efficientnet_b0_fine_tuned_after.csv`](histories/efficientnet_b0_fine_tuned_after.csv)
- [`histories/resnet50_fine_tuned_after.csv`](histories/resnet50_fine_tuned_after.csv)
- [`histories/tinycnn_from_scratch_after.csv`](histories/tinycnn_from_scratch_after.csv)
- [`histories/vit_fine_tuned_after.csv`](histories/vit_fine_tuned_after.csv)
- [`probs/efficientnet_b0_fine_tuned_after.npy`](probs/efficientnet_b0_fine_tuned_after.npy)
- [`probs/resnet50_fine_tuned_after.npy`](probs/resnet50_fine_tuned_after.npy)
- [`probs/tinycnn_from_scratch_after.npy`](probs/tinycnn_from_scratch_after.npy)
- [`probs/vit_fine_tuned_after.npy`](probs/vit_fine_tuned_after.npy)
- [`results_after.csv`](results_after.csv)
- [`tables/before_vs_after.csv`](tables/before_vs_after.csv)

## Figures

**Tinycnn from scratch after loss**

![Tinycnn from scratch after loss](figures/065_tinycnn_from_scratch_after_loss.png)

**Resnet50 fine tuned after loss**

![Resnet50 fine tuned after loss](figures/066_resnet50_fine_tuned_after_loss.png)

**Efficientnet b0 fine tuned after loss**

![Efficientnet b0 fine tuned after loss](figures/067_efficientnet_b0_fine_tuned_after_loss.png)

**Vit fine tuned after loss**

![Vit fine tuned after loss](figures/068_vit_fine_tuned_after_loss.png)

**Before vs after data optimisation test macro f1**

![Before vs after data optimisation test macro f1](figures/069_before_vs_after_data_optimisation_test_macro_f1.png)


---
[⬅ Back to Part 2 overview](../README.md)

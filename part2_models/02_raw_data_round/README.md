# 02 · Raw data round (first benchmark)

The first notebook trained every model on the raw Kaggle photos (15,795 after removing duplicates and conflicts, own stratified split, 2,370 test images), before Farah's clean data was ready.

| Model | Accuracy | Macro F1 |
|---|---|---|
| **ViT fine-tuned** | 0.610 | **0.593** |
| ResNet-50 fine-tuned | 0.594 | 0.578 |
| EfficientNet-B0 fine-tuned | 0.538 | 0.519 |
| ResNet-50 frozen + LogReg | 0.475 | 0.461 |
| TinyCNN (from scratch) | 0.412 | 0.385 |
| Random forest on colours | 0.389 | 0.322 |
| Linear SVM on HOG | 0.335 | 0.311 |
| LogReg on pixels | 0.279 | 0.273 |
| k-NN on pixels | 0.294 | 0.262 |
| Dummy (lazy guesser) | 0.301 | 0.116 |

`suspicious_labels.csv` lists the 100 raw test photos where the ViT was most confident and still "wrong": many labels are debatable.

## Files

- [`history_EfficientNet-B0.csv`](history_EfficientNet-B0.csv)
- [`history_ResNet50.csv`](history_ResNet50.csv)
- [`history_ViT.csv`](history_ViT.csv)
- [`my_split.csv`](my_split.csv)
- [`results.csv`](results.csv)
- [`summary.json`](summary.json)
- [`suspicious_labels.csv`](suspicious_labels.csv)

## Figures

**Raw round: macro F1 per model and score vs training time**

![Raw round: macro F1 per model and score vs training time](figures/01_raw_bars.png)

**Raw round: F1 per emotion and validation macro F1 per epoch**

![Raw round: F1 per emotion and validation macro F1 per epoch](figures/02_raw_heat.png)

**Raw round: confusion matrices of the four best models**

![Raw round: confusion matrices of the four best models](figures/03_raw_cms.png)

**Raw round: TinyCNN learning curves**

![Raw round: TinyCNN learning curves](figures/04_raw_tiny_curve.png)

**Raw round: ResNet-50 learning curves**

![Raw round: ResNet-50 learning curves](figures/05_raw_resnet_curve.png)

**Raw round: EfficientNet-B0 learning curves (overfitting)**

![Raw round: EfficientNet-B0 learning curves (overfitting)](figures/06_raw_eff_curve.png)

**Raw round: t-SNE of raw pixels vs ResNet-50 features**

![Raw round: t-SNE of raw pixels vs ResNet-50 features](figures/07_raw_tsne.png)

**Grad-CAM (ResNet-50) on correct predictions: mouth, teeth, face**

![Grad-CAM (ResNet-50) on correct predictions: mouth, teeth, face](figures/08_raw_gradcam_good.png)

**Grad-CAM (ResNet-50) on mistakes: body, hands, bowl**

![Grad-CAM (ResNet-50) on mistakes: body, hands, bowl](figures/09_raw_gradcam_bad.png)

**The ViT's most confident mistakes on the raw test set**

![The ViT's most confident mistakes on the raw test set](figures/10_raw_mistakes.png)

**Calibration of the ViT (raw round)**

![Calibration of the ViT (raw round)](figures/11_raw_calib.png)


---
[⬅ Back to Part 2 overview](../README.md)

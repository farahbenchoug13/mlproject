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


---
[⬅ Back to Part 2 overview](../README.md)

# 06 · ViT showcase and Grad-CAM

The fine-tuned **ViT-Base/16** (85.8 M parameters) is the best model: macro F1 0.576 (0.579 after optimisation), accuracy 0.593.

| Emotion | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| angry | 0.404 | 0.572 | 0.473 | 257 |
| happy | 0.691 | 0.663 | 0.677 | 621 |
| relaxed | 0.543 | 0.506 | 0.524 | 536 |
| sad | 0.658 | 0.607 | 0.631 | 572 |
| **macro** | **0.574** | **0.587** | **0.576** | 1,986 |

| Confidence at least | Share of test images | Accuracy |
|---|---|---|
| 0% | 100% | 59.3% |
| 50% | 79.7% | 64.2% |
| 70% | 45.1% | 72.5% |
| 80% | 26.8% | **78.8%** |
| 90% | 11.5% | 83.4% |

## Findings
- The ViT finds **57% of angry dogs** but raises false alarms on happy dogs with open mouths; the main confusion is **relaxed ↔ sad**.
- Its **confidence is meaningful**: above 80% it is right 79% of the time.
- **Grad-CAM (where it looks):** teeth and open mouth for angry, raised tail and running body for happy, head and ears for sad, spread over the body for relaxed.
- **Confident mistakes:** a yawn read as a snarl, a dog held by a person read as relaxed, a sleeping dog called sad because of a strip of floor (background shortcut).
- **After optimisation** the attention is more focused and the confidence less extreme (78–98% instead of 96–100%).

## Files

- [`tables/vit_classification_report.csv`](tables/vit_classification_report.csv)
- [`tables/vit_confidence_vs_accuracy.csv`](tables/vit_confidence_vs_accuracy.csv)
- [`tables/vit_confusion_matrix.csv`](tables/vit_confusion_matrix.csv)
- [`tables/vit_vs_all_models.csv`](tables/vit_vs_all_models.csv)

## Figures

**Vit vs all models clean data test macro f1**

![Vit vs all models clean data test macro f1](figures/060_vit_vs_all_models_clean_data_test_macro_f1.png)

**F1 per emotion vit vs the other models**

![F1 per emotion vit vs the other models](figures/061_f1_per_emotion_vit_vs_the_other_models.png)

**Vit confusion matrix test set**

![Vit confusion matrix test set](figures/062_vit_confusion_matrix_test_set.png)

**Vit the more confident the more accurate**

![Vit the more confident the more accurate](figures/063_vit_the_more_confident_the_more_accurate.png)

**Vit its most confident correct answers per emotion**

![Vit its most confident correct answers per emotion](figures/064_vit_its_most_confident_correct_answers_per_emotion.png)

**Clean vit correct answers where does it look**

![Clean vit correct answers where does it look](figures/070_clean_vit_correct_answers_where_does_it_look.png)

**Clean vit most confident mistakes where does it look**

![Clean vit most confident mistakes where does it look](figures/071_clean_vit_most_confident_mistakes_where_does_it_look.png)

**Optimised vit same photos where does it look now**

![Optimised vit same photos where does it look now](figures/072_optimised_vit_same_photos_where_does_it_look_now.png)


---
[⬅ Back to Part 2 overview](../README.md)

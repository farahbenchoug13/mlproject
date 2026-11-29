# 🐶 DogTranslator · Part 2: Models, evaluation and data optimisation

**Author:** Jamila Abidi ([@jamila-coder](https://github.com/jamila-coder)) · **Team:** Farah (Part 1, data) · Jamila (Part 2, models) · Amine (Part 3, multimodal)
**Input:** Farah's clean data (`data/clean/`, `data/splits.csv`) · **Output used by Part 3:** the fine-tuned ViT and its test predictions

> Read a dog's emotion from a photo (😠 angry, 😄 happy, 😌 relaxed, 😢 sad), compare 10 models from a lazy guesser to a Vision Transformer, explain the decisions, and improve the models through the data.

## Results at a glance

| | Best model | Test macro F1 | Test accuracy |
|---|---|---|---|
| Raw Kaggle data | ViT fine-tuned | 0.593 | 0.610 |
| Clean data, before optimisation | ViT fine-tuned | 0.576 | 0.593 |
| **Clean data, after optimisation** | **ViT fine-tuned** | **0.579** | |
| Random guessing / lazy guesser | | 0.25 / 0.119 | |

- **Fine-tuning pretrained networks brings the big jump**: classic ML 0.28–0.31 → frozen ResNet 0.41 → fine-tuned 0.51–0.58.
- **Angry is the hardest emotion** (smallest class, confused with happy); relaxed and sad are confused with each other.
- **Data optimisation:** of four ideas, only **strong augmentation** passed the ablation. On the test set it gives a **small but consistent gain (about +0.01 macro F1)**: all three pretrained networks improve and it wins for **3 out of 3 seeds**. It hurts the small CNN trained from scratch.
- **Grad-CAM:** the ViT reads teeth, mouth, tail and head; its mistakes come from yawns, people holding the dog and background shortcuts.

## The parts

| Part | What is inside |
|---|---|
| [**01 · Data exploration**](01_data_exploration/) | Raw vs clean data, class balance, what a computer sees, hand-made features, augmentation |
| [**02 · Raw data round**](02_raw_data_round/) | First benchmark of all models on the raw Kaggle photos (draft notebook) |
| [**03 · Clean data, BEFORE optimisation**](03_clean_data_before_optimisation/) | All 10 models on Farah's clean data: scores, learning curves, PCA, t-SNE |
| [**04 · Data optimisation**](04_data_optimisation/) | Label audit, balanced sampler, strong augmentation, TTA, ablation, 3-seed check |
| [**05 · AFTER optimisation and comparison**](05_after_optimisation_and_comparison/) | Before vs after for every model on the test set |
| [**06 · ViT showcase and Grad-CAM**](06_vit_showcase_and_gradcam/) | The best model in detail: confusion, confidence, where it looks |
| [**07 · Demo and tests on new photos**](07_demo_and_tests_on_new_photos/) | DogTranslator captions, our own photos, raw vs clean vs optimised, the cat test |

## Notebooks (in the order they were used)

| Notebook | Purpose |
|---|---|
| [`01_raw_data_draft.ipynb`](notebooks/01_raw_data_draft.ipynb) | First benchmark on the raw Kaggle data: exploration, all models, Grad-CAM, error analysis, calibration, demo, uploads |
| [`02_educational_raw_data.ipynb`](notebooks/02_educational_raw_data.ipynb) | Educational version on raw data (levels 0–9), every figure saved |
| [`03_final_clean_before_after.ipynb`](notebooks/03_final_clean_before_after.ipynb) | Main notebook on Farah's clean data: all 10 models BEFORE, optimisation B1–B5, AFTER, comparison |
| [`04_resume_from_actD.ipynb`](notebooks/04_resume_from_actD.ipynb) | Reloads everything from Drive and continues from the comparison, without training |
| [`06_retrain_save_clean_models.ipynb`](notebooks/06_retrain_save_clean_models.ipynb) | Retrains and saves the clean ResNet-50, EfficientNet-B0 and ViT + ViT showcase |
| [`07_before_after_test.ipynb`](notebooks/07_before_after_test.ipynb) | Scores every optimised model on the test set: before vs after table |
| [`08_gradcam_and_seeds.ipynb`](notebooks/08_gradcam_and_seeds.ipynb) | Grad-CAM of the final ViT + 3-seed check of strong augmentation |
| [`09_push_to_github.ipynb`](notebooks/09_push_to_github.ipynb) | Publishes notebooks and results to this repository |

All notebooks run in Google Colab (T4 GPU for training; CPU is enough to reload models). They clone this repository to read Farah's clean data and save every result to Google Drive.

## Trained models
The trained models (`.pt`, up to 330 MB each) are too large for GitHub and stay on Google Drive (`dogs part 2 jamila/final_clean/models/`). The ViT used by Part 3 is `vit_fine_tuned_before.pt` (timm `vit_base_patch16_224`, 4 classes in the order `angry, happy, relaxed, sad`, input 224×224 with ImageNet normalisation).

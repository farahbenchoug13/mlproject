# 01 · Data exploration

**Question:** what does the data look like, and what does a computer actually see?

## Raw Kaggle data (*Dog Emotions Prediction*, devzohaib)
| | angry | happy | relaxed | sad | total |
|---|---|---|---|---|---|
| Raw images | 2,256 | 4,784 | 4,349 | 4,532 | **15,921** |
| Clean images (Part 1) | 1,711 | 4,144 | 3,571 | 3,812 | **13,238** |
| Kept | 76% | 87% | 82% | 84% | 83% |

- All raw images are 384×384 JPEG; angry is the smallest class (14%).
- Problems found: 79 exact duplicates, 47 identical photos with different labels, cats, collages, cartoons, people.
- Farah's cleaning (YOLOv8 crops, perceptual-hash deduplication) gives the official split: **9,266 train / 1,986 validation / 1,986 test**, stratified.

## What we learned
- A photo is a grid of numbers (224 × 224 × 3 = 150,528 for the deep models).
- Brightness, colour and the "average dog" are almost identical for the four emotions: **emotions live in shapes** (ears, mouth, teeth, eyes, posture), not colours.
- Augmentation (random crop, flip, small rotation, colour jitter) shows the model a "new" photo at every epoch, on the training set only.

## Figures

**Images per emotion raw**

![Images per emotion raw](figures/025_images_per_emotion_raw.png)

**Raw labelled angry**

![Raw labelled angry](figures/026_raw_labelled_angry.png)

**Raw labelled happy**

![Raw labelled happy](figures/027_raw_labelled_happy.png)

**Raw labelled relaxed**

![Raw labelled relaxed](figures/028_raw_labelled_relaxed.png)

**Raw labelled sad**

![Raw labelled sad](figures/029_raw_labelled_sad.png)

**Image sizes raw**

![Image sizes raw](figures/030_image_sizes_raw.png)

**Same photo different labels who s right**

![Same photo different labels who s right](figures/031_same_photo_different_labels_who_s_right.png)

**Images per emotion raw vs clean**

![Images per emotion raw vs clean](figures/032_images_per_emotion_raw_vs_clean.png)

**Share of the clean dataset**

![Share of the clean dataset](figures/033_share_of_the_clean_dataset.png)

**Same emotion mix in every split stratified**

![Same emotion mix in every split stratified](figures/034_same_emotion_mix_in_every_split_stratified.png)

**Clean angry dogs**

![Clean angry dogs](figures/035_clean_angry_dogs.png)

**Clean happy dogs**

![Clean happy dogs](figures/036_clean_happy_dogs.png)

**Clean relaxed dogs**

![Clean relaxed dogs](figures/037_clean_relaxed_dogs.png)

**Clean sad dogs**

![Clean sad dogs](figures/038_clean_sad_dogs.png)

**Crop sizes clean**

![Crop sizes clean](figures/039_crop_sizes_clean.png)

**What we see**

![What we see](figures/040_what_we_see.png)

**Grayscale 1 number per pixel**

![Grayscale 1 number per pixel](figures/041_grayscale_1_number_per_pixel.png)

**Brightness per emotion**

![Brightness per emotion](figures/042_brightness_per_emotion.png)

**The average dog per emotion a blurry ghost**

![The average dog per emotion a blurry ghost](figures/043_the_average_dog_per_emotion_a_blurry_ghost.png)

**Hand made image features**

![Hand made image features](figures/044_hand_made_image_features.png)

**Original**

![Original](figures/045_original.png)


---
[⬅ Back to Part 2 overview](../README.md)

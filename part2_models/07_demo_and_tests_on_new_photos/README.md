# 07 · Demo and tests on new photos

**DogTranslator** turns the prediction into a subtitle and a safety tip, e.g. *"I love you. I love everyone. I love this stick."* (happy 69%), *"Back. Off. This is MY sock."* (angry 47%).

An upload cell lets anyone test their own photos with every model at once, and later with each model at three stages (raw → clean → clean + optimised).

## Findings
- A smiling corgi: all models agree on **happy**. A dog with sunglasses and a cigar: the models disagree (a joke photo the dataset never prepared them for).
- A golden retriever with visible teeth is read as **angry**: teeth are the strongest angry cue.
- **A cat still gets an emotion**: the models have no "not a dog" answer, so a **dog gate** (ImageNet dog classes or Farah's YOLO) must run first.
- After optimisation the models are **more confident** on these photos (ResNet-50 up to 96–99%) but not clearly more correct: a few photos cannot measure a gain, the test set (part 05) can.

## Figures

**First DogTranslator demo: prediction + caption**

![First DogTranslator demo: prediction + caption](figures/01_tr_all.png)

**A smiling corgi: all models agree on happy**

![A smiling corgi: all models agree on happy](figures/02_up1.png)

**A dog with sunglasses and a cigar: the models disagree**

![A dog with sunglasses and a cigar: the models disagree](figures/03_up2.png)

**A golden retriever with visible teeth: read as angry**

![A golden retriever with visible teeth: read as angry](figures/04_up3.png)

**The cat test: the models still answer an emotion**

![The cat test: the models still answer an emotion](figures/05_up4.png)

**Clean vs optimised models on a sad-looking pug**

![Clean vs optimised models on a sad-looking pug](figures/06_st_pug.png)

**Clean vs optimised models on the cigar dog**

![Clean vs optimised models on the cigar dog](figures/07_st_cigar.png)

**Clean vs optimised models on the golden retriever**

![Clean vs optimised models on the golden retriever](figures/08_st_golden.png)


---
[⬅ Back to Part 2 overview](../README.md)

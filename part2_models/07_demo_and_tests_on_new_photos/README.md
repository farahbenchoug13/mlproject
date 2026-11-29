# 07 · Demo and tests on new photos

**DogTranslator** turns the prediction into a subtitle and a safety tip, e.g. *"I love you. I love everyone. I love this stick."* (happy 69%), *"Back. Off. This is MY sock."* (angry 47%).

An upload cell lets anyone test their own photos with every model at once, and later with each model at three stages (raw → clean → clean + optimised).

## Findings
- A smiling corgi: all models agree on **happy**. A dog with sunglasses and a cigar: the models disagree (a joke photo the dataset never prepared them for).
- A golden retriever with visible teeth is read as **angry**: teeth are the strongest angry cue.
- **A cat still gets an emotion**: the models have no "not a dog" answer, so a **dog gate** (ImageNet dog classes or Farah's YOLO) must run first.
- After optimisation the models are **more confident** on these photos (ResNet-50 up to 96–99%) but not clearly more correct: a few photos cannot measure a gain, the test set (part 05) can.


---
[⬅ Back to Part 2 overview](../README.md)

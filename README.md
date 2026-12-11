# Facial Emotion Detector: CNN from scratch vs. transfer learning on FER-2013

**Live demo:** https://huggingface.co/spaces/belalahmed11/facial-emotion-detector. Upload a photo or use your webcam and the app labels each face with one of 7 emotions.

**Training notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BelalAhmed55/facial-emotion-detector/blob/main/notebooks/fer2013_cnn_vs_transfer_learning.ipynb) Runs top to bottom on a free Colab T4 GPU and downloads the data itself.

![Demo screenshot](results/figures/demo_screenshot.png)

## What this project does

I trained two image classifiers to recognise 7 facial emotions (angry, disgust, fear, happy, neutral, sad, surprise) from 48x48 grayscale face photos, and compared them under identical conditions:

| | Scratch CNN | ResNet-18 (transfer learning) |
|---|---|---|
| Starting weights | random | ImageNet pretrained |
| Architecture | 4 VGG-style conv blocks + global average pooling | ResNet-18, new 7-class head |
| Input | 48x48, 1 channel | upscaled to 96x96, copied to 3 channels |
| Parameters | 4.69 M | 11.18 M |

Everything else was kept the same for both: the train/validation split, augmentation (flips, small rotations, shifts and zooms), loss (cross-entropy with label smoothing 0.1), optimiser (AdamW with a one-cycle schedule), 30 epochs and the random seed. The only per-model setting is the learning rate: 1e-3 from scratch and 3e-4 for the pretrained network. For each model I kept the checkpoint with the best **validation** macro-F1. The test set was used once, at the end, and never to make a choice.

## Results

All numbers come from the training run saved in the notebook. Test set: 7,178 images.

| Metric (test set) | Scratch CNN | ResNet-18 |
|---|---|---|
| Accuracy | 67.25% (95% CI 66.09 – 68.35) | **68.78%** (95% CI 67.73 – 69.85) |
| Macro-F1 | 0.632 (95% CI 0.614 – 0.650) | **0.681** (95% CI 0.666 – 0.695) |
| Accuracy with flip test-time augmentation | 67.79% | **69.80%** |
| Macro-F1 on test images not seen in training* | 0.598 | **0.646** |
| Calibration error (ECE, lower is better) | **0.014** | 0.073 |
| Model file size | **18.8 MB** | 44.8 MB |
| CPU time per image (Colab, 1 thread) | 17 – 21 ms | 18 – 20 ms |
| Training time (T4 GPU) | 7.9 min | 8.4 min |

\* 568 test images (7.9%) are exact pixel copies of training images. See "Checking the data" below.

CPU times are the range over two separate runs of the notebook. Every accuracy, F1 and calibration number was identical in both runs.

**Main findings**

1. **Transfer learning wins, mostly on the rare classes.** Overall accuracy improves by only 1.5 points, but macro-F1 improves by 4.8 points. The gain is concentrated in *disgust*, the rarest emotion (436 of 28,709 training images): its F1 goes from 0.484 to 0.733 and its recall from 35% to 63%. Pretrained features help most where there is little data.
2. **The difference is statistically significant.** The accuracy confidence intervals overlap, so I ran McNemar's exact test on the paired predictions instead. On the images where the models disagree, ResNet-18 is right 790 times and the scratch CNN 680 times (p = 0.0045).
3. **The better model is the less trustworthy one about its own confidence.** The scratch CNN's confidence matches how often it is actually right almost perfectly (ECE 0.014). ResNet-18 is overconfident (ECE 0.073): in every confidence range of the calibration chart, its real accuracy is below the confidence it reports. It also overfits much more (96.5% training accuracy vs. 67.6% validation at the last epoch). The scratch CNN ends at 71.1% vs. 68.7%.
4. **Accuracy alone would hide most of this.** *Happy* is 25% of the data and both models score F1 0.87 on it, which lifts overall accuracy. The hard classes are *fear* (F1 0.50 / 0.53) and *sad* (0.55 / 0.56), which the models mostly confuse with each other, with *neutral* and with *angry*.

| Per-class test F1 | angry | disgust | fear | happy | neutral | sad | surprise |
|---|---|---|---|---|---|---|---|
| Scratch CNN | 0.602 | 0.484 | 0.498 | 0.875 | 0.643 | 0.548 | 0.774 |
| ResNet-18 | 0.614 | **0.733** | 0.530 | 0.874 | 0.653 | 0.557 | 0.802 |
| Test images | 958 | 111 | 1,024 | 1,774 | 1,233 | 1,247 | 831 |

![Confusion matrices](results/figures/confusion_matrices.png)
![Per-class F1](results/figures/per_class_f1.png)
![Training curves](results/figures/training_curves.png)
![Calibration](results/figures/reliability.png)

The confident mistakes below show why this dataset is hard. Many of the "wrong" answers are faces a person could also read either way, and some labels look questionable.

![Most confident errors](results/figures/confident_errors.png)

## Checking the data

Before training I hashed every image to look for exact duplicates:

* **568 test images (7.9%) also appear in the training set.** I kept the official test set unchanged so the results compare with other work, and also report scores on the 6,610 test images the models never saw. Both models drop on that subset (ResNet-18 macro-F1 from 0.681 to 0.646). So the duplicates make the headline numbers look somewhat better than true performance on new faces.
* **1,035 distinct training images appear more than once (1,236 extra copies), and 39 of them carry conflicting labels.** The validation split is grouped by image hash, so no image sits in both training and validation.
* 13 images are almost blank (pixel standard deviation below 1).
* The classes are very imbalanced: the largest (happy, 7,215) is 16.5 times the smallest (disgust, 436). This is why macro-F1 is the main metric.

The Kaggle version of FER-2013 used here has 28,709 training and 7,178 test images. The 7,178 test images are the original public and private test sets combined.

## The demo app

The [live demo](https://huggingface.co/spaces/belalahmed11/facial-emotion-detector) uses the ResNet-18 model, chosen because it had the higher validation macro-F1. The app:

1. finds faces with OpenCV's Haar cascade detector,
2. crops each face, converts it to grayscale and resizes it to 48x48, the same format as the training data,
3. averages the model's prediction on the face and its mirror image (the flip test-time augmentation from the results table),
4. draws a labelled box around each face and shows the scores for the largest one.

Photos are processed in memory and not stored. The model learned from FER-2013 only, so it works best on clear, front-facing faces and is less reliable in poor lighting or at strong angles.

## Repository structure

```
notebooks/fer2013_cnn_vs_transfer_learning.ipynb   training and evaluation, with all outputs
results/metrics.json                               every reported number
results/history_*.csv                              per-epoch training logs
results/figures/                                   plots used in this README
space/                                             the Hugging Face Space (Gradio app)
```

## Run it yourself

* **Training:** open the notebook in Colab, choose a T4 GPU runtime, and click *Run all*. The dataset ([msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)) downloads automatically with `kagglehub`. The notebook ends by downloading a zip with the trained weights, metrics and figures.
* **Demo:** copy the files in `space/`, plus `resnet18.pt` from the notebook's output, into a new Gradio Space on Hugging Face.

Built with PyTorch, torchvision, scikit-learn, OpenCV and Gradio.

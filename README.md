# Helmet check: helmet detection for motorcycle riders with YOLO11

A fine-tuned YOLO11n object detector that finds **helmets, riders without helmets, motorbikes and number plates** in photos, plus a Streamlit web app that flags a helmet violation when it finds a rider without a helmet.

| | |
|---|---|
| Model | YOLO11n (2,597,780 parameters, 6.4 GFLOPs), fine-tuned from COCO-pretrained weights |
| Data | 3,687 public photos, 4 classes, Roboflow Universe "Helmet detection" v14 |
| Test result | mAP50 0.902, mAP50-95 0.552 on 152 photos the model never trained on |
| Speed | about 49 ms per photo on a laptop CPU (Intel Core i5-1335U), 4.6 ms on a Colab T4 GPU |
| Model file | `best.pt` (5.5 MB) |

> This is a student prototype. It is not validated for traffic enforcement and must not be used to penalise anyone.

---

## Contents

1. [What is in this repository](#1-what-is-in-this-repository)
2. [Everything you need to download](#2-everything-you-need-to-download)
3. [Setup on Windows](#3-setup-on-windows)
4. [Run and test it](#4-run-and-test-it)
5. [Retrain the model yourself](#5-retrain-the-model-yourself)
6. [How the project works (technical)](#6-how-the-project-works-technical)
7. [Results and error analysis](#7-results-and-error-analysis)
8. [Known limitations](#8-known-limitations)
9. [Troubleshooting](#9-troubleshooting)
10. [Interview questions and answers](#10-interview-questions-and-answers)
11. [Credits and licences](#11-credits-and-licences)

---

## 1. What is in this repository

```
helmet-detection-yolo11/
  app.py              Streamlit web app (upload or pick a photo, see detections and a verdict)
  best.pt             Trained weights (epoch 39 checkpoint, chosen by validation fitness)
  requirements.txt    Python packages
  README.md           This file
  .gitignore          Keeps the virtual environment, dataset and training output out of git
```

The dataset is **not** stored in the repository. You download it from Roboflow (section 2). The app's "Example photos" tab reads photos from `helmet_data/test/images`, so it needs the dataset. The "Upload a photo" tab works without it.

---

## 2. Everything you need to download

| What | Where from | Size | Needed for |
|---|---|---|---|
| Python 3.13 | python.org/downloads | small | Running everything |
| Git | git-scm.com/downloads | small | Cloning and pushing this repository |
| Python packages | `pip install -r requirements.txt` | large (PyTorch is the bulk) | Model and app |
| This repository (includes `best.pt`) | GitHub, **Code > Download ZIP** or `git clone` | about 6 MB | Running the app |
| Dataset, YOLOv8 format | https://universe.roboflow.com/helmet-detection-nmzik/helmet-detection-nsbwm/dataset/14 (free Roboflow account) | about 210 MB zip | Example photos, evaluation, retraining |
| `yolo11n.pt` pretrained weights | Downloaded automatically by Ultralytics on first use | about 5 MB | Retraining only |
| Google account for Colab | colab.research.google.com | none | Retraining on a free GPU |

Python 3.13 was used for this project. Very new Python releases (for example 3.15 at the time of writing) can lack PyTorch builds, so install 3.13 if you have a choice.

---

## 3. Setup on Windows

All commands are for Command Prompt (cmd).

**3.1 Get the code**

```
git clone https://github.com/YOUR-USERNAME/helmet-detection-yolo11.git
cd helmet-detection-yolo11
```

Without Git, use **Code > Download ZIP** on GitHub, unzip it, and `cd` into the folder.

**3.2 Pick the right Python (only matters if you have several)**

```
py -0
```

This lists installed versions. Use `py -3.13` in the next command to force 3.13.

**3.3 Create and activate a virtual environment**

```
py -3.13 -m venv venv
venv\Scripts\activate
python --version
```

The prompt should start with `(venv)` and the last command should print Python 3.13.x. On macOS or Linux, activate with `source venv/bin/activate`.

**3.4 Install the packages**

```
pip install -r requirements.txt
```

Check it worked:

```
yolo version
```

It prints the Ultralytics version (8.4.220 was used here).

**3.5 Download and unzip the dataset (optional, needed for examples and evaluation)**

1. Open the Roboflow link in section 2, click **Download Dataset**, choose **YOLOv8**, and download the zip.
2. Put the zip in the project folder. Unzip it into a folder called `helmet_data`. The zip's own name contains spaces, so unzipping with `tar` is more reliable than some graphical tools:

```
mkdir helmet_data
tar -xf "Helmet detection.v14i.yolov8.zip" -C helmet_data
dir helmet_data
```

You should see `data.yaml`, `train`, `valid` and `test`.

3. Roboflow's `data.yaml` uses relative paths (`../train/images`) that do not match this layout. Replace the whole file with the following, changing `path` to the absolute path of your `helmet_data` folder (use forward slashes):

```
path: C:/path/to/helmet-detection-yolo11/helmet_data
train: train/images
val: valid/images
test: test/images

nc: 4
names: ['Helmet', 'Motorbike', 'NHelmet', 'PNumber']
```

4. Check the image counts. You should see about 3,227 train, 307 valid and 152 test files:

```
dir helmet_data\train\images | find "File(s)"
dir helmet_data\valid\images | find "File(s)"
dir helmet_data\test\images | find "File(s)"
```

---

## 4. Run and test it

Work through these in order. Each one checks something different.

### Test 1: Command-line prediction (does the model run?)

```
yolo detect predict model=best.pt source=helmet_data\test\images conf=0.25 save=True device=cpu
```

Expected: about 150 lines like `640x640 1 Motorbike, 1 NHelmet, 1 PNumber, 49.1ms`, ending with `Results saved to runs\detect\predict`. Open that folder to see the annotated photos. Eight photos produce `(no detections)`. The test split contains 10 photos with no labelled objects, so some or all of these empty results may be correct; this was not checked image by image.

### Test 2: Your own photo

Put any photo of a rider in the project folder, for example `myphoto.jpg`:

```
yolo detect predict model=best.pt source=myphoto.jpg conf=0.25 save=True device=cpu
```

### Test 3: Live webcam

```
yolo detect predict model=best.pt source=0 show=True device=cpu
```

Press `q` in the window to stop.

### Test 4: Reproduce the headline metrics

```
yolo detect val model=best.pt data=helmet_data\data.yaml split=test device=cpu
```

Expected, to about three decimals (the table below is from the original Colab run; small differences between CPU and GPU runs are normal):

```
Class       Images  Instances  P      R      mAP50  mAP50-95
all         152     544        0.893  0.855  0.902  0.552
Helmet      71      128        0.934  0.844  0.916  0.567
Motorbike   140     195        0.949  0.859  0.924  0.678
NHelmet     75      133        0.849  0.887  0.902  0.492
PNumber     66      88         0.842  0.830  0.867  0.471
```

### Test 5: The web app

```
streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open by itself. A demo script that shows every feature:

1. Click **Rider and passenger** under the first example photo. The sign should turn red and say one rider without a helmet. The photo shows a helmet box on the rider and a no-helmet box on the passenger.
2. Click **Busy road**. This is a crowded scene with overlapping bikes. The no-helmet detection on the child passenger has low confidence (41% in the original test), so it is the one to watch when you change the threshold.
3. With **Busy road** still selected, move **Detection threshold** to 0.6. Low-confidence detections disappear, and the red sign may switch to green. Move it to 0.1 to see extra boxes appear. This is the precision and recall trade-off made visible.
4. Switch the **View** control between **Detections** and **Original**.
5. Open **See every detection** to read each class, confidence and box position.
6. Click **Save annotated photo** to download the result as a PNG.
7. Open the **Upload a photo** tab and drop in your own image.

Press Ctrl+C in the terminal to stop the app.

---

## 5. Retrain the model yourself

Training on a laptop CPU is slow. A one-epoch test on 10% of the data took about 1.5 minutes, so, extrapolating, a full epoch is roughly 15 minutes and 50 epochs would take around 12 hours. The original run used a free GPU in Google Colab (Runtime > Change runtime type > T4 GPU).

Run these cells in a Colab notebook. First upload the dataset zip using the Files panel.

**Cell 1: install and unpack**

```python
!pip install -q ultralytics
!unzip -q "/content/Helmet detection.v14i.yolov8.zip" -d /content/helmet_data

yaml_text = """path: /content/helmet_data
train: train/images
val: valid/images
test: test/images

nc: 4
names: ['Helmet', 'Motorbike', 'NHelmet', 'PNumber']
"""
open("/content/helmet_data/data.yaml", "w").write(yaml_text)
```

**Cell 2: train**

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="/content/helmet_data/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="helmet_run",
)
```

**Cell 3: evaluate on the held-out test split**

```python
m = YOLO("/content/runs/detect/helmet_run/weights/best.pt")
m.val(data="/content/helmet_data/data.yaml", split="test")
```

**Cell 4: download the weights**

```python
from google.colab import files
files.download("/content/runs/detect/helmet_run/weights/best.pt")
```

Colab deletes its files when the session ends, so download `best.pt` before you close the tab. Every training argument not listed above stayed at the Ultralytics default (listed in section 6.3).

---

## 6. How the project works (technical)

### 6.1 Problem framing

Task: **object detection**. For each photo the model outputs a list of boxes, each with a class and a confidence score. The helmet rule is not learned directly. It is a post-processing rule on top of the detections: if any `NHelmet` box is present, flag a violation.

Four classes:

| Id | Name | Meaning |
|---|---|---|
| 0 | Helmet | Rider or passenger wearing a helmet |
| 1 | Motorbike | The motorcycle |
| 2 | NHelmet | Rider or passenger without a helmet |
| 3 | PNumber | Number plate |

Detecting the plate alongside the violation is what would let a downstream system read the plate (see future work).

### 6.2 Dataset

- Source: Roboflow Universe, workspace `helmet-detection-nmzik`, project `helmet-detection-nsbwm`, version 14, licence CC BY 4.0, exported in YOLOv8 format.
- Size: 3,687 images at 640x640: train 3,227, validation 308 (307 files were found on disk), test 152.
- Preprocessing applied by the dataset authors: auto-orientation (EXIF stripped) and resize to 640x640 with centre crop.
- The export applied augmentation to create three versions of each source image, with a 50% chance of a horizontal flip. So the training set contains flipped copies and holds fewer distinct photos than its 3,227 images suggest. This matters when you read the overfitting analysis in section 7.
- Test set composition: 544 labelled objects (Helmet 128, Motorbike 195, NHelmet 133, PNumber 88) across 152 images, 10 of which have no labels.
- Label format: one text file per image, one line per box: `class x_center y_center width height`, all normalised to 0-1.

### 6.3 Model and training configuration

**Architecture (YOLO11n).** YOLO is a single-stage detector: one network pass predicts all boxes and classes. YOLO11 has three parts:

- **Backbone**: convolutional layers that turn the image into feature maps at several scales (C3k2 blocks, an SPPF pooling block, and a C2PSA attention block).
- **Neck**: fuses feature maps from different depths so the head sees both fine detail (good for small objects such as plates) and wide context (good for large objects such as bikes).
- **Head**: anchor-free and decoupled, with separate branches for box regression and for classification. Each grid cell predicts a box and class scores directly, with no hand-tuned anchor boxes.

The `n` (nano) size is the smallest: 101 fused layers, 2,597,780 parameters, 6.4 GFLOPs.

**Transfer learning.** Training starts from `yolo11n.pt`, weights pretrained on COCO (80 everyday classes). The backbone and neck already know edges, textures and shapes, so only a small helmet dataset is needed. The classification layers are rebuilt for the 4 new classes.

**Loss.** Three terms, with the gains used in this run:

| Term | Gain | What it does |
|---|---|---|
| Box loss (IoU-based; Ultralytics uses CIoU by default) | 7.5 | Pulls predicted boxes onto the true boxes |
| Classification loss (binary cross-entropy) | 0.5 | Gets the class right |
| Distribution focal loss (DFL) | 1.5 | Refines box edges by predicting a distribution over positions |

During training, predictions are matched to ground-truth boxes by a task-aligned assigner, so each true object is learned by the predictions that fit it best.

**Training arguments that differ from the Ultralytics defaults.** Only `epochs=50`, `imgsz=640`, `batch=16`, `name=helmet_run`. Everything else was the default, including:

| Setting | Value | Meaning |
|---|---|---|
| optimizer | auto | Ultralytics picks the optimiser and learning rate |
| seed | 0 | Reproducibility |
| amp | true | Mixed precision on the GPU |
| mosaic | 1.0, closed for the last 10 epochs (`close_mosaic=10`) | Four photos tiled into one training image; switched off at the end so the model sees realistic single photos |
| fliplr | 0.5 | Random horizontal flip |
| hsv_h, hsv_s, hsv_v | 0.015, 0.7, 0.4 | Colour jitter |
| scale, translate | 0.5, 0.1 | Random zoom and shift |
| erasing | 0.4 | Random erasing |
| auto_augment | randaugment | Extra random colour and geometry operations |

The checkpoint saved as `best.pt` is the epoch with the best validation fitness (0.1 x mAP50 + 0.9 x mAP50-95), which was **epoch 39 of 50**.

### 6.4 Metrics, explained

- **IoU** (intersection over union): area where the predicted and true boxes overlap, divided by the area they cover together. 1.0 is a perfect match.
- **True positive**: a predicted box that matches a true box of the same class with IoU above the threshold. **False positive**: a predicted box with no match. **False negative**: a true box that was missed.
- **Precision** = TP / (TP + FP). Of what the model found, how much was right.
- **Recall** = TP / (TP + FN). Of what exists, how much the model found.
- **AP** for one class is the area under its precision-recall curve. **mAP** is the mean of AP over classes.
- **mAP50** counts a detection as correct at IoU 0.5 (forgiving about box tightness). **mAP50-95** averages mAP over IoU thresholds 0.50, 0.55, ... 0.95, so it rewards tight boxes and is much harder to score well on. That is why 0.902 and 0.552 sit far apart for the same model.
- **Non-maximum suppression (NMS)**: the network proposes many overlapping boxes for one object. NMS keeps the highest-confidence box and removes others that overlap it too much. The confidence threshold (0.25 by default here) is applied before this.

### 6.5 Inference pipeline in the app

`app.py` does the following for each photo:

1. Load the image with Pillow, apply `exif_transpose` so phone photos are not rotated, convert to RGB.
2. Call `model(image, conf=threshold, imgsz=640)`. Ultralytics resizes the image to 640 with padding (letterboxing), runs the network, applies the confidence threshold and NMS, and maps boxes back to the original image size.
3. Read `result.boxes` (class id, confidence, box corners) into a list.
4. Draw boxes and labels with Pillow in fixed colours per class (green helmet, red no-helmet, blue bike, orange plate). The same colours are used in the legend.
5. Apply the rule: any `NHelmet` means a red violation sign, otherwise any `Helmet` means a green sign, otherwise a grey "no riders found" sign.
6. Time the model call and show the milliseconds.

The model is loaded once and cached with `st.cache_resource`, so changing the slider does not reload it. Thumbnails are cached with `st.cache_data`.

---

## 7. Results and error analysis

**Held-out test set (152 images, 544 objects).** See the table in Test 4 above. Overall: precision 0.893, recall 0.855, mAP50 0.902, mAP50-95 0.552.

**Validation set at the best checkpoint (307 images, 1,199 objects).** Precision 0.838, recall 0.849, mAP50 0.880, mAP50-95 0.533. The last epoch (50) scored mAP50 0.875 and mAP50-95 0.529.

**Speed.** On a laptop CPU, the mean inference time was 48.9 ms per image over the 152 test images (about 20 images per second), plus about 2 ms preprocessing and 1 ms postprocessing. On a Colab T4 GPU, inference took 4.6 ms.

**Training behaviour.** Training box loss fell from 1.40 (epoch 1) to 0.76 (epoch 50). Validation box loss flattened after about epoch 20 (1.32 at epoch 20, 1.29 at epoch 50), and validation mAP50-95 stayed between 0.51 and 0.53 from epoch 20 onwards. The model had mostly converged by then, and the widening gap between training and validation loss suggests some overfitting to the training images.

**Where it makes mistakes** (normalised confusion matrix on the test set):

- Correct detections on the diagonal: Helmet 0.93, Motorbike 0.95, NHelmet 0.94, PNumber 0.98.
- Helmet and no-helmet are rarely swapped: 3% of true helmets were labelled NHelmet, and 5% of true NHelmet were labelled Helmet. The second case is the costly one, because a violation is missed.
- The largest errors are in the background column (0.17 to 0.32 per class): the model draws boxes where nothing is labelled. Those extra boxes are the main source of lost precision. Some may be real objects that the dataset labellers missed, which was not checked.
- The no-helmet class has the lowest precision (0.849), so false alarms are the main weakness for the headline use case.
- Number plates have the lowest mAP50 (0.867) and mAP50-95 (0.471). Plates are small, which is the likely reason, but this was not tested.

**Data leakage check.** Eight test file names also appear in the training folder. Comparing the actual pixels (64x64 greyscale, including mirrored copies) showed seven were different photos and one (`83_jpg`) was a mirrored copy of a training image. That is 1 of 152 test images, about 0.7%. Near-duplicates under different file names, such as neighbouring video frames, were not checked, and neither were the 19 shared names between the training and validation folders.

---

## 8. Known limitations

- **Small, partly duplicated training data.** The training images include flipped copies (about three per source photo), so the model has seen fewer distinct scenes than the image count implies.
- **Test set is small.** 152 images means metric differences of a point or two are not reliable. One test image is a mirrored copy of a training image.
- **Narrow conditions.** The photos come from a limited set of scenes. Night-time footage, heavy rain, strong motion blur, far-away riders and heavy occlusion are not covered by any evaluation here.
- **Per-object, not per-person.** The model detects a "no helmet" region. It does not link it to a specific rider and bike, so in a crowded scene it cannot say which rider a box belongs to.
- **Images only.** There is no tracking across video frames, so in a video the same violation would be counted every frame.
- **Not for enforcement.** False alarms and missed violations both occur, and no fairness or accuracy audit was done.

Future work that would address these: more distinct training photos, tests on night and occluded footage, object tracking so each violation is counted once, reading plate text with OCR, grouping detections into one rider per bike, and comparing against a transformer detector such as RT-DETR.

---

## 9. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `pip install ultralytics` fails or takes forever | Wrong or too-new Python. Create the environment with `py -3.13 -m venv venv` and activate it first. |
| `data.yaml` not found after unzipping | The zip extracted into a folder with spaces in its name. Extract with `tar -xf "<zip>" -C helmet_data` as in section 3.5. |
| Training cannot find images | `data.yaml` paths are wrong. Use the version in section 3.5 with an absolute `path:`. |
| `torch.cuda.is_available()` prints `False` | No NVIDIA GPU, so training runs on the CPU. Train in Colab instead. |
| Example photos tab is empty | `helmet_data/test/images` does not exist. Download the dataset or use the **Upload a photo** tab. |
| App says it cannot find `best.pt` | Run `streamlit run app.py` from the folder that contains `best.pt`. |
| Heading font looks plain | The headings load Barlow Condensed from Google Fonts. Without internet they fall back to Arial Narrow, which is fine. |
| A warning about `use_container_width` in the terminal | A Streamlit deprecation notice. The app still works. |
| `streamlit` or `yolo` is not recognised | The virtual environment is not active. Run `venv\Scripts\activate` again. |

---

## 10. Interview questions and answers

Short, honest answers grounded in this project's actual numbers.

### The project

**1. Explain the project in 30 seconds.**
I fine-tuned a small YOLO11 detector on 3,687 public photos to find helmets, no-helmet riders, motorbikes and number plates. A Streamlit app runs it on a photo and shows a red sign when it finds a rider without a helmet. On 152 held-out photos it scores mAP50 0.90 and runs at about 20 photos a second on a laptop CPU.

**2. Why this problem?**
Helmets sharply reduce deaths and brain injuries, and manually watching every road is hard and error-prone. A cheap detector could flag candidates for a human to review.

**3. What did you do yourself versus take from others?**
I used a public dataset (Roboflow, CC BY 4.0) and the Ultralytics YOLO11 pretrained weights. My own work was the training setup, the evaluation, the error analysis, the data-leakage check and the app.

### Model choice

**4. Why YOLO instead of Faster R-CNN?**
YOLO is single-stage: one pass predicts boxes and classes, so it is fast enough to run on a CPU. Faster R-CNN proposes regions first and then classifies them. It is often more accurate on small objects but slower. For a demo that must run on cheap hardware, speed mattered more.

**5. Why not a transformer detector such as DETR?**
DETR-style models remove NMS and use global attention, but they usually need more data and compute to fine-tune, and are harder to explain and debug at this scale. I list RT-DETR as future work for comparison.

**6. Why the nano model?**
It is the smallest YOLO11 size (2.6 million parameters) and still reached mAP50 0.90. A larger size might score higher but would be slower on the CPU.

**7. What is transfer learning and why use it here?**
Start from weights already trained on a large dataset (COCO) and continue training on the new task. The early layers already detect edges and shapes, so a few thousand photos are enough. Training from scratch would need far more data and compute.

### How YOLO works

**8. Explain backbone, neck and head.**
The backbone extracts features at several scales. The neck fuses those scales so small and large objects both get useful features. The head predicts, for each grid cell, a box and class scores.

**9. What does anchor-free mean?**
Older YOLO versions predicted offsets from fixed anchor boxes that had to be tuned to the dataset. YOLO11 predicts box positions and sizes directly, which removes that tuning.

**10. What does NMS do and why is it needed?**
The network produces many overlapping candidate boxes for one object. NMS keeps the most confident one and removes others that overlap it above an IoU limit, so each object is reported once.

**11. What is IoU?**
Overlap area divided by combined area of two boxes. It measures how well a predicted box matches the true box.

**12. What does the loss contain?**
A box term (IoU-based), a classification term (binary cross-entropy) and distribution focal loss for box edges. The gains here were 7.5, 0.5 and 1.5.

**13. What is mosaic augmentation and why turn it off at the end?**
Mosaic tiles four training photos into one image, which exposes the model to more objects and contexts per step. The last 10 epochs run without it (`close_mosaic=10`) so the model finishes on realistic single-photo inputs.

### Metrics

**14. Explain precision and recall with a helmet example.**
Precision: of all the "no helmet" boxes the model drew, how many were really riders without helmets. Recall: of all the riders without helmets in the photos, how many the model found. Lowering the confidence threshold raises recall and lowers precision.

**15. What is the difference between mAP50 and mAP50-95?**
mAP50 accepts a box as correct at IoU 0.5, which is forgiving. mAP50-95 averages over IoU from 0.5 to 0.95, so it needs tight boxes. Here they are 0.902 and 0.552 on the test set.

**16. Which metric would you watch for this application, and why?**
For catching violations, recall on `NHelmet` matters because a miss is a lost violation. Precision on `NHelmet` matters because a false alarm wrongly accuses someone. In this model recall was 0.887 and precision 0.849 for that class, so false alarms were the bigger issue.

**17. Your test score is higher than validation. Is that suspicious?**
Test mAP50-95 was 0.552 against 0.533 on validation. With only 152 test images that difference is within noise, so it shows no obvious generalisation gap but does not prove a good one. I also checked for leakage and found one mirrored copy of a training image in the test set (about 0.7%).

### Results and honesty

**18. Did the model overfit?**
Probably a little. Training box loss kept falling (1.40 to 0.76) while validation box loss flattened after about epoch 20 (1.32 to 1.29), and validation mAP50-95 stayed between 0.51 and 0.53. I used the epoch 39 checkpoint chosen on validation score.

**19. Why are number plates the weakest class?**
Plates are small, and tight boxes on small objects are hard, which fits the lowest mAP50-95 (0.471). That is my likely explanation, but I did not test it, for example by measuring accuracy against object size.

**20. What do the confusion matrix and PR curve tell you?**
Helmet and no-helmet are rarely confused (3% and 5%). Most errors are extra boxes where nothing is labelled (0.17 to 0.32 in the background column), which costs precision. The PR curves stay high until recall of about 0.85 and then drop steeply.

**21. How did you check for data leakage?**
I compared file base names across the train and test folders and found 8 shared names. Then I compared the actual pixels at 64x64 greyscale, including mirrored copies. Seven were different photos and one was a mirrored copy of a training image. Near-duplicates under different names, like neighbouring video frames, were not checked.

**22. What is wrong with the dataset?**
The export contains about three augmented copies of each training photo, so there are fewer distinct scenes than the image count suggests. The dataset README also names only three classes while the labels contain four (Motorbike is labelled but not listed), so I could not confirm the intended definition of every class from documentation. I inferred `NHelmet` means no helmet from the class name and from test photos named "no helmet".

### Engineering

**23. How does the app decide there is a violation?**
A rule on the detections: any `NHelmet` box means a violation. It is deliberately simple, so it also flags a passenger without a helmet.

**24. What does the confidence slider do?**
It sets the minimum score for a detection to be kept. Higher means fewer, more certain boxes. Lower finds more objects but adds false alarms.

**25. How would you deploy this?**
For a video feed, run the model on an edge device or a server next to the camera, add object tracking so each violation is counted once, and send flagged frames to a human reviewer. The nano model's 49 ms CPU time suggests that is feasible on modest hardware, though I have not tested video.

**26. What would you improve with another week?**
Collect more distinct photos, especially night-time and occluded scenes. Evaluate by object size to test the small-plate explanation. Add tracking and plate OCR. Compare against a transformer detector. Check the dataset for near-duplicate frames across splits.

**27. What are the licensing concerns?**
The dataset is CC BY 4.0, so it needs attribution. Ultralytics releases YOLO under AGPL-3.0 (with a commercial licence option), so check its terms before using this commercially.

---

## 11. Credits and licences

- **Dataset:** Roboflow Universe, "Helmet detection", version 14, workspace `helmet-detection-nmzik`, licence CC BY 4.0. https://universe.roboflow.com/helmet-detection-nmzik/helmet-detection-nsbwm/dataset/14
- **Model library:** Ultralytics YOLO11, https://github.com/ultralytics/ultralytics (AGPL-3.0; read the terms before commercial use).
- **Original YOLO paper:** Redmon, Divvala, Girshick and Farhadi, "You Only Look Once: Unified, Real-Time Object Detection", https://arxiv.org/abs/1506.02640
- **YOLO11 architecture overview:** Khanam and Hussain, "YOLOv11: An Overview of the Key Architectural Enhancements", https://arxiv.org/abs/2410.17725
- **Related helmet-detection work:** Jia et al., "Real-time automatic helmet detection of motorcyclists in urban traffic using improved YOLOv5 detector", IET Image Processing 15(14), 2021, https://doi.org/10.1049/ipr2.12295
- **App fonts:** Barlow and Barlow Condensed from Google Fonts (SIL Open Font Licence).

Add your own licence for the code in this repository (for example MIT) by creating a `LICENSE` file, keeping the Ultralytics AGPL-3.0 terms in mind.

# Lab 14: Multi-Scale Ulcer Localization and Detection Under Specular Reflections (Final Lab Assessment)

Haider Mushtaq (FA23-BAI-044)

## Overview

This is the final lab assessment. The task is to find ulcers in endoscopy images and draw a
box around each one. The same detection problem is solved three times, once with a classical
pipeline, once with a CNN detector and once with a transformer detector, so the three
paradigms can be compared on the same data. A fourth stage checks the box maths by hand.

The dataset has three traps built into it, and each one breaks a different part of a detector:

* **Tiny lesions.** Many ulcers are smaller than 32x32 pixels. They survive at full
  resolution but get blurred away by early downsampling, so they are only visible on the
  highest-resolution feature map.
* **Specular glare.** Endoscopy images have bright wet reflections. A glare spot has a sharp
  bright edge much like a pale ulcer border, so a detector that works on local gradients
  alone produces a lot of false positives.
* **Clustered ulcers.** Several ulcers often sit close together and their boxes overlap.
  Greedy NMS cannot tell "two boxes on one lesion" from "two lesions", so it deletes real
  detections. This is the main argument for an NMS-free model.

## Pipeline

**Stage 1: classical detector.** A sliding window over an image pyramid. Each window gets HOG
plus LBP plus HSV colour features, and a linear SVM scores it. Greedy NMS cleans up the
overlaps. The glare false positives are counted separately, then one round of hard negative
mining adds the worst glare windows back as negatives and the SVM is retrained. The before
and after numbers show how much of the classical error is glare.

**Stage 2: deep CNN detector.** YOLO11s. Training uses Mosaic, an offline box Copy-Paste that
pastes small lesions into other images to raise the count of small positives, and multi-scale
augmentation. The PAN-FPN neck gives detections at strides 8, 16 and 32. AP is reported split
by object size, small against large, because the small bucket is where this dataset is hard.

**Stage 3: vision transformer detector.** RT-DETR-L. It predicts a fixed set of object queries
and uses Hungarian matching during training to tie one query to one ground-truth box, so
duplicates are penalised by the loss. No NMS is used at inference. The notebook compares its
convergence and its bounding-box stability against YOLO, and shows side-by-side predictions on
the hard test images with clustered ulcers and heavy glare.

**Stage 4: hand verification.** IoU, GIoU and one NMS step worked out by hand on a small set of
boxes, then checked against torchvision. Full working is in [`ANSWERS.md`](ANSWERS.md).

## Dataset

Any YOLO-format ulcer dataset works. The notebook has `DATA_SOURCE` set to `roboflow`, `zip` or
`folder`.

The default is Roboflow Universe, workspace `saiful-abdullah`, project `ulcer2`, version 2.
To use your own data instead, point `ZIP_PATH` at a YOLO-format zip or set `DATA_SOURCE` to
`folder`.

## How to run

1. Open the notebook in Google Colab and pick a T4 GPU runtime.
2. Add your Roboflow API key in Colab Secrets under the name `ROBOFLOW_API_KEY`, and turn on
   notebook access for it.
3. Set `EPOCHS_CNN` and `EPOCHS_DETR` in the config cell. I use 30.
4. Runtime > Run all.

Runs are saved to Google Drive, so if Colab disconnects you can reconnect and rerun, and
training resumes instead of starting over.

## Outputs

Figures are written to `/content/ulcer_lab/figures`, and the final numbers are collected in
`benchmark_summary.csv`.

## Results

| Detector Paradigm | mAP@0.50 | mAP@0.50:0.95 | AP_small | False Positives/Image | Inference Speed (FPS) |
|---|---|---|---|---|---|
| Classical (before HNM) | TBD | TBD | TBD | TBD | TBD |
| Classical (after HNM) | TBD | TBD | TBD | TBD | TBD |
| YOLO11s | TBD | TBD | TBD | TBD | TBD |
| RT-DETR-L | TBD | TBD | TBD | TBD | TBD |

Note: fill from the notebook's benchmark cell after running.

## Files

```
Lab_14/
├── Ulcer_Detection_Final_Lab.ipynb   the four stages end to end
├── README.md
└── ANSWERS.md                        the three analytical questions and the Stage 4 working
```

Written answers: [`ANSWERS.md`](ANSWERS.md).

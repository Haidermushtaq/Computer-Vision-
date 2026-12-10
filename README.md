# Computer Vision

Lab work for the Computer Vision course, BS Artificial Intelligence.

**Haider Mushtaq** (FA23-BAI-044)
COMSATS University Islamabad, Wah Campus
Supervisor: Dr. Jamal Hussain Shah



## Labs

| Lab | Topic | Dataset | Status |
|---|---|---|---|
| [Lab 01](Lab_01/) | Transfer-learning benchmark, deep-feature classifiers, computational efficiency | ISIC 9-class | Complete |
| [Lab 02](Lab_02/) | Effect of spatial filters on lesion classification | HAM10000 | Complete |
| [Lab 03](Lab_03/) | Edge detection, noise sensitivity, and classification | ISIC / HAM10000 | Complete |
| [Lab 04](Lab_04/) | Skin-lesion boundary detection using Canny | Skin lesion images | Complete |
| [Lab 05](Lab_05/) | HOG-based industrial defect detection and classification | NEU steel surface defects | Complete |
| [Lab 06](Lab_06/) | Landmark recognition with SIFT features and geometric verification | Landmark photographs | Complete |
| [Lab Mid](Lab_Mid/) | Lab mid exam: HOG + SVM vs grid SIFT + SVM, robustness to rotation and noise | BloodMNIST (4 classes) | Complete |
| [Lab 12](Lab_12/) | CNN feature visualization by hand, parameter audit of two CNNs, critical analysis | Synthetic facade image plus a real photo | Complete |
| [Lab 13](Lab_13/) | ViT vs CNN, inductive bias, patch shuffling and self-attention | CIFAR-10, 4 classes | Complete |
| [Lab 14](Lab_14/) | Final lab assessment: multi-scale ulcer detection under specular reflections, classical vs YOLO11s vs RT-DETR | Ulcer endoscopy images, YOLO format | Complete |
| [Lab Assignment 03](Lab_Assignment_03/) | Regression algorithm comparison: linear, decision tree, random forest, KNN, MLP, XGBoost | Synthetic house-price data (1000 rows, 6 features) | Complete |

---

## Lab 01: Skin Cancer Classification (ISIC, 9 classes)

Eight ImageNet-pretrained CNNs fine-tuned under identical settings, the best one used as a feature extractor for seven classical classifiers, and a cost/accuracy comparison across architectures.

**Top three by test accuracy**

| Model | Accuracy | F1 | AUC | Params |
|---|---|---|---|---|
| ResNet50 | 61.86% | 60.90% | 91.39% | 23.5M |
| DenseNet121 | 59.32% | 60.09% | 90.83% | 7.0M |
| ResNet101 | 58.47% | 57.22% | 92.24% | 42.5M |

Full tables: [`Lab_01/results/`](Lab_01/results/). Methodology: [`Lab_01/METHODOLOGY.md`](Lab_01/METHODOLOGY.md).

## Lab 02: Effect of Image Filtering on Skin-Lesion Classification (HAM10000)

Takes the three models above and retrains each under six conditions: unfiltered baseline plus average, Gaussian, median, sharpening and Sobel filters. Same lesion-grouped split, preprocessing and hyperparameters across all 18 runs.

**Headline result:** Sobel edge detection cost every model about 20 points of accuracy. The smoothing and sharpening filters moved Macro-F1 by less than 4 points in either direction, and which way depended on the model. The unfiltered baseline was the best or within 1.5 points of the best for all three. Filtering mostly hurt.

| Model | Best condition | Acc | Macro-F1 |
|---|---|---|---|
| ResNet50 | Gaussian | 76.90% | 77.90% |
| DenseNet121 | No filter | 74.80% | 75.89% |
| ResNet101 | Median | 76.90% | 77.61% |

Notebook, full 18-row table and figures: [`Lab_02/`](Lab_02/). Written answers: [`Lab_02/ANSWERS.md`](Lab_02/ANSWERS.md).

## Lab 05: HOG-Based Industrial Defect Detection

Uses HOG features with an RBF-SVM and random forest for binary normal/defective classification and six-class steel defect recognition. In the saved run, the SVM reached 76.80% binary accuracy and 81.67% six-class accuracy. The notebook also includes code for a robustness test (brightness, noise, rotation, blur), a product-level accept/reject module and a webcam prototype. Those parts were not run, so this lab reports only the classification results.

Notebook, results, and paper: [`Lab_05/`](Lab_05/).

## Lab 06: Landmark Recognition Using SIFT

Compares query-image SIFT descriptors with a five-landmark reference database, rejects weak matches, and evaluates rotation, scale, brightness, viewpoint, and unknown-landmark cases. The supplied results recognize 5 of 25 known queries and reject both unknown queries, showing that the current system needs stronger coverage for four landmarks.

Notebook, database, tests, saved outputs, and report: [`Lab_06/`](Lab_06/).

## Lab 13: Vision Transformer vs CNN (CIFAR-10, 4 classes)

Trains a small CNN and a Mini Vision Transformer on the same balanced 4-class CIFAR-10 subset, then tests both again on a patch-shuffled copy of the test set where each image is cut into a 4 x 4 grid of 8 x 8 blocks and the blocks are permuted.

**Headline result:** the CNN scored higher on the clean test set but lost 23.00 points once the blocks were shuffled. The Mini-ViT lost 1.20 points, using a fifth of the parameters. The CNN's flatten-and-linear head is tied to fixed spatial positions, while each shuffled block holds four whole ViT patches, so the tokens the ViT reads barely change.

| Model | Params | Original | Shuffled | Drop |
|---|---|---|---|---|
| Model A (CNN) | 101,444 | 69.00% | 46.00% | 23.00 pp |
| Model B (Mini-ViT) | 20,964 | 61.80% | 60.60% | 1.20 pp |

Notebook, results table and figures: [`Lab_13/`](Lab_13/). Written answers: [`Lab_13/ANSWERS.md`](Lab_13/ANSWERS.md).

---

## Repository layout

```
Computer-Vision-/
├── README.md
├── requirements.txt
├── Lab_01/
│   ├── Task_01_Skin_Cancer_ISIC.ipynb
│   ├── README.md
│   ├── METHODOLOGY.md
│   └── results/
├── Lab_02/
│   ├── Lab02_Filtering_HAM10000.ipynb
│   ├── README.md
│   ├── ANSWERS.md
│   └── results/
├── Lab_03/
│   ├── Lab03_EdgeDetection_HAM10000.ipynb
│   ├── README.md
│   ├── REPORT.md
│   ├── ANSWERS.md
│   └── results/
├── Lab_04/
│   ├── skin_lesion_canny.ipynb
│   ├── README.md
│   ├── REPORT.md
│   ├── ANSWERS.md
│   └── results/
├── Lab_05/
│   ├── Lab05_HOG_Defect_Detection.ipynb
│   ├── README.md
│   ├── PAPER.md
│   ├── requirements.txt
│   └── results/
├── Lab_06/
│   ├── Landmark_Recognition_SIFT.ipynb
│   ├── Landmark_Recognition_SIFT.ipynb.bz2
│   ├── README.md
│   ├── REPORT.md
│   ├── ANSWERS.md
│   └── landmark_project/
│       ├── landmark_db/
│       ├── landmark_tests/
│       ├── sift_database.pkl.bz2
│       └── outputs/
├── Lab_12/
│   ├── CNN_Feature_Visualization_Parameter_Audit.ipynb
│   └── README.md
├── Lab_13/
│   ├── Lab13_ViT_vs_CNN.ipynb
│   ├── README.md
│   ├── ANSWERS.md
│   └── results/
├── Lab_14/
│   ├── Ulcer_Detection_Final_Lab.ipynb
│   ├── README.md
│   └── ANSWERS.md
├── Lab_Assignment_03/
│   └── Regression_Algorithms_Comparison.ipynb
└── Lab_Mid/
    ├── FA23_BAI_044_HaiderMushtaq_LabMid.ipynb
    ├── FA23_BAI_044_HaiderMushtaq_LabMid_Answers.pdf
    ├── README.md
    └── figures/
```

---

## Environment

All notebooks run on Kaggle or Google Colab with a GPU. They detect the platform and locate the dataset automatically. On Colab, set a `KAGGLE_API_TOKEN` secret so the notebooks can download from Kaggle.

```
pip install -r requirements.txt
```

Stack: PyTorch, torchvision, OpenCV, scikit-learn, scikit-image, XGBoost, thop, pandas, matplotlib, seaborn, joblib, kagglehub.

## Lab Mid Exam: HOG vs SIFT on Blood-Cell Images

Two classical pipelines (HOG + LinearSVC and fixed-grid SIFT + LinearSVC) on four BloodMNIST classes, tested on clean, rotated (20 degrees) and noisy (sigma 0.05) test images.

| Model | Clean | Rotated | Noisy |
|---|---|---|---|
| HOG + SVM | 0.725 | 0.658 | 0.250 |
| SIFT + SVM | 0.750 | 0.467 | 0.750 |

Notebook, all outputs and answers PDF: [`Lab_Mid/`](Lab_Mid/).

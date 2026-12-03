# Lab 13: Vision Transformer vs CNN

Haider Mushtaq (FA23-BAI-044)

## About the lab

This lab compares a small CNN against a Mini Vision Transformer on the same data and the same training budget.
The data is a balanced 4-class subset of CIFAR-10: airplane, automobile, bird and cat, with 2,000 training images and 500 test images.
Both models are then tested a second time on a patch-shuffled copy of the test set, where each image is cut into a 4 x 4 grid of 8 x 8 blocks and the blocks are put back in a random order.
No pixel values change, only the positions of the blocks, so the test measures how much each model depends on global spatial layout.
The seed comes from the registration number FA23-BAI-044, so d1 = 4, d2 = 4 and random_seed = (4 x 10) + 4 = 44.
Tools: Python, PyTorch, torchvision, NumPy, pandas, matplotlib, Google Colab.

## Contents

```
Lab_13/
├── Lab13_ViT_vs_CNN.ipynb           Part 01 experiment, with saved outputs
├── README.md
├── ANSWERS.md                       Part 02 and Part 03 answers
└── results/
    ├── lab13_results_table.csv      the comparison table
    ├── lab13_sample_images.png      sample images from the 4 classes
    ├── lab13_shuffled_examples.png  original vs patch-shuffled test images
    ├── lab13_training_curves.png    training loss and accuracy per epoch
    └── lab13_original_vs_shuffled.png   accuracy on both test sets
```

## How to run

Open `Lab13_ViT_vs_CNN.ipynb` in Google Colab, then choose Runtime > Run all.
CIFAR-10 downloads automatically on the first run, so no manual dataset setup is needed.
A GPU is optional. The saved run used CPU.

## Model A: standard CNN

Three blocks of Conv2D, ReLU and MaxPool, then one linear head.

| Layer | Output shape |
|---|---|
| Input | 3 x 32 x 32 |
| Conv2d(3 to 32, 3x3, pad 1), ReLU, MaxPool(2) | 32 x 16 x 16 |
| Conv2d(32 to 64, 3x3, pad 1), ReLU, MaxPool(2) | 64 x 8 x 8 |
| Conv2d(64 to 128, 3x3, pad 1), ReLU, MaxPool(2) | 128 x 4 x 4 |
| Flatten, Linear(2048 to 4) | 4 class scores |

Trainable parameters: 101,444.

## Model B: Mini Vision Transformer

| Setting | Value |
|---|---|
| Input image | 32 x 32 x 3 |
| Patch size | 4 x 4 pixels, non-overlapping |
| Patch tokens | 8 x 8 = 64, plus 1 CLS token = 65 |
| Flattened patch length | 4 x 4 x 3 = 48 |
| Embedding dimension D | 32 |
| Encoder blocks | 2 |
| Attention heads | 2, each of dimension 16 |
| MLP hidden size | 64 |

Trainable parameters: 20,964.

## Training setup

Both models use the same settings: 10 epochs, Adam with lr = 0.001, batch size 64, cross-entropy loss.

![Training curves](results/lab13_training_curves.png)

## Results

| Evaluation Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 20,964 |
| Training Time (10 Epochs) | 15.35 s | 31.09 s |
| Accuracy on Original Test Set (%) | 69.00 | 61.80 |
| Accuracy on Patch-Shuffled Test Set (%) | 46.00 | 60.60 |
| Accuracy Drop (pp) | 23.00 | 1.20 |

Chance level for 4 balanced classes is 25.00%.
Training times were measured on CPU, so they depend on the hardware.

![Original vs shuffled accuracy](results/lab13_original_vs_shuffled.png)

## The patch-shuffled test set

Each 32 x 32 test image is split into a 4 x 4 grid of 8 x 8 blocks, and the 16 blocks are permuted at random per image.
On average 94.0% of the blocks end up in a different position.

![Original vs shuffled examples](results/lab13_shuffled_examples.png)

## What this run actually shows

The CNN was hurt far more by shuffling than the Mini-ViT. It lost 23.00 points while the ViT lost 1.20.
That is the direction the lab predicts, but it is worth being clear about why, because the result is not purely about attention being smarter.

* The CNN head is position-tied. After three pooling stages it flattens a 128 x 4 x 4 map into a 2048-vector and feeds it to one linear layer. Every weight in that layer is bound to a fixed spatial slot, so moving blocks around moves features to slots the head never trained on.
* The shuffling grid is friendly to the ViT. Each 8 x 8 block contains exactly four whole 4 x 4 ViT patches. Shuffling moves those patches as a group but never cuts one in half, so the token contents the ViT sees are nearly unchanged.
* The ViT's positional embeddings stayed weak. With only 2,000 training images the model had little reason to learn strong position information, so it leaned on the CLS token pooling over patch content. A model that ignores position is barely affected when position is destroyed.
* The ViT also started lower on the clean test set, 61.80 against 69.00. Its small drop is partly robustness and partly a weaker model that had less to lose.

So the headline comparison is fair, but the ViT's robustness here comes from a block size aligned to its patch size and from under-trained positional embeddings, not from self-attention alone.

![Sample images](results/lab13_sample_images.png)

## Answers

Part 02 (handwritten trace) and Part 03 (conceptual questions) are in [`ANSWERS.md`](ANSWERS.md).

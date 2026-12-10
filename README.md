# ✍️ CNN Mini Project — Handwritten Digit Recognition (MNIST)

Recognising handwritten digits (0–9) from the MNIST dataset, comparing three models of increasing power: a **Perceptron**, a fully-connected **ANN** and a **Convolutional Neural Network (CNN)**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ishitbarman/CNN-Mini-Project/blob/main/cnn.ipynb)

## Overview

Each 28×28 grayscale image is normalised to `[0, 1]` and fed to three Keras models, all trained for 5 epochs:

| Model | Architecture |
|---|---|
| Perceptron | `Flatten → Dense(10, softmax)` (SGD) |
| ANN | `Flatten → Dense(128, relu) → Dense(64, relu) → Dense(10, softmax)` (Adam) |
| CNN | `Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dropout(0.5) → Dense(10, softmax)` (Adam) |

The notebook also plots training curves, compares validation accuracy across models, shows side-by-side predictions on random test digits and draws a confusion matrix for the CNN.

## Results (10,000 test images)

| Model | Test Accuracy |
|---|---|
| Perceptron | 90.85% |
| ANN | 97.57% |
| CNN | **99.10%** |

Convolutions let the CNN learn local stroke patterns instead of treating pixels independently, which is why it beats the ANN with the same number of epochs.

## Tech Stack

Python · TensorFlow / Keras · NumPy · pandas · scikit-learn · Matplotlib · Seaborn

## Project Structure

```
├── cnn.ipynb         # Notebook: preprocessing, 3 models, comparison plots
├── mnist_train.zip   # Training set (60,000 images, zipped CSV)
└── mnist_test.csv    # Test set (10,000 images)
```

## Run It

**Easiest:** click the *Open in Colab* badge above.

**Locally:**
```bash
unzip mnist_train.zip          # produces mnist_train.csv
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook cnn.ipynb
```

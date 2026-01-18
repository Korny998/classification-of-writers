# Russian Literature Author Classification (Keras)

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-2.x-orange.svg)](https://www.tensorflow.org/)

A Keras / TensorFlow project designed to identify authors of Russian classical literature. The system classifies texts from 12 famous authors using various Neural Network architectures, ranging from Bag-of-Words (BoW) models to Embedding-based deep learning models.

---

## 📁 Project Structure

```bash
├── constants.py # Project configuration constants
├── dataset.py # Dataset download, preprocessing & augmentation
├── graphs_example.py # Visualization functions (training curves, confusion matrix)
├── model.py # CNN model definition
├── train.py # Training script
├── dataset/ # Auto-created dataset folder
└── README.md # Project documentation
```

---

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Visualization](#visualization)

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Korny998/classification-of-writers.git
cd russian-literature-classification
```

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the environment:

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

4. Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

**To start the training process for all three models and see the results, run:**

```python
python train.py
```

The script will automatically:
1. Download the literature dataset if not present.
2. Preprocess and tokenize the text.
3. Train the Bag-of-Words, Embedding, and Regularized Embedding models.
4. Display Confusion Matrices for each model's performance.

## Model Architecture

**The project compares three different approaches to text classification:**

1. Bag-of-Words (BoW)

A dense neural network that processes texts based on word frequency.

* Layers: Dense (200, ReLU) → Dropout (0.25) → BatchNormalization → Output (Softmax).

2. Embedding Model

A model that captures semantic relationships by learning vector representations of words.

* Layers: Embedding (200-dim) → Flatten → Dense (200, ReLU) → Output.

3. Regularized Embedding

An advanced version of the embedding model designed to prevent overfitting.

* Layers: Embedding → SpatialDropout1D (0.2) → Flatten → BatchNormalization → Dense → Dropout → BatchNormalization → Output.

## Dataset

* Data Source

The dataset is automatically fetched from: https://storage.yandexcloud.net/academy.ai/russian_literature.zip

* Authors (Classes)

The model classifies texts among: Dostoevsky, Tolstoy, Turgenev, Chekhov, Lermontov, Blok, Pushkin, Gogol, Gorky, Herzen, Bryusov, and Nekrasov.

* Processing Pipeline

- Tokenization: Uses a dictionary of the top 10,000 words.
- Sliding Window: To increase the training sample size, texts are split into overlapping windows.
- Balancing: The dataset is filtered and balanced based on the median sequence length of the authors' works.

# Visualization

The graphs_example.py module provides functions to evaluate the model:

* Training History: Plots for Accuracy and Loss over epochs.
* Confusion Matrix: A normalized matrix showing the percentage of correct vs. incorrect author predictions.
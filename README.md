# 🌌 Astroplus : Neural Network & Deep Learning for Astronomical Data

**Astroplus** is a Neural Network and Deep Learning (NNP) project focused on applying modern AI techniques to astronomical data analysis and classification.

The project explores how ML and deep learning can be used to process different forms of astronomical data including- **numerical/tabular data, astronomical images, and time-series observations**  to assist in the classification and analysis of astronomical objects and events.

---

## 🚀 Project Vision

Astronomical surveys and observatories generate enormous amounts of data. Manually analysing and classifying this data is difficult because of its scale and complexity.

Astroplus explores the use of AI to automate parts of this process.

The project follows a progressive learning and implementation approach:

```text
Astronomical Data
       │
       ├── Numerical / Tabular Data
       │          ↓
       │       ANN / MLP
       │          ↓
       │   Astronomical Object
       │      Classification
       │
       ├── Image Data
       │          ↓
       │      CNN / ResNet
       │          ↓
       │    Image Classification
       │
       └── Time-Series Data
                  ↓
             LSTM / GRU
                  ↓
          Temporal Analysis
```

The aim is not only to train models, but also to understand **why different neural network architectures are appropriate for different types of astronomical data**.

---

# 🧠 Module 1 — Astronomical Object Classification Using ANN

The first module focuses on **numerical and tabular astronomical data**.

The dataset contains observational and morphological properties of astronomical sources. These features are provided to an Artificial Neural Network / Multi-Layer Perceptron (ANN/MLP), which learns patterns in the data and predicts the corresponding astronomical source class.

### 📊 Input Features

The current dataset contains features such as:

* `ID` — Source identifier
* `RA (core)` — Right Ascension of the core
* `DEC (core)` — Declination of the core
* `RA (centroid)` — Right Ascension of the centroid
* `DEC (centroid)` — Declination of the centroid
* `FLUX [Jy]` — Flux measurement in Jansky
* `Core frac` — Core fraction
* `BMAJ [arcsec]` — Major axis
* `BMIN [arcsec]` — Minor axis
* `PA [degs]` — Position angle
* `SIZE` — Source size/morphology representation

The target variable is:

```text
CLASS
```

with the classes representing:

```text
1 → SS-AGN
2 → FS-AGN
3 → SFG
```

where:

* **SS-AGN** — Steep-Spectrum Active Galactic Nucleus
* **FS-AGN** — Flat-Spectrum Active Galactic Nucleus
* **SFG** — Star-Forming Galaxy

### 🔬 ANN Pipeline

The first module follows the general machine-learning pipeline:

```text
Raw Astronomical Dataset
          ↓
Data Cleaning
          ↓
Exploratory Data Analysis
          ↓
Feature Selection
          ↓
Data Preprocessing
          ↓
Feature Scaling
          ↓
Train / Validation / Test Split
          ↓
ANN / MLP
          ↓
Forward Propagation
          ↓
Loss Calculation
          ↓
Backpropagation
          ↓
Weight & Bias Optimization
          ↓
Classification
          ↓
Performance Evaluation
```

The ANN learns a relationship between the numerical astronomical features and the corresponding object class.

---

# 🔬 Module 2 — Improving the Neural Network

The second stage focuses on understanding and improving the baseline ANN developed in Module 1.

Instead of treating the first model as the final solution, this module investigates how different architectural and training choices affect performance.

Areas of investigation include:

* Number of hidden layers
* Number of neurons
* Activation functions
* Learning rate
* Batch size
* Number of epochs
* Optimizers
* Loss functions
* Regularization
* Dropout
* Batch normalization
* Hyperparameter tuning

The objective is to develop a more robust neural network while understanding the relationship between:

```text
Architecture
     +
Training Strategy
     +
Data Preprocessing
     ↓
Model Performance
```

Performance will be evaluated using appropriate classification metrics such as:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* Training/Validation Loss
* Training/Validation Accuracy

---

# 🖼️ Module 3 — Astronomical Image Analysis

Astronomical observations are not limited to numerical tables.

Radio telescopes and astronomical surveys also produce **images containing morphological information about astronomical sources**.

The third module therefore extends the project from tabular data to image-based deep learning.

For image analysis, the project explores:

### Convolutional Neural Networks (CNN)

CNNs are particularly suitable for images because they can automatically learn spatial patterns such as:

* Edges
* Shapes
* Structures
* Morphological features
* Spatial relationships

The basic pipeline becomes:

```text
Astronomical Image
        ↓
Image Preprocessing
        ↓
Data Augmentation
        ↓
CNN
        ↓
Feature Extraction
        ↓
Classification
```

More advanced architectures such as **ResNet** can also be investigated to improve feature extraction and classification performance.

---

# ⏳ Module 4 — Astronomical Time-Series Analysis

Many astronomical observations are collected over time.

Instead of analysing individual observations independently, time-series models can learn how astronomical measurements change across time.

This module explores architectures such as:

* LSTM
* GRU

The conceptual pipeline is:

```text
Sequential Astronomical Observations
              ↓
        Preprocessing
              ↓
       Sequence Formation
              ↓
          LSTM / GRU
              ↓
      Temporal Feature Learning
              ↓
          Prediction
```

This can be useful for analysing temporal behaviour, variability, and other patterns present in astronomical observations.

---

# 🧪 Data Augmentation & Synthetic Data

Astronomical datasets can sometimes contain limited examples of particular classes.

To investigate how additional training data affects model performance, the project also explores **data augmentation and synthetic data generation**.

Depending on the type of data, augmentation strategies can include:

### For images

* Rotation
* Flipping
* Cropping
* Scaling
* Noise injection
* Other transformations appropriate to astronomical observations

### For numerical data

Synthetic samples can be explored carefully while preserving the statistical characteristics and physical meaning of the original observations.

The purpose is to investigate whether appropriately generated additional training samples can improve model generalization, particularly for underrepresented classes.

---

# 🛠️ Technology Stack

### Programming Language

* Python

### Data Processing

* NumPy
* Pandas

### Data Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn

### Deep Learning

* TensorFlow / Keras
* PyTorch *(where applicable)*

### Development Environment

* Google Colab
* Jupyter Notebook
* VS Code

### Version Control

* Git
* GitHub

---

# 📁 Project Structure

The repository is organized to keep the different stages of the project separated.

```text
Astroplus/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── module_1_ann.ipynb
│   ├── module_2_ann_improvement.ipynb
│   ├── module_3_cnn.ipynb
│   └── module_4_lstm.ipynb
│
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── training/
│   └── evaluation/
│
├── results/
│   ├── plots/
│   ├── metrics/
│   └── confusion_matrices/
│
├── requirements.txt
├── README.md
└── LICENSE
```

The exact structure may evolve as additional modules are implemented.

---

# 📈 Model Evaluation

A major focus of the project is not simply achieving high accuracy, but understanding **how well the model generalizes to unseen astronomical data**.

The models are evaluated using:

```text
Accuracy
Precision
Recall
F1 Score
Confusion Matrix
Training Loss
Validation Loss
Training Accuracy
Validation Accuracy
```

For multi-class classification, particular attention is given to the performance of individual classes rather than relying only on overall accuracy.

This helps identify cases where the model may perform well on one astronomical class while struggling with another.

---

# 🔍 Research Questions

Throughout the project, several questions are investigated:

1. Can an ANN effectively classify astronomical sources using numerical features?

2. Which astronomical features contribute most strongly to classification?

3. How does feature scaling affect ANN performance?

4. How does changing the neural network architecture affect classification?

5. Which activation functions and optimizers provide better performance?

6. Can regularization reduce overfitting?

7. How does a CNN perform when astronomical images are used instead of tabular data?

8. Can deeper architectures such as ResNet improve image classification?

9. Can LSTM/GRU models learn meaningful temporal patterns from astronomical observations?

10. How does data augmentation or synthetic data affect model generalization?

---

# 🎯 Project Objectives

The major objectives of Astroplus are:

* Apply Artificial Intelligence to astronomical data.
* Build an ANN for numerical astronomical source classification.
* Understand the mathematical foundation of neural networks.
* Experiment with forward propagation and backpropagation.
* Study the effect of weights, biases, and activation functions.
* Improve the baseline ANN using advanced techniques.
* Extend the project from tabular data to astronomical images.
* Explore CNN and ResNet architectures.
* Investigate LSTM/GRU for astronomical time-series data.
* Study data augmentation and synthetic data generation.
* Evaluate models using appropriate statistical and ML metrics.
* Develop a reproducible AI pipeline for astronomical data analysis.

---

# 🌌 Why Astronomy + AI?

Modern astronomical instruments produce data at a scale that makes completely manual analysis impractical.

AI provides an opportunity to assist astronomers by identifying patterns and classifying objects automatically.

Astroplus is an exploration of this intersection between:

```text
        🌌 Astronomy
             +
        🤖 Artificial Intelligence
             +
       🧠 Deep Learning
             ↓
    🔭 Intelligent Astronomical
          Data Analysis
```

The long-term vision is to explore how machine learning can contribute to astronomical research, particularly in areas involving **large-scale astronomical surveys, source classification, image analysis, and temporal observations**.

---

# 🚧 Project Status

**Currently under active development.**

### Progress

* [x] Understanding ANN fundamentals
* [x] Dataset exploration
* [x] Numerical feature analysis
* [x] Initial ANN/MLP implementation
* [ ] ANN optimization and improvement
* [ ] Hyperparameter tuning
* [ ] Advanced evaluation
* [ ] CNN-based image classification
* [ ] ResNet experimentation
* [ ] LSTM/GRU time-series analysis
* [ ] Synthetic data / augmentation experiments
* [ ] Final comparative analysis

New experiments and results will be added as development progresses.

---

# 🔮 Future Scope

Future versions of Astroplus may explore:

* Larger astronomical survey datasets
* Transfer learning
* Advanced CNN architectures
* Transformer-based models
* Multimodal astronomical AI
* Explainable AI (XAI)
* Automated astronomical object detection
* Anomaly detection
* Cross-survey learning
* Real-time astronomical event classification
* Integration with astronomical databases and observatory data pipelines

The ultimate goal is to move beyond a simple classification model toward a more comprehensive **AI-assisted astronomical data analysis system**.

---

# 👩‍💻 Author

**Tamosa Dey**

B.Tech — Computer Science & Engineering (Artificial Intelligence)

Interested in the intersection of:

**Artificial Intelligence × Machine Learning × Astronomy × Space Science**

---

## ⭐ Project Philosophy

> *The universe produces an enormous amount of data. The challenge is not only to collect it, but to teach machines how to understand it.*

Astroplus is an ongoing journey toward exploring how AI can help us understand the universe.

# 🧙‍♂️ DSLR - Data Science and Logistic Regression

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-orange.svg)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-blue.svg)](https://numpy.org/)

*A Harry Potter-themed machine learning project implementing logistic regression from scratch*

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Project Structure](#-project-structure)
- [Usage](#-usage)
  - [Data Exploration](#1-data-exploration)
  - [Data Visualization](#2-data-visualization)
  - [Training the Model](#3-training-the-model)
  - [Making Predictions](#4-making-predictions)
- [Technical Details](#-technical-details)
- [Algorithms Implemented](#-algorithms-implemented)
- [Examples](#-examples)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

**DSLR** is a data science project that demonstrates the implementation of logistic regression from scratch using Python. The project uses the Harry Potter universe as a theme, where the goal is to predict which Hogwarts house a student belongs to based on their magical course grades.

This project implements:
- ✨ **Custom statistical functions** (mean, median, standard deviation, quartiles)
- 🧠 **Logistic regression from scratch** (no sklearn)
- 📊 **Data visualization tools** (histograms, scatter plots, pair plots)
- 🎓 **Multi-class classification** using One-vs-All strategy

---

## ✨ Features

- 📈 **Statistical Analysis**: Custom implementation of descriptive statistics similar to `pandas.describe()`
- 📊 **Data Visualization**: 
  - Histogram analysis for feature homogeneity
  - Scatter plot analysis for feature correlation
  - Pair plot visualization with Seaborn
- 🤖 **Machine Learning**:
  - Logistic regression implemented from scratch
  - One-vs-All multi-class classification
  - Automatic learning rate optimization
  - Model training and prediction capabilities
- 💾 **Model Persistence**: Save and load trained models with weights and biases

---

## 📋 Prerequisites

Before running this project, make sure you have the following installed:

```bash
Python 3.8 or higher
pandas
numpy
matplotlib
seaborn
```

---

## 🚀 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Loethil/DSLR.git
   cd DSLR
   ```

2. **Install dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn
   ```

3. **Verify installation**:
   ```bash
   python3 src/describe.py datasets/dataset_train.csv
   ```

---

## 📁 Project Structure

```
DSLR/
├── datasets/
│   ├── dataset_train.csv      # Training dataset with student features
│   └── dataset_test.csv       # Test dataset for predictions
├── src/
│   ├── describe.py            # Statistical analysis tool
│   ├── histogram.py           # Histogram visualization
│   ├── scatter_plot.py        # Scatter plot for feature comparison
│   ├── pair_plot.py           # Pair plot visualization
│   ├── logreg_train.py        # Train logistic regression models
│   ├── logreg_predict.py      # Make predictions on test data
│   ├── logisticRegression.py  # Logistic regression class
│   └── ft_statistics.py       # Custom statistical functions
└── README.md                   # This file
```

---

## 🎮 Usage

### 1. Data Exploration

#### Describe Statistics
Get a statistical overview of your dataset (similar to `pandas.describe()`):

```bash
python3 src/describe.py datasets/dataset_train.csv
```

**Output**: Displays count, mean, standard deviation, min, quartiles (25%, 50%, 75%), and max for all numerical features.

---

### 2. Data Visualization

#### Histogram Analysis
Visualize the most homogeneous feature (lowest variance) across all houses:

```bash
python3 src/histogram.py datasets/dataset_train.csv
```

**Purpose**: Identifies which course has the most similar score distribution across all houses.

#### Scatter Plot
Compare the two most similar features based on their mean values:

```bash
python3 src/scatter_plot.py datasets/dataset_train.csv
```

**Purpose**: Discover features that might be correlated or have similar distributions.

#### Pair Plot
Generate a comprehensive pair plot showing relationships between all features:

```bash
python3 src/pair_plot.py
```

**Purpose**: Visual exploration of feature relationships, colored by Hogwarts house.

---

### 3. Training the Model

Train the logistic regression models for all four Hogwarts houses:

```bash
python3 src/logreg_train.py datasets/dataset_train.csv
```

**What happens**:
1. 🔍 Finds the optimal learning rate by testing multiple values (0.1, 0.01, 0.001, etc.)
2. 🏠 Trains one binary classifier for each house (One-vs-All strategy):
   - Gryffindor vs All
   - Slytherin vs All
   - Ravenclaw vs All
   - Hufflepuff vs All
3. 💾 Saves weights and biases to `weights_bias.csv`

**Output**: A `weights_bias.csv` file containing the trained model parameters for each house.

---

### 4. Making Predictions

Use the trained models to predict houses for the test dataset:

```bash
python3 src/logreg_predict.py datasets/dataset_test.csv weights_bias.csv
```

**Output**: Creates `Houses.csv` with predicted Hogwarts houses for each student in the test set.

**File format**:
```csv
Index,Hogwarts House
0,Ravenclaw
1,Slytherin
2,Gryffindor
...
```

---

## 🔬 Technical Details

### Logistic Regression Implementation

The logistic regression model uses:
- **Sigmoid activation function**: `σ(z) = 1 / (1 + e^(-z))`
- **Gradient descent optimization**: Iteratively updates weights and bias
- **Feature normalization**: Scales features to [0, 1] range for stable training
- **Convergence detection**: Stops training when gradient norm is below threshold

### One-vs-All Classification

For multi-class classification (4 houses), we train 4 binary classifiers:
1. Each classifier learns to distinguish one house from all others
2. During prediction, we run all 4 classifiers
3. A student is assigned to the house whose classifier outputs 1

### Learning Rate Optimization

The training script automatically tests multiple learning rates and selects the one with the highest accuracy on the Ravenclaw classifier.

---

## 🧮 Algorithms Implemented

All statistical functions are implemented from scratch without using built-in libraries:

| Function | Description | Formula |
|----------|-------------|---------|
| `ft_mean` | Average value | `Σx / n` |
| `ft_median` | Middle value | `x[(n+1)/2]` |
| `ft_variance` | Data spread | `Σ(x - μ)² / n` |
| `ft_ecart_type` | Standard deviation | `√variance` |
| `ft_quartile` | 25th and 75th percentiles | Median of lower/upper half |
| `ft_min_max` | Min and max values | Simple comparison |

---

## 📊 Examples

### Statistical Output

```
              Arithmancy    Astronomy   Herbology  ...
Count      1566.000000  1568.000000  1567.000000  ...
Mean      49634.570243   198.500942    -4.697083  ...
Std       16679.806036   520.298268     5.212794  ...
Min      -24370.000000 -966.740546   -10.295663  ...
25%       38511.500000  -489.551387    -8.539845  ...
50%       49013.500000   260.289446    -4.698305  ...
75%       60811.250000   524.771970    -1.308053  ...
Max      104956.000000   1016.211940     3.487093  ...
```

### Model Training Output

```
final best score : 0.9872611464968153 with lr : 0.01
✅ Données sauvegardées pour Slytherin dans weights_bias.csv
✅ Données sauvegardées pour Ravenclaw dans weights_bias.csv
✅ Données sauvegardées pour Gryffindor dans weights_bias.csv
✅ Données sauvegardées pour Hufflepuff dans weights_bias.csv
```

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- 🐛 Report bugs
- 💡 Suggest new features
- 🔧 Submit pull requests

---

## 📜 License

This project is available under the MIT License. See [LICENSE](LICENSE) file for more details.

---

## 🙏 Acknowledgments

- **Dataset**: Inspired by the Harry Potter universe
- **Concept**: Part of the 42 School curriculum
- **Libraries**: pandas, NumPy, Matplotlib, Seaborn

---

<div align="center">

**Made with ❤️ and 🪄 magic**

⭐ Star this repo if you found it useful!

</div>

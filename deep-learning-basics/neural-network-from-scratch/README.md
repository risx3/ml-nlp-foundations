# Neural Network vs Logistic Regression — A Classification Comparison

A hands-on learning notebook that builds a **single hidden-layer neural network from scratch** using NumPy and compares it against scikit-learn's Logistic Regression on a non-linearly separable dataset.

## What You'll Learn

- Why logistic regression fails on non-linear decision boundaries
- How to implement forward and backward propagation from scratch
- How the number of hidden units affects model capacity and overfitting

## Project Structure

```text
├── Classification_NN_vs_LogisticRegression.ipynb   # Main notebook
├── planar_utils.py                                  # Helper functions (sigmoid, plot_decision_boundary)
├── requirements.txt                                 # Python dependencies
└── README.md
```

## Getting Started

```bash
# Clone the repository
git clone https://github.com/yourusername/DeepLearning.git
cd DeepLearning

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook Classification_NN_vs_LogisticRegression.ipynb
```

## Notebook Overview

| Section | Description |
| ------- | ----------- |
| **1. Setup** | Import libraries and configure the environment |
| **2. Dataset** | Generate a non-linearly separable 2D dataset using Gaussian quantiles |
| **3. Logistic Regression Baseline** | Train and evaluate a linear classifier (~50% accuracy) |
| **4. Neural Network from Scratch** | Implement layer sizing, initialization, forward/backward propagation, and gradient descent |
| **5. Train and Evaluate** | Train the neural network and compare against logistic regression (~93% accuracy) |
| **6. Hidden Layer Size Experiment** | Visualize how 1, 2, 3, 4, 5, 20, and 50 hidden units affect the decision boundary |
| **7. Key Takeaways** | Summary of findings on underfitting, overfitting, and the capacity-generalization tradeoff |

## Results

- **Logistic Regression:** ~50% accuracy (linear boundary cannot separate the classes)
- **Neural Network (3 hidden units):** ~93% accuracy (non-linear boundary captures the pattern)

## Requirements

- Python 3.8+
- NumPy
- Matplotlib
- scikit-learn
- Jupyter

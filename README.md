# Bias-Variance Tradeoff & Ensemble Learning 

This repository focuses on diagnosing model performance and implementing robust ensemble techniques. It demonstrates how to identify bias and variance issues in regression tasks and how to combine multiple classifiers to achieve more stable predictions.

## Project Overview
The project is divided into two core machine learning experiments:
1. **Bias-Variance Diagnostics**: Analyzing whether a model is underfitting (high bias) or overfitting (high variance) using Cross-Validation and Baseline comparisons.
2. **Ensemble Learning**: Utilizing a Voting Classifier to aggregate the predictions of diverse models (Logistic Regression, KNN, and Decision Trees).

##  Key Features
* **Model Diagnostics**: Calculation of **Cross-Validation RMSE** and **Training RMSE** to identify high-bias problems in Decision Tree Regressors.
* **Feature Engineering**: Handling missing data and encoding categorical features (e.g., gender) for medical datasets.
* **Ensemble Voting**: Implementation of a **Majority Voting Classifier** to combine linear and non-linear models for more resilient classification.

##  Tech Stack
* **Language**: Python
* **Core Libraries**: `scikit-learn`, `pandas`, `numpy`
* **Models Used**: Decision Tree Regressor, Logistic Regression, K-Nearest Neighbors (KNN), Decision Tree Classifier.

##  Datasets Used
* **Auto-MPG Dataset**: Used for regression tasks to predict vehicle fuel efficiency (MPG).
* **Indian Liver Patient Dataset (ILPD)**: Used for classification tasks to predict liver disease status based on clinical features.

##  Setup & Installation

### 1. Environment Configuration
It is recommended to use a Conda environment to manage your machine learning dependencies:

```bash
git clone https://github.com/Joe-Naz01/bias_variance.git
cd bias_variance

# Create and activate the environment
conda create -n ml_diagnostics python=3.10 -y
conda activate ml_diagnostics

# Install dependencies
pip install pandas scikit-learn numpy
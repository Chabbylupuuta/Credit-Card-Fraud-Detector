
# 💳 Credit Card Fraud Detection – Machine Learning in R

[![R Version](https://img.shields.io/badge/R-%E2%89%A54.0-blue.svg)](https://www.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![ML Algorithms](https://img.shields.io/badge/ML-Decision%20Trees%20%7C%20Logistic%20%7C%20ANN%20%7C%20GBM-orange)]()

> **Detecting fraudulent credit card transactions using multiple machine learning algorithms in R** – from data exploration to model comparison with ROC curves.

---

## 📌 Table of Contents

- [Aim of the Project](#-aim-of-the-project)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
  - [1. Data Exploration](#1-data-exploration)
  - [2. Data Manipulation (Scaling)](#2-data-manipulation-scaling)
  - [3. Train‑Test Split](#3-train-test-split)
  - [4. Logistic Regression](#4-logistic-regression)
  - [5. Decision Tree](#5-decision-tree)
  - [6. Artificial Neural Network (ANN)](#6-artificial-neural-network-ann)
  - [7. Gradient Boosting (GBM)](#7-gradient-boosting-gbm)
  - [8. AUC‑ROC Curve Comparison](#8-auc-roc-curve-comparison)
- [Conclusion](#-conclusion)
- [Requirements & Setup](#-requirements--setup)
- [How to Run](#-how-to-run)
- [Credits](#-credits)

---

## 🎯 Aim of the Project

Build a **classifier** that can reliably detect fraudulent credit card transactions.  
We compare the performance of four machine learning algorithms:

- ✅ **Logistic Regression**  
- ✅ **Decision Trees**  
- ✅ **Artificial Neural Networks (ANN)**  
- ✅ **Gradient Boosting Classifier (GBM)**

The goal is to find the model that best distinguishes fraudulent from legitimate transactions.

---

## 📊 Dataset

We use the **Card Transactions dataset** – a mix of fraudulent and non‑fraudulent transactions.  
The data contains features about each transaction (e.g., amount, time, anonymised PCA components).  
*Source: [DataFlair](https://data-flair.training/) / typical credit card fraud dataset (like the one from Kaggle).*

---

## 🔍 Project Workflow

### 1. Data Exploration

- Load the dataset into a data frame (`creditcard_data`).
- View first and last rows with `head()` and `tail()`.
- Explore structure, summary statistics, and class distribution.

```r
creditcard_data <- read.csv("creditcard.csv")
head(creditcard_data)
tail(creditcard_data)
summary(creditcard_data)

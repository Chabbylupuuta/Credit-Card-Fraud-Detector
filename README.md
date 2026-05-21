# 💳 Credit Card Fraud Detection – Machine Learning in R

[![R Version](https://img.shields.io/badge/R-%E2%89%A54.0-blue.svg)](https://www.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![ML Algorithms](https://img.shields.io/badge/ML-Decision%20Trees%20%7C%20Logistic%20%7C%20ANN%20%7C%20GBM-orange)]()

> **Detecting fraudulent credit card transactions using multiple machine learning algorithms in R** – from data exploration to model comparison with ROC curves. 🚀

---

## 📌 Table of Contents

- [🎯 Aim of the Project](#-aim-of-the-project)
- [📊 Dataset](#-dataset)
- [🔍 Project Workflow](#-project-workflow)
  - [1. Data Exploration](#1-data-exploration)
  - [2. Data Manipulation (Scaling)](#2-data-manipulation-scaling)
  - [3. Train‑Test Split](#3-train-test-split)
  - [4. Logistic Regression](#4-logistic-regression)
  - [5. Decision Tree](#5-decision-tree)
  - [6. Artificial Neural Network (ANN)](#6-artificial-neural-network-ann)
  - [7. Gradient Boosting (GBM)](#7-gradient-boosting-gbm)
  - [8. AUC‑ROC Curve Comparison](#8-auc-roc-curve-comparison)
- [📈 Conclusion](#-conclusion)
- [🛠 Requirements & Setup](#-requirements--setup)
- [🚀 How to Run](#-how-to-run)
- [📜 Credits](#-credits)

---

## 🎯 Aim of the Project

Build a robust **binary classifier** that can reliably identify fraudulent credit card transactions. 🔎  
We compare the performance of four core machine learning architectures:

- ✅ **Logistic Regression** (Baseline Parameter Interpretability)  
- ✅ **Decision Trees** (Recursive Partitioning Rules)  
- ✅ **Artificial Neural Networks (ANN)** (Complex Non-Linear Mappings)  
- ✅ **Gradient Boosting Classifier (GBM)** (Adaptive Sequential Boosting Trees)

The goal is to pinpoint the ultimate algorithm configuration that minimizes false negatives while maintaining solid operational accuracy.

---

## 📊 Dataset

We utilize the **Card Transactions dataset** – a highly skewed mixture of fraudulent and legitimate transaction rows.  
The collection encapsulates precise tracking features (e.g., transaction amounts, relative timestamps, and anonymized numeric variables derived via PCA transformations).  
*Source: [DataFlair](https://data-flair.training/) / standard credit card fraud benchmarks (similar to the Kaggle credit card asset).*

---

## 🔍 Project Workflow

### 1. Data Exploration 📂

- Load raw entries directly into a centralized data structure framework (`creditcard_data`).
- Inspect initial matrix structural horizons and trailing validation elements using structural base functions (`head()` / `tail()`).
- Evaluate variable class summaries, data dispersion limits, and severe native class imbalances.

```r
## Initial structural lookups
head(creditcard_data)
tail(creditcard_data)
summary(creditcard_data)

# Standardizing the transaction Amount field
creditcard_data$Amount <- scale(creditcard_data$Amount)

# Removing index/Time variables that do not contribute to pattern recognition
clean_data <- creditcard_data[, -c(1)] 
head(clean_data)

library(caTools)

# Set seed for reproducible matrix sampling indexes
set.seed(123)
data_sample <- sample.split(clean_data$Class, SplitRatio = 0.80)

train_data <- subset(clean_data, data_sample == TRUE)
test_data  <- subset(clean_data, data_sample == FALSE)

# Check operational split dimensions
dim(train_data)
dim(test_data)
# Fit Baseline Generalized Linear Model (Binomial Logistic)
Logistic_Model <- glm(Class ~ ., data = train_data, family = 'binomial')
summary(Logistic_Model)

# Generate conditional probability predictions on verification targets
lr_predictions <- predict(Logistic_Model, test_data, type = 'response')

# Assess performance via detailed Confusion Matrix
library(caret)
lr_class <- ifelse(lr_predictions > 0.5, 1, 0)
confusionMatrix(factor(lr_class), factor(test_data$Class), positive = "1")

library(rpart)
library(rpart.plot)

# Train recursive partitioning decision trees
Decision_Tree_Model <- rpart(Class ~ ., data = train_data, method = 'class')

# Plot the hierarchical branch splits
rpart.plot(Decision_Tree_Model, extra = 106, nn = TRUE)

# Extract classification class probabilities
dt_predictions <- predict(Decision_Tree_Model, test_data, type = 'prob')[, 2]

library(neuralnet)

# Configure network containing 5 specialized hidden processing units
ANN_Model <- neuralnet(Class ~ ., data = train_data, hidden = 5, linear.output = FALSE)

# Render structural network connections
plot(ANN_Model)

# Compute network estimations over test feature spaces
ann_results <- compute(ANN_Model, test_data[, -which(names(test_data) == "Class")])
ann_predictions <- ann_results$net.result

library(gbm)

# Fit sequential boosting machine parameters
GBM_Model <- gbm(Class ~ ., 
                 data = train_data, 
                 distribution = "bernoulli", 
                 n.trees = 100, 
                 interaction.depth = 3, 
                 shrinkage = 0.1, 
                 cv.folds = 5)

# Identify the absolute ideal iteration tree depth via Cross-Validation performance
optimal_trees <- gbm.perf(GBM_Model, method = "cv")

# Predict finalized transaction classifications
gbm_predictions <- predict(GBM_Model, test_data, n.trees = optimal_trees, type = "response")

library(pROC)

# Generate comparative ROC structural configurations
roc_lr  <- roc(test_data$Class, lr_predictions)
roc_dt  <- roc(test_data$Class, dt_predictions)
roc_ann <- roc(test_data$Class, as.vector(ann_predictions))
roc_gbm <- roc(test_data$Class, gbm_predictions)

# Plot compiled structural evaluation chart
plot(roc_lr, col = "blue", main = "ROC Curve Comparison for Fraud Detection", lwd = 2)
plot(roc_dt, add = TRUE, col = "red", lwd = 2)
plot(roc_ann, add = TRUE, col = "green", lwd = 2)
plot(roc_gbm, add = TRUE, col = "darkorange", lwd = 2)

# Insert clear identification legends
legend("bottomright", 
       legend = c(paste("Logistic Regression (AUC =", round(auc(roc_lr), 3), ")"),
                  paste("Decision Tree (AUC =", round(auc(roc_dt), 3), ")"),
                  paste("Neural Network (AUC =", round(auc(roc_ann), 3), ")"),
                  paste("Gradient Boosting (AUC =", round(auc(roc_gbm), 3), ")")),
       col = c("blue", "red", "green", "darkorange"), 
       lwd = 2)



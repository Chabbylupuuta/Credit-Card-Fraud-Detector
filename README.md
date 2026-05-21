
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
- Data Manipulation
To prevent extreme values from distorting model performance, I applied scaling to the Amount variable using the scale() function. This standardises the data within a defined range.

r
creditcard_data$Amount <- scale(creditcard_data$Amount)
Data Modelling & Train‑Test Split
Once the data was standardised, I split it into a training set (80%) and a test set (20%). The dimensions of both subsets were verified with dim().

r
set.seed(123)
sample <- sample(1:nrow(creditcard_data), 0.8 * nrow(creditcard_data))
train_data <- creditcard_data[sample, ]
test_data  <- creditcard_data[-sample, ]

dim(train_data)
dim(test_data)
Logistic Regression
I started with logistic regression to model the probability of fraud. After fitting the model on the training data, I made predictions on the test set, summarised the results, and visualised them. To evaluate performance, I generated an ROC curve using the appropriate R package.

r
log_model <- glm(Class ~ ., data = train_data, family = binomial)
log_pred  <- predict(log_model, test_data, type = "response")

library(pROC)
roc_log <- roc(test_data$Class, log_pred)
plot(roc_log, main = "ROC Curve – Logistic Regression")
Decision Tree
Next, I applied a decision tree algorithm that uses recursive partitioning to decide class membership. The resulting tree was plotted with rpart.plot() for clear interpretation.

r
library(rpart)
library(rpart.plot)

tree_model <- rpart(Class ~ ., data = train_data, method = "class")
rpart.plot(tree_model, main = "Decision Tree for Fraud Detection")
Artificial Neural Network (ANN)
Inspired by the human nervous system, ANNs learn patterns from historical data and perform classification. Using the neuralnet package, I built and plotted an ANN. The network outputs values between 0 and 1; I set a threshold of 0.5 – values above are classified as fraud (1), others as non‑fraud (0).

r
library(neuralnet)

ann_model <- neuralnet(Class ~ ., data = train_data, hidden = c(5, 3), linear.output = FALSE)
plot(ann_model)

ann_pred <- predict(ann_model, test_data)
ann_class <- ifelse(ann_pred > 0.5, 1, 0)
Gradient Boosting (GBM)
Gradient Boosting combines multiple weak decision trees into a strong ensemble model. I implemented this algorithm using gradient descent.

r
library(gbm)

gbm_model <- gbm(Class ~ ., data = train_data, distribution = "bernoulli",
                 n.trees = 100, interaction.depth = 3, shrinkage = 0.01)
gbm_pred <- predict(gbm_model, test_data, n.trees = 100, type = "response")
AUC‑ROC Curve
Finally, I calculated and plotted an ROC curve measuring sensitivity and specificity. The area under the curve (AUC) provides a test of model sensitivity and accuracy.

r
roc_tree <- roc(test_data$Class, tree_pred)   # tree predictions
roc_ann  <- roc(test_data$Class, ann_pred)
roc_gbm  <- roc(test_data$Class, gbm_pred)

plot(roc_log, col = "blue", main = "ROC Comparison")
lines(roc_tree, col = "red")
lines(roc_ann, col = "green")
lines(roc_gbm, col = "purple")
legend("bottomright", legend = c("Logistic", "Decision Tree", "ANN", "GBM"),
       col = c("blue", "red", "green", "purple"), lty = 1)

auc(roc_log)
auc(roc_tree)
auc(roc_ann)
auc(roc_gbm)
📈 Conclusion
Concluding this R data science project, I learned how to develop a credit card fraud detection model using machine learning.
I used a variety of ML algorithms to implement the model and plotted the respective performance curves.
I also learned how data can be analysed and visualised to discern fraudulent transactions from legitimate ones.

Key takeaways:

Scaling the Amount feature is crucial.

Gradient Boosting (GBM) often yields the highest AUC.

ROC curves provide a clear, comparable measure of model performance.

📦 Requirements & Setup
Install the required R packages:

r
install.packages(c("rpart", "rpart.plot", "neuralnet", "gbm", "pROC", "ggplot2"))
Dataset: Download the credit card transaction dataset (e.g., from Kaggle) and place creditcard.csv in your working directory.

🚀 How to Run
Clone the repository

bash
git clone https://github.com/your-username/credit-card-fraud-detection-R.git
cd credit-card-fraud-detection-R
Place the dataset (creditcard.csv) in the root folder.

Run the R script (e.g., fraud_detection.R) in RStudio or via:

bash
Rscript fraud_detection.R
View outputs – ROC plots, model summaries, and AUC values will be displayed/saved.

🙏 Credits
This project was inspired by a tutorial from DataFlair.
Code and explanations adapted for clarity and completeness.

📬 Contact
Open an issue for questions or suggestions.
Happy detecting! 🔍💳

```r
creditcard_data <- read.csv("creditcard.csv")
head(creditcard_data)
tail(creditcard_data)
summary(creditcard_data)

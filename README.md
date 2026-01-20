# Bank Customer Churn Prediction using Deep Learning (ANN)

This project focuses on predicting **customer churn** in a banking system using a **Deep Learning Artificial Neural Network (ANN)**. The goal is to identify customers who are likely to leave the bank, helping businesses take proactive retention actions.

---

## 📂 Project Structure

```
Bank-Customer-Churn-Prediction-Deep-Learning/
│
├── Prediction_Model.py
└── README.md
```

---

## 📌 Problem Statement

Customer churn is a critical problem in the banking industry. Retaining existing customers is more cost-effective than acquiring new ones. This project predicts whether a customer will **churn (leave the bank)** based on demographic and financial features using a **Neural Network model**.

---

## 🧠 Model Used

* Artificial Neural Network (ANN)
* Binary Classification
* Sigmoid activation in output layer

---

## ⚙️ Workflow

1. Import required libraries
2. Load bank customer dataset
3. Encode categorical variables (Country, Gender)
4. Split features and target variable
5. Feature scaling using StandardScaler
6. Train-test split
7. Build ANN model with regularization
8. Train model using Early Stopping
9. Generate predictions
10. Evaluate model performance
11. Visualize accuracy and loss

---

## 🧪 Techniques & Concepts Used

* Label Encoding
* Feature Scaling (StandardScaler)
* Train-Test Split
* Deep Learning (Keras Sequential Model)
* L2 Regularization
* Early Stopping
* Model Evaluation Metrics
* Accuracy & Loss Visualization

---

## 📊 Evaluation Metrics

The model is evaluated using the following metrics for both **train** and **test** data:

* Accuracy
* Precision
* Recall
* F1 Score

These metrics help assess not only correctness but also class imbalance handling.

---

## 📈 Visualizations

* Training vs Validation Accuracy Graph
* Training vs Validation Loss Graph

These plots help in understanding:

* Model convergence
* Overfitting / Underfitting behavior

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* TensorFlow / Keras

---

## 🎯 Key Learnings

* Building end-to-end Deep Learning classification models
* Applying regularization to reduce overfitting
* Using EarlyStopping for optimal training
* Evaluating classification models using multiple metrics
* Visual interpretation of model performance

---

## 👤 Author

**Vinayak Nimonkar**
Aspiring Data Analyst / Data Scientist

---

## ⭐ Note

This project is created for **learning, practice, and portfolio purposes**. It demonstrates how deep learning can be applied to real-world business problems like customer churn prediction.


# -----------------------------------------------
# 1. Import Libraries
# -----------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from keras.models import Sequential
from keras.layers import Dense
from keras.callbacks import EarlyStopping
from keras.regularizers import L2

# -----------------------------------------------
# 2. Load Dataset
# -----------------------------------------------
data = pd.read_csv(r"C:\Users\Phoenix\Downloads\archive (2)\Bank Customer Churn Prediction.csv")

# -----------------------------------------------
# 3. Encode Categorical Columns
# -----------------------------------------------
encoder = LabelEncoder()
data['country'] = encoder.fit_transform(data['country'])
data['gender'] = encoder.fit_transform(data['gender'])

# -----------------------------------------------
# 4. Split Input & Output
# -----------------------------------------------
X = data.drop('churn', axis=1)
y = data['churn']

# -----------------------------------------------
# 5. Scaling
# -----------------------------------------------
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# -----------------------------------------------
# 6. Train-Test Split
# -----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------------------
# 7. Build ANN Model
# -----------------------------------------------
ann = Sequential()
ann.add(Dense(32, activation='relu', input_dim=X_train.shape[1], kernel_regularizer=L2(0.001)))
ann.add(Dense(16, activation='relu'))
ann.add(Dense(8, activation='relu'))
ann.add(Dense(1, activation='sigmoid'))

ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# -----------------------------------------------
# 8. Train Model (Early Stopping)
# -----------------------------------------------
callback = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = ann.fit(
    X_train, y_train,
    batch_size=64,
    epochs=50,
    validation_data=(X_test, y_test),
    callbacks=[callback],
    verbose=1
)

# -----------------------------------------------
# 9. Predictions
# -----------------------------------------------
train_pred = (ann.predict(X_train) > 0.5).astype(int)
test_pred = (ann.predict(X_test) > 0.5).astype(int)

# -----------------------------------------------
# 10. Evaluation Metrics
# -----------------------------------------------
print("\n------ TRAIN METRICS ------")
print("Accuracy:", accuracy_score(y_train, train_pred))
print("Precision:", precision_score(y_train, train_pred))
print("Recall:", recall_score(y_train, train_pred))
print("F1 Score:", f1_score(y_train, train_pred))

print("\n------ TEST METRICS ------")
print("Accuracy:", accuracy_score(y_test, test_pred))
print("Precision:", precision_score(y_test, test_pred))
print("Recall:", recall_score(y_test, test_pred))
print("F1 Score:", f1_score(y_test, test_pred))

# -----------------------------------------------
# 11. Accuracy Graph
# -----------------------------------------------
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Test Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# -----------------------------------------------
# 12. Loss Graph
# -----------------------------------------------
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

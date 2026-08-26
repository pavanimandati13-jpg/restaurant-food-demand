"""
train_model.py
----------------
BEGINNER-FRIENDLY training script for the
Restaurant Food Demand Prediction project.

What this file does (in plain English):
1. Reads the restaurant orders CSV file.
2. Cleans/prepares the data so a neural network can understand it
   (computers only understand numbers, not words like "Monday").
3. Splits the data into a training set and a testing set.
4. Builds a simple neural network using TensorFlow/Keras.
5. Trains the network to predict "orders".
6. Checks how good the model is on data it has never seen.
7. Saves the trained model + the preprocessing tools so that
   app.py (our Flask website) can reuse them later.

Run this file with:
    python train_model.py
"""

import numpy as np
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ----------------------------------------------------------------
# STEP 0: Make results repeatable
# ----------------------------------------------------------------
np.random.seed(42)
tf.random.set_seed(42)

DATASET_PATH = os.path.join("dataset", "restaurant_demand.csv")
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# ----------------------------------------------------------------
# STEP 1: Load the dataset
# ----------------------------------------------------------------
print("Step 1: Loading dataset...")
df = pd.read_csv(DATASET_PATH)
print(f"   Loaded {len(df)} rows and {len(df.columns)} columns.")
print(df.head())

# ----------------------------------------------------------------
# STEP 2: Prepare / preprocess the data
# ----------------------------------------------------------------
# We won't use the raw "date" column directly in the model because
# a neural network cannot understand text dates. We already have
# day_of_week, month, is_weekend, and is_holiday which describe
# the date in a useful way, so we simply drop the raw date column.
print("\nStep 2: Preprocessing data...")

df = df.drop(columns=["date"])

# These are TEXT (categorical) columns. Neural networks need
# NUMBERS, so we convert each category to a number using
# LabelEncoder. Example: "Monday" -> 0, "Tuesday" -> 1, etc.
categorical_columns = ["day_of_week", "month", "weather", "food_category"]

encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le   # we save this encoder to reuse later in app.py

# Separate the input features (X) from the target we want to predict (y)
feature_columns = [
    "day_of_week", "month", "is_weekend", "is_holiday", "weather",
    "previous_day_orders", "number_of_customers", "food_category"
]

X = df[feature_columns].values
y = df["orders"].values

# ----------------------------------------------------------------
# STEP 3: Split into training data and testing data
# ----------------------------------------------------------------
# 80% of the data is used to TRAIN the model.
# 20% of the data is kept aside to TEST how well it learned.
print("\nStep 3: Splitting data into train/test sets (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"   Training rows: {len(X_train)}, Testing rows: {len(X_test)}")

# ----------------------------------------------------------------
# STEP 4: Scale the numbers
# ----------------------------------------------------------------
# Neural networks train much better when all input numbers are on
# a similar scale (for example, between -3 and 3) instead of some
# columns being small (0 or 1) and others being large (like 300).
# StandardScaler does this automatically for the inputs (X).
print("\nStep 4: Scaling features...")
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# We also scale the target (y = orders) because it makes training
# smoother. We will "un-scale" predictions back to real order
# numbers later using this same scaler.
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))

# ----------------------------------------------------------------
# STEP 5: Build a simple neural network
# ----------------------------------------------------------------
# This is a "feed-forward" neural network (also called a
# Multi-Layer Perceptron). It's the simplest type of deep
# learning model, perfect for beginners.
print("\nStep 5: Building the neural network...")

model = keras.Sequential([
    layers.Input(shape=(X_train_scaled.shape[1],)),
    layers.Dense(64, activation="relu"),   # hidden layer 1
    layers.Dense(32, activation="relu"),   # hidden layer 2
    layers.Dense(16, activation="relu"),   # hidden layer 3
    layers.Dense(1)                        # output layer: predicted orders
])

model.compile(
    optimizer="adam",
    loss="mean_squared_error",
    metrics=["mae"]   # mae = Mean Absolute Error, easy to understand
)

model.summary()

# ----------------------------------------------------------------
# STEP 6: Train the model
# ----------------------------------------------------------------
print("\nStep 6: Training the model...")

# EarlyStopping stops training automatically if the model stops
# improving, so we don't waste time or overfit the data.
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=15, restore_best_weights=True
)

history = model.fit(
    X_train_scaled, y_train_scaled,
    validation_split=0.2,
    epochs=200,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# ----------------------------------------------------------------
# STEP 7: Evaluate the model on test data (data it has NOT seen)
# ----------------------------------------------------------------
print("\nStep 7: Evaluating the model on the test set...")

y_pred_scaled = model.predict(X_test_scaled)

# Convert predictions and true values back to real order numbers
y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()
y_true = y_test  # already in real units

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

print(f"   Mean Absolute Error (MAE): {mae:.2f} orders")
print(f"   Root Mean Squared Error (RMSE): {rmse:.2f} orders")
print(f"   R^2 Score: {r2:.3f}  (closer to 1.0 is better)")

# ----------------------------------------------------------------
# STEP 8: Save everything the Flask app will need
# ----------------------------------------------------------------
print("\nStep 8: Saving model and preprocessing tools...")

model.save(os.path.join(MODEL_DIR, "food_demand_model.keras"))

with open(os.path.join(MODEL_DIR, "scaler_X.pkl"), "wb") as f:
    pickle.dump(scaler_X, f)

with open(os.path.join(MODEL_DIR, "scaler_y.pkl"), "wb") as f:
    pickle.dump(scaler_y, f)

with open(os.path.join(MODEL_DIR, "encoders.pkl"), "wb") as f:
    pickle.dump(encoders, f)

with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "wb") as f:
    pickle.dump(feature_columns, f)

print("\nAll done! Files saved inside the 'model/' folder:")
print("   - food_demand_model.keras  (the trained neural network)")
print("   - scaler_X.pkl             (scales input features)")
print("   - scaler_y.pkl             (scales/unscales the orders value)")
print("   - encoders.pkl             (converts text categories to numbers)")
print("   - feature_columns.pkl      (remembers the correct column order)")
print("\nYou can now run: python app.py")

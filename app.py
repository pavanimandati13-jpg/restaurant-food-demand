"""
app.py
-------
BEGINNER-FRIENDLY Flask web application for the
Restaurant Food Demand Prediction project.

What this file does:
1. Loads the trained neural network model + the preprocessing
   tools (scalers and encoders) that we saved in train_model.py.
2. Shows a simple web page (templates/index.html) with a form.
3. When the user fills the form and clicks "Predict Food Demand",
   this file takes those inputs, prepares them exactly like we
   did during training, and asks the model for a prediction.
4. Sends the predicted number of orders back to the web page.

Run this file with:
    python app.py

Then open your browser at:
    http://127.0.0.1:5000
"""

import os
import pickle
import numpy as np
from flask import Flask, render_template, request

import tensorflow as tf
from tensorflow import keras

app = Flask(__name__)

MODEL_DIR = "model"

# ----------------------------------------------------------------
# Load the trained model and preprocessing tools ONCE when the
# server starts (not every time someone visits the page - that
# would be slow).
# ----------------------------------------------------------------
model_path = os.path.join(MODEL_DIR, "food_demand_model.keras")

model = None
scaler_X = None
scaler_y = None
encoders = None
feature_columns = None
load_error = None

try:
    model = keras.models.load_model(model_path)

    with open(os.path.join(MODEL_DIR, "scaler_X.pkl"), "rb") as f:
        scaler_X = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "scaler_y.pkl"), "rb") as f:
        scaler_y = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "encoders.pkl"), "rb") as f:
        encoders = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "rb") as f:
        feature_columns = pickle.load(f)

    print("Model and preprocessing tools loaded successfully!")

except Exception as e:
    # We don't crash the app - instead we show a friendly error
    # message on the web page telling the user to train the model
    # first.
    load_error = str(e)
    print("WARNING: Could not load model files.")
    print("Did you run 'python train_model.py' first?")
    print(f"Details: {load_error}")


# Dropdown options shown on the website (must match the dataset)
DAY_OPTIONS = ["Monday", "Tuesday", "Wednesday", "Thursday",
               "Friday", "Saturday", "Sunday"]
MONTH_OPTIONS = ["January", "February", "March", "April", "May", "June",
                  "July", "August", "September", "October", "November", "December"]
WEATHER_OPTIONS = ["Sunny", "Rainy", "Cloudy", "Stormy", "Cold"]
FOOD_CATEGORY_OPTIONS = ["Pizza", "Burger", "Biryani", "Chinese", "Desserts", "Beverages"]


def safe_encode(encoder, value, fallback_classes):
    """
    Converts a text value (like "Monday") into the number the
    model expects, using the SAME encoder created during training.

    If the value was never seen during training (shouldn't happen
    with our dropdowns, but just in case), we fall back to the
    first known class so the app never crashes.
    """
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    else:
        return int(encoder.transform([encoder.classes_[0]])[0])


@app.route("/", methods=["GET"])
def home():
    """Shows the main page with the empty input form."""
    return render_template(
        "index.html",
        days=DAY_OPTIONS,
        months=MONTH_OPTIONS,
        weathers=WEATHER_OPTIONS,
        food_categories=FOOD_CATEGORY_OPTIONS,
        prediction=None,
        error=None if model is not None else
              "Model not found. Please run 'python train_model.py' first."
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Reads the form values submitted by the user, converts them
    into the format the model expects, and returns a prediction.
    """
    if model is None:
        return render_template(
            "index.html",
            days=DAY_OPTIONS,
            months=MONTH_OPTIONS,
            weathers=WEATHER_OPTIONS,
            food_categories=FOOD_CATEGORY_OPTIONS,
            prediction=None,
            error="Model not found. Please run 'python train_model.py' first."
        )

    try:
        # ------------------------------------------------------
        # 1. Read raw values from the submitted form
        # ------------------------------------------------------
        day_of_week = request.form["day_of_week"]
        month = request.form["month"]
        is_weekend = 1 if request.form["is_weekend"] == "Yes" else 0
        is_holiday = 1 if request.form["is_holiday"] == "Yes" else 0
        weather = request.form["weather"]
        previous_day_orders = float(request.form["previous_day_orders"])
        number_of_customers = float(request.form["number_of_customers"])
        food_category = request.form["food_category"]

        # ------------------------------------------------------
        # 2. Encode text values into numbers (same way as training)
        # ------------------------------------------------------
        day_encoded = safe_encode(encoders["day_of_week"], day_of_week, DAY_OPTIONS)
        month_encoded = safe_encode(encoders["month"], month, MONTH_OPTIONS)
        weather_encoded = safe_encode(encoders["weather"], weather, WEATHER_OPTIONS)
        food_encoded = safe_encode(encoders["food_category"], food_category, FOOD_CATEGORY_OPTIONS)

        # ------------------------------------------------------
        # 3. Build the feature row IN THE SAME ORDER used in training
        # ------------------------------------------------------
        row = {
            "day_of_week": day_encoded,
            "month": month_encoded,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "weather": weather_encoded,
            "previous_day_orders": previous_day_orders,
            "number_of_customers": number_of_customers,
            "food_category": food_encoded,
        }
        input_array = np.array([[row[col] for col in feature_columns]])

        # ------------------------------------------------------
        # 4. Scale the input exactly like during training
        # ------------------------------------------------------
        input_scaled = scaler_X.transform(input_array)

        # ------------------------------------------------------
        # 5. Ask the model for a prediction
        # ------------------------------------------------------
        prediction_scaled = model.predict(input_scaled)

        # ------------------------------------------------------
        # 6. Convert the scaled prediction back to a real order count
        # ------------------------------------------------------
        prediction_real = scaler_y.inverse_transform(prediction_scaled)
        predicted_orders = int(round(float(prediction_real[0][0])))
        predicted_orders = max(0, predicted_orders)  # orders can't be negative

        return render_template(
            "index.html",
            days=DAY_OPTIONS,
            months=MONTH_OPTIONS,
            weathers=WEATHER_OPTIONS,
            food_categories=FOOD_CATEGORY_OPTIONS,
            prediction=predicted_orders,
            error=None,
            # Keep the user's selections filled in after predicting
            form_values=request.form
        )

    except Exception as e:
        return render_template(
            "index.html",
            days=DAY_OPTIONS,
            months=MONTH_OPTIONS,
            weathers=WEATHER_OPTIONS,
            food_categories=FOOD_CATEGORY_OPTIONS,
            prediction=None,
            error=f"Something went wrong: {e}"
        )


if __name__ == "__main__":
    # debug=True automatically reloads the server when you edit
    # code, and shows helpful error pages. Turn this off (False)
    # if you ever deploy this for real use.
    app.run(debug=True)

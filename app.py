import os
import pickle
import numpy as np

from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

model = None
scaler_X = None
scaler_y = None
encoders = None
feature_columns = None
load_error = None


DAY_OPTIONS = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

MONTH_OPTIONS = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

WEATHER_OPTIONS = [
    "Sunny", "Rainy", "Cloudy", "Stormy", "Cold"
]

FOOD_CATEGORY_OPTIONS = [
    "Pizza", "Burger", "Biryani",
    "Chinese", "Desserts", "Beverages"
]


def load_model_files():

    global model
    global scaler_X
    global scaler_y
    global encoders
    global feature_columns
    global load_error

    if model is not None:
        return True

    try:

        print("Loading TensorFlow model...")

        # Import TensorFlow only when needed
        from tensorflow import keras

        model_path = os.path.join(
            MODEL_DIR,
            "food_demand_model.keras"
        )

        scaler_X_path = os.path.join(
            MODEL_DIR,
            "scaler_X.pkl"
        )

        scaler_y_path = os.path.join(
            MODEL_DIR,
            "scaler_y.pkl"
        )

        encoders_path = os.path.join(
            MODEL_DIR,
            "encoders.pkl"
        )

        feature_columns_path = os.path.join(
            MODEL_DIR,
            "feature_columns.pkl"
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)

        print("Loading model...")

        model = keras.models.load_model(
            model_path,
            compile=False
        )

        print("Loading preprocessing files...")

        with open(scaler_X_path, "rb") as f:
            scaler_X = pickle.load(f)

        with open(scaler_y_path, "rb") as f:
            scaler_y = pickle.load(f)

        with open(encoders_path, "rb") as f:
            encoders = pickle.load(f)

        with open(feature_columns_path, "rb") as f:
            feature_columns = pickle.load(f)

        print("Model and preprocessing tools loaded successfully!")

        load_error = None

        return True

    except Exception as e:

        load_error = str(e)

        print("MODEL LOAD ERROR:")
        print(load_error)

        return False


def safe_encode(encoder, value):

    if value in encoder.classes_:
        return int(
            encoder.transform([value])[0]
        )

    return int(
        encoder.transform(
            [encoder.classes_[0]]
        )[0]
    )


@app.route("/")
def home():

    return render_template(
        "index.html",
        days=DAY_OPTIONS,
        months=MONTH_OPTIONS,
        weathers=WEATHER_OPTIONS,
        food_categories=FOOD_CATEGORY_OPTIONS,
        prediction=None,
        error=None
    )


@app.route("/health")
def health():

    return {
        "status": "ok"
    }, 200


@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Load model only when prediction is requested
        if not load_model_files():

            return render_template(
                "index.html",
                days=DAY_OPTIONS,
                months=MONTH_OPTIONS,
                weathers=WEATHER_OPTIONS,
                food_categories=FOOD_CATEGORY_OPTIONS,
                prediction=None,
                error=f"Model error: {load_error}",
                form_values=request.form
            )

        day_of_week = request.form.get(
            "day_of_week"
        )

        month = request.form.get(
            "month"
        )

        weather = request.form.get(
            "weather"
        )

        food_category = request.form.get(
            "food_category"
        )

        is_weekend = (
            1
            if request.form.get("is_weekend") == "Yes"
            else 0
        )

        is_holiday = (
            1
            if request.form.get("is_holiday") == "Yes"
            else 0
        )

        previous_day_orders = float(
            request.form.get(
                "previous_day_orders"
            )
        )

        number_of_customers = float(
            request.form.get(
                "number_of_customers"
            )
        )

        day_encoded = safe_encode(
            encoders["day_of_week"],
            day_of_week
        )

        month_encoded = safe_encode(
            encoders["month"],
            month
        )

        weather_encoded = safe_encode(
            encoders["weather"],
            weather
        )

        food_encoded = safe_encode(
            encoders["food_category"],
            food_category
        )

        row = {
            "day_of_week": day_encoded,
            "month": month_encoded,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "weather": weather_encoded,
            "previous_day_orders": previous_day_orders,
            "number_of_customers": number_of_customers,
            "food_category": food_encoded
        }

        input_array = np.array(
            [
                [
                    row[col]
                    for col in feature_columns
                ]
            ],
            dtype=np.float32
        )

        input_scaled = scaler_X.transform(
            input_array
        )

        print("Running prediction...")

        prediction_scaled = model.predict(
            input_scaled,
            verbose=0
        )

        prediction_real = scaler_y.inverse_transform(
            prediction_scaled
        )

        predicted_orders = int(
            round(
                float(
                    prediction_real[0][0]
                )
            )
        )

        predicted_orders = max(
            0,
            predicted_orders
        )

        print(
            "Predicted orders:",
            predicted_orders
        )

        return render_template(
            "index.html",
            days=DAY_OPTIONS,
            months=MONTH_OPTIONS,
            weathers=WEATHER_OPTIONS,
            food_categories=FOOD_CATEGORY_OPTIONS,
            prediction=predicted_orders,
            error=None,
            form_values=request.form
        )

    except Exception as e:

        print("PREDICTION ERROR:")
        print(str(e))

        return render_template(
            "index.html",
            days=DAY_OPTIONS,
            months=MONTH_OPTIONS,
            weathers=WEATHER_OPTIONS,
            food_categories=FOOD_CATEGORY_OPTIONS,
            prediction=None,
            error=f"Prediction error: {e}",
            form_values=request.form
        )


if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )


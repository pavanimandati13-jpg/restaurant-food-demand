import os
import pickle
import numpy as np

from flask import Flask, render_template, request

app = Flask(__name__)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")


# ============================================================
# MODEL VARIABLES
# ============================================================

model = None
scaler_X = None
scaler_y = None
encoders = None
feature_columns = None
load_error = None


# ============================================================
# DROPDOWN OPTIONS
# ============================================================

DAY_OPTIONS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

MONTH_OPTIONS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December"
]

WEATHER_OPTIONS = [
    "Sunny",
    "Rainy",
    "Cloudy",
    "Stormy",
    "Cold"
]

FOOD_CATEGORY_OPTIONS = [
    "Pizza",
    "Burger",
    "Biryani",
    "Chinese",
    "Desserts",
    "Beverages"
]


# ============================================================
# LOAD MODEL FILES
# ============================================================

def load_model_files():

    global model
    global scaler_X
    global scaler_y
    global encoders
    global feature_columns
    global load_error

    # Already loaded
    if model is not None:
        return True

    try:

        print("======================================")
        print("Loading scikit-learn model...")
        print("======================================")

        # ----------------------------------------------------
        # Model path
        # ----------------------------------------------------

        model_path = os.path.join(
            MODEL_DIR,
            "food_demand_model.pkl"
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

        # ----------------------------------------------------
        # Check files exist
        # ----------------------------------------------------

        required_files = [
            model_path,
            scaler_X_path,
            scaler_y_path,
            encoders_path,
            feature_columns_path
        ]

        for file_path in required_files:

            if not os.path.exists(file_path):

                raise FileNotFoundError(
                    f"Required model file not found: {file_path}"
                )

        # ----------------------------------------------------
        # Load scikit-learn model
        # ----------------------------------------------------

        print("Loading model...")

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        print("Model loaded successfully.")

        # ----------------------------------------------------
        # Load scaler X
        # ----------------------------------------------------

        print("Loading scaler_X...")

        with open(scaler_X_path, "rb") as f:
            scaler_X = pickle.load(f)

        # ----------------------------------------------------
        # Load scaler Y
        # ----------------------------------------------------

        print("Loading scaler_y...")

        with open(scaler_y_path, "rb") as f:
            scaler_y = pickle.load(f)

        # ----------------------------------------------------
        # Load encoders
        # ----------------------------------------------------

        print("Loading encoders...")

        with open(encoders_path, "rb") as f:
            encoders = pickle.load(f)

        # ----------------------------------------------------
        # Load feature columns
        # ----------------------------------------------------

        print("Loading feature columns...")

        with open(feature_columns_path, "rb") as f:
            feature_columns = pickle.load(f)

        print("======================================")
        print("Model and preprocessing tools loaded!")
        print("======================================")

        print("Feature columns:")
        print(feature_columns)

        load_error = None

        return True

    except Exception as e:

        load_error = str(e)

        print("======================================")
        print("MODEL LOAD ERROR")
        print("======================================")
        print(load_error)
        print("======================================")

        return False


# ============================================================
# SAFE ENCODING
# ============================================================

def safe_encode(encoder, value):

    if value is None:
        raise ValueError("Missing categorical value.")

    if value in encoder.classes_:

        return int(
            encoder.transform([value])[0]
        )

    # Fallback to first known class
    print(
        f"WARNING: '{value}' was not found in encoder. "
        f"Using '{encoder.classes_[0]}' instead."
    )

    return int(
        encoder.transform(
            [encoder.classes_[0]]
        )[0]
    )


# ============================================================
# COMMON TEMPLATE DATA
# ============================================================

def template_data():

    return {
        "days": DAY_OPTIONS,
        "months": MONTH_OPTIONS,
        "weathers": WEATHER_OPTIONS,
        "food_categories": FOOD_CATEGORY_OPTIONS
    }


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/", methods=["GET"])
def home():

    data = template_data()

    data.update({
        "prediction": None,
        "error": None
    })

    return render_template(
        "index.html",
        **data
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health", methods=["GET"])
def health():

    # Try loading model so health check can detect problems
    if not load_model_files():

        return {
            "status": "error",
            "message": load_error
        }, 500

    return {
        "status": "ok",
        "model": "scikit-learn",
        "message": "Restaurant food demand prediction API is running"
    }, 200


# ============================================================
# PREDICTION
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # ----------------------------------------------------
        # Load model
        # ----------------------------------------------------

        if not load_model_files():

            data = template_data()

            data.update({
                "prediction": None,
                "error": f"Model error: {load_error}",
                "form_values": request.form
            })

            return render_template(
                "index.html",
                **data
            )

        # ----------------------------------------------------
        # Read form values
        # ----------------------------------------------------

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

        weekend_value = request.form.get(
            "is_weekend"
        )

        holiday_value = request.form.get(
            "is_holiday"
        )

        previous_day_orders_value = request.form.get(
            "previous_day_orders"
        )

        number_of_customers_value = request.form.get(
            "number_of_customers"
        )

        # ----------------------------------------------------
        # Validate numeric inputs
        # ----------------------------------------------------

        if previous_day_orders_value is None:
            raise ValueError(
                "Previous day orders is required."
            )

        if number_of_customers_value is None:
            raise ValueError(
                "Number of customers is required."
            )

        previous_day_orders = float(
            previous_day_orders_value
        )

        number_of_customers = float(
            number_of_customers_value
        )

        # ----------------------------------------------------
        # Convert Yes/No to 1/0
        # ----------------------------------------------------

        is_weekend = (
            1
            if weekend_value == "Yes"
            else 0
        )

        is_holiday = (
            1
            if holiday_value == "Yes"
            else 0
        )

        # ----------------------------------------------------
        # Encode categorical values
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Create input row
        # ----------------------------------------------------

        row = {

            "day_of_week":
                day_encoded,

            "month":
                month_encoded,

            "is_weekend":
                is_weekend,

            "is_holiday":
                is_holiday,

            "weather":
                weather_encoded,

            "previous_day_orders":
                previous_day_orders,

            "number_of_customers":
                number_of_customers,

            "food_category":
                food_encoded
        }

        # ----------------------------------------------------
        # Put columns in EXACT training order
        # ----------------------------------------------------

        input_array = np.array(
            [
                [
                    row[column]
                    for column in feature_columns
                ]
            ],
            dtype=np.float64
        )

        print("======================================")
        print("Input:")
        print(input_array)
        print("======================================")

        # ----------------------------------------------------
        # Scale input
        # ----------------------------------------------------

        input_scaled = scaler_X.transform(
            input_array
        )

        # ----------------------------------------------------
        # Predict using scikit-learn model
        # ----------------------------------------------------

        print("Running prediction...")

        prediction_scaled = model.predict(
            input_scaled
        )

        print(
            "Scaled prediction:",
            prediction_scaled
        )

        # ----------------------------------------------------
        # Convert prediction back to real orders
        # ----------------------------------------------------

        prediction_scaled = np.asarray(
            prediction_scaled
        ).reshape(-1, 1)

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

        # Orders cannot be negative
        predicted_orders = max(
            0,
            predicted_orders
        )

        print("======================================")
        print(
            "Predicted orders:",
            predicted_orders
        )
        print("======================================")

        # ----------------------------------------------------
        # Send result to webpage
        # ----------------------------------------------------

        data = template_data()

        data.update({
            "prediction": predicted_orders,
            "error": None,
            "form_values": request.form
        })

        return render_template(
            "index.html",
            **data
        )

    except Exception as e:

        print("======================================")
        print("PREDICTION ERROR")
        print("======================================")
        print(str(e))
        print("======================================")

        data = template_data()

        data.update({
            "prediction": None,
            "error": f"Prediction error: {e}",
            "form_values": request.form
        })

        return render_template(
            "index.html",
            **data
        )


# ============================================================
# RUN APP
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )

    print("======================================")
    print("Starting Restaurant Food Demand App")
    print("Port:", port)
    print("======================================")

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )

# 🍽️ Restaurant Food Demand Prediction Using Deep Learning

A complete, beginner-friendly final-year project that predicts how many
food orders a restaurant will get, using a simple neural network built
with **TensorFlow/Keras**, served through a **Flask** web application.

---

## 📁 Project Structure

```
restaurant-food-demand/
│
├── app.py                     # Flask web application (loads model, makes predictions)
├── train_model.py             # Trains the neural network and saves it
├── generate_dataset.py        # (Optional) script used to create the sample dataset
├── requirements.txt           # List of Python libraries needed
├── README.md                  # This file
│
├── dataset/
│   └── restaurant_demand.csv  # Sample dataset (1200 rows)
│
├── model/                     # Trained model files are saved here after training
│   ├── food_demand_model.keras
│   ├── scaler_X.pkl
│   ├── scaler_y.pkl
│   ├── encoders.pkl
│   └── feature_columns.pkl
│
├── templates/
│   └── index.html             # The webpage (HTML)
│
└── static/
    └── style.css               # The webpage styling (CSS)
```

---

## 🧠 What This Project Does

1. We have a dataset of past restaurant orders with details like the day
   of the week, month, weather, number of customers, etc.
2. We train a small neural network (deep learning model) that learns the
   relationship between these details and the number of orders.
3. We build a simple website where a user can enter today's details
   (day, weather, number of customers, etc.) and click **"Predict Food
   Demand"**.
4. The trained model instantly predicts how many orders to expect, e.g.:

   **Predicted Food Demand: 125 orders**

This kind of prediction helps restaurants plan staff, ingredients, and
inventory in advance.

---

## 🪜 Step-by-Step: How to Run This Project

You do **not** need to be an expert. Just follow these steps one by one.

### 1. Open the Project in VS Code

1. Download and unzip the project folder (`restaurant-food-demand`).
2. Open **VS Code**.
3. Click **File → Open Folder...** and select the `restaurant-food-demand`
   folder.
4. Open a terminal inside VS Code: **Terminal → New Terminal**.

> Make sure you have **Python 3.11** (or any Python 3.9+) installed.
> Check by typing in the terminal:
> ```
> python --version
> ```

---

### 2. Create a Virtual Environment

A virtual environment keeps this project's Python libraries separate
from other projects on your computer.

In the VS Code terminal, run:

**Windows:**
```
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```
python3 -m venv venv
source venv/bin/activate
```

After activation, you should see `(venv)` at the start of your terminal
line. This means it worked ✅

---

### 3. Install the Requirements

With the virtual environment active, run:

```
pip install -r requirements.txt
```

This installs Pandas, NumPy, Scikit-learn, TensorFlow, and Flask.
It may take a few minutes — that's normal.

---

### 4. Train the Model

Run:

```
python train_model.py
```

What happens:
- It loads `dataset/restaurant_demand.csv`
- Prepares/cleans the data
- Builds and trains a neural network
- Prints accuracy results (MAE, RMSE, R² Score)
- Saves the trained model into the `model/` folder

You only need to do this **once** (or again if you change the dataset).
It should take 1–3 minutes on a normal laptop.

---

### 5. Run the Flask App

Once training is done, start the website with:

```
python app.py
```

You should see something like:

```
 * Running on http://127.0.0.1:5000
```

---

### 6. Open the Website

1. Open your browser (Chrome, Edge, Firefox, etc.).
2. Go to: **http://127.0.0.1:5000**
3. Fill in the form:
   - Day of Week
   - Month
   - Weekend? (Yes/No)
   - Holiday? (Yes/No)
   - Weather
   - Previous Day Orders
   - Number of Customers
   - Food Category
4. Click **"Predict Food Demand"**.
5. See your result, e.g. **Predicted Food Demand: 125 orders**.

To stop the server, go back to the terminal and press `CTRL + C`.

---

## ❗ Common Errors and How to Fix Them

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'flask'` | Requirements not installed, or venv not active | Activate the virtual environment, then run `pip install -r requirements.txt` again |
| `Model not found. Please run 'python train_model.py' first.` | You ran `app.py` before training | Run `python train_model.py` first, then run `app.py` |
| `Address already in use` / port 5000 busy | Another program is using port 5000, or app is already running | Close the other terminal/app, or edit `app.py`'s last line to `app.run(debug=True, port=5001)` |
| `FileNotFoundError: dataset/restaurant_demand.csv` | You are running commands from the wrong folder | In the terminal, make sure you're inside the `restaurant-food-demand` folder before running commands |
| Predictions look the same every time | You may not have retrained after changing the dataset | Delete the `model/` folder contents and re-run `python train_model.py` |
| `pip` not recognized | Python not added to PATH, or wrong terminal | Reopen VS Code terminal after installing Python, or use `python -m pip install -r requirements.txt` |
| TensorFlow install is slow/fails on old PCs | TensorFlow is a large library | Make sure you have a 64-bit Python 3.9–3.11 install and a stable internet connection |

---

## 🎓 Basic Viva Questions and Answers

**Q1: What problem does this project solve?**
A: It predicts the number of food orders a restaurant will receive on a
given day, based on factors like day of the week, weather, holidays,
and number of customers. This helps restaurants plan staffing and
inventory in advance.

**Q2: What type of machine learning is this — supervised or unsupervised?**
A: Supervised learning. We train the model using historical data where
the correct answer (actual number of orders) is already known.

**Q3: What type of problem is this — classification or regression?**
A: Regression, because we are predicting a continuous number (the count
of orders), not a category/class.

**Q4: Why did you use a neural network instead of a simple algorithm like Linear Regression?**
A: A neural network can learn more complex, non-linear patterns in data
(for example, how weather and weekends interact together to affect
orders). It's also a good way to demonstrate deep learning concepts
for this project, even though simpler models could also work.

**Q5: What is the architecture of your neural network?**
A: It's a simple feed-forward neural network (Multi-Layer Perceptron)
with an input layer, three hidden layers (64, 32, and 16 neurons using
ReLU activation), and one output neuron that predicts the number of
orders.

**Q6: What is "ReLU" and why did you use it?**
A: ReLU (Rectified Linear Unit) is an activation function that outputs
the input directly if it's positive, otherwise outputs zero. It helps
the network learn non-linear patterns and trains faster than older
activation functions.

**Q7: Why do you scale/normalize the data before training?**
A: Because our features have very different ranges (e.g., "is_weekend"
is 0 or 1, but "number_of_customers" could be 100+). Scaling puts all
features on a similar range so the neural network can learn efficiently
and doesn't get biased toward large-value features.

**Q8: What is a LabelEncoder and why did you use it?**
A: LabelEncoder converts text categories (like "Monday", "Rainy") into
numbers (like 0, 1, 2) because neural networks can only process
numeric data, not raw text.

**Q9: How did you evaluate your model?**
A: We split the data into training (80%) and testing (20%) sets. After
training, we measured performance on the unseen test set using MAE
(Mean Absolute Error), RMSE (Root Mean Squared Error), and R² Score.

**Q10: What is Mean Absolute Error (MAE)?**
A: It's the average difference between the predicted orders and the
actual orders, ignoring whether the prediction was too high or too low.
A lower MAE means better predictions.

**Q11: What is R² Score?**
A: R² (R-squared) tells us how well the model's predictions match the
actual data, on a scale where 1.0 means a perfect prediction and 0
means the model is no better than simply guessing the average.

**Q12: What is "EarlyStopping" and why is it used?**
A: EarlyStopping monitors the model's performance during training and
stops training automatically once the model stops improving. This
saves time and helps prevent overfitting (memorizing the training data
instead of learning general patterns).

**Q13: What is overfitting?**
A: Overfitting happens when a model learns the training data too
closely — including its noise and randomness — so it performs very
well on training data but poorly on new, unseen data.

**Q14: Why did you split data into train and test sets?**
A: To fairly evaluate the model. Testing on data the model has already
seen during training would give a falsely optimistic result, so we
keep 20% of the data hidden from training and use it only for testing.

**Q15: What is Flask, and what role does it play in this project?**
A: Flask is a lightweight Python web framework. It powers the backend
of the website — it receives the user's form input, sends it to the
trained model for prediction, and returns the result to the webpage.

**Q16: How does the website communicate with the trained model?**
A: When the user submits the form, Flask receives the input values,
converts/encodes/scales them exactly like during training, feeds them
into the loaded Keras model using `model.predict()`, and converts the
result back into a real order count to display.

**Q17: Why did you save the scalers and encoders, not just the model?**
A: The model only understands scaled, numeric input in a specific
format. To make an accurate prediction on new input, we must transform
it using the exact same scalers/encoders used during training —
otherwise the numbers would be inconsistent and predictions would be
wrong.

**Q18: Can this model work with real restaurant data?**
A: Yes. You would replace the sample CSV file with real historical
order data (in the same column format) and retrain the model using
`train_model.py`.

**Q19: What are the limitations of this project?**
A: The sample dataset is synthetically generated, so real-world data
may have more complex patterns. The model also doesn't account for
external factors like local events, marketing promotions, or sudden
price changes unless such data is included.

**Q20: How could this project be improved in the future?**
A: Possible improvements include using real historical data, adding
more features (like promotions or local events), trying more advanced
models (e.g., LSTM for time-series patterns), and deploying the app
online using a cloud service.

---

## 🛠️ Technologies Used

- **Python 3.11**
- **TensorFlow / Keras** — building and training the neural network
- **Pandas & NumPy** — data loading and processing
- **Scikit-learn** — data splitting, scaling, and evaluation metrics
- **Flask** — web application backend
- **HTML/CSS** — front-end webpage

---

## 📌 Notes

- The dataset (`dataset/restaurant_demand.csv`) is a realistic **sample**
  dataset generated for learning purposes with 1200 rows. You can replace
  it with real data (keeping the same column names) and retrain the model.
- No React, Node.js, Docker, or cloud services are used — everything
  runs locally with plain Python, Flask, and HTML/CSS, making it simple
  to understand, run, and explain in a viva.

Good luck with your final year project! 🎉

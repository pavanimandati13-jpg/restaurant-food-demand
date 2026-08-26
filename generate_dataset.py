"""
generate_dataset.py
--------------------
This script creates a REALISTIC sample dataset for the
Restaurant Food Demand Prediction project.

You do NOT need to run this file if the dataset is already
provided in dataset/restaurant_demand.csv. It is included only
so you understand where the data came from and can regenerate
or extend it if you like.

Beginner note: We are just using simple math + randomness to
create numbers that behave like real restaurant order data
(more orders on weekends, holidays, and bad-weather delivery
days, etc.)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Setting a seed means we get the SAME random numbers every time
# we run this script. This makes results repeatable.
np.random.seed(42)

# ----------------------------------------------------------------
# 1. Basic settings
# ----------------------------------------------------------------
NUM_ROWS = 1200  # more than the required 1000 rows
START_DATE = datetime(2022, 1, 1)

days_of_week = ["Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"]

months = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]

weather_options = ["Sunny", "Rainy", "Cloudy", "Stormy", "Cold"]

food_categories = ["Pizza", "Burger", "Biryani", "Chinese", "Desserts", "Beverages"]

# A simple list of a few known holidays (for realism).
# In a real project you might use a holiday calendar library.
holiday_dates = {
    "2022-01-01", "2022-01-26", "2022-08-15", "2022-10-02", "2022-12-25",
    "2023-01-01", "2023-01-26", "2023-08-15", "2023-10-02", "2023-12-25",
    "2024-01-01", "2024-01-26", "2024-08-15", "2024-10-02", "2024-12-25",
}

rows = []
previous_day_orders = 80  # starting point for the very first day

for i in range(NUM_ROWS):
    current_date = START_DATE + timedelta(days=i)
    date_str = current_date.strftime("%Y-%m-%d")

    day_name = days_of_week[current_date.weekday()]
    month_name = months[current_date.month - 1]
    is_weekend = 1 if day_name in ["Saturday", "Sunday"] else 0
    is_holiday = 1 if date_str in holiday_dates else 0

    weather = np.random.choice(
        weather_options, p=[0.40, 0.20, 0.20, 0.10, 0.10]
    )

    food_category = np.random.choice(food_categories)

    # Number of customers depends on weekend/holiday + randomness
    base_customers = 60
    if is_weekend:
        base_customers += 25
    if is_holiday:
        base_customers += 35
    if weather == "Rainy":
        base_customers -= 10
    if weather == "Stormy":
        base_customers -= 20
    if weather == "Sunny":
        base_customers += 5

    number_of_customers = max(
        10, int(np.random.normal(base_customers, 12))
    )

    # ------------------------------------------------------------
    # Orders formula (this is the "hidden pattern" the neural
    # network will try to learn from the data)
    # ------------------------------------------------------------
    orders = 0.9 * number_of_customers          # more customers -> more orders
    orders += 0.15 * previous_day_orders        # trend from previous day
    orders += 20 if is_weekend else 0
    orders += 25 if is_holiday else 0

    if weather == "Rainy":
        orders += 10   # people order delivery more when it rains
    elif weather == "Stormy":
        orders -= 15   # too stormy, fewer orders overall
    elif weather == "Sunny":
        orders += 5

    if food_category in ["Pizza", "Burger"]:
        orders += 8    # popular categories

    # add random daily noise so it's not a perfect formula
    orders += np.random.normal(0, 8)

    orders = max(5, int(round(orders)))

    rows.append([
        date_str, day_name, month_name, is_weekend, is_holiday,
        weather, previous_day_orders, number_of_customers,
        food_category, orders
    ])

    previous_day_orders = orders  # today's orders become "previous" for next row

df = pd.DataFrame(rows, columns=[
    "date", "day_of_week", "month", "is_weekend", "is_holiday",
    "weather", "previous_day_orders", "number_of_customers",
    "food_category", "orders"
])

df.to_csv("dataset/restaurant_demand.csv", index=False)
print(f"Dataset created with {len(df)} rows -> dataset/restaurant_demand.csv")
print(df.head())

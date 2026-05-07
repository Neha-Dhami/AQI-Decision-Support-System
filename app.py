from flask import Flask, render_template, request
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load dataset
data = pd.read_csv("aqi_data.csv")
data.columns = data.columns.str.strip()

# Clean data
for col in ["City", "Location", "Month"]:
    data[col] = data[col].astype(str).str.strip()

for col in ["PM2.5", "PM10", "AQI"]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna()

# Encoding
le_month = LabelEncoder()
le_location = LabelEncoder()

data["Month_enc"] = le_month.fit_transform(data["Month"])
data["Location_enc"] = le_location.fit_transform(data["Location"])

# ML Model
X = data[["Month_enc", "Location_enc", "PM2.5", "PM10"]]
y = data["AQI"]

model = DecisionTreeRegressor()
model.fit(X, y)


def aqi_status(aqi):
    if aqi <= 50:
        return "Good", "green"
    elif aqi <= 100:
        return "Moderate", "orange"
    else:
        return "Unhealthy", "red"


def health_risk(aqi, age, health):
    score = 0

    if aqi > 100:
        score += 40

    if age > 50:
        score += 20

    if health == "sensitive":
        score += 20

    if health == "patient":
        score += 40

    score = min(score, 100)

    if score < 30:
        level = "LOW 😊"
    elif score < 60:
        level = "MEDIUM 😐"
    else:
        level = "HIGH 🚨"

    return score, level


def activity_suggestion(aqi):
    if aqi <= 50:
        return "Outdoor activities are safe."
    elif aqi <= 100:
        return "Light outdoor activity is okay."
    else:
        return "Avoid outdoor activity."


def pollution_source(pm25, pm10):
    if pm10 > pm25:
        return "Traffic, road dust and construction may be the major sources."
    else:
        return "Smoke, burning fuels and fine particles may be the major sources."


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/form")
def form():
    return render_template("index.html")


@app.route("/predict")
def predict():
    city = request.args.get("city").strip()
    location = request.args.get("location").strip()
    month = request.args.get("month").strip()

    age = int(request.args.get("age"))

    # Age validation
    if age <= 0 or age > 120:
        return "Invalid age. Please enter age between 1 and 120."

    health = request.args.get("health")

    selected = data[
        (data["City"] == city) &
        (data["Location"] == location) &
        (data["Month"] == month)
    ]

    if selected.empty:
        return "No data found for selected city, location and month."

    row = selected.iloc[0]

    pm25 = float(row["PM2.5"])
    pm10 = float(row["PM10"])

    month_encoded = le_month.transform([month])[0]
    location_encoded = le_location.transform([location])[0]

    aqi = round(
        model.predict([[month_encoded, location_encoded, pm25, pm10]])[0],
        2
    )

    future_aqi = round(aqi * 1.05, 2)

    total = pm25 + pm10

    pm25_percent = round((pm25 / total) * 100, 2)
    pm10_percent = round((pm10 / total) * 100, 2)

    risk, risk_level = health_risk(aqi, age, health)

    activity = activity_suggestion(aqi)
    source = pollution_source(pm25, pm10)

    month_data = data[data["Month"] == month]

    locations = month_data["Location"].tolist()
    aqi_values = month_data["AQI"].tolist()

    best_row = month_data.loc[month_data["AQI"].idxmin()]
    worst_row = month_data.loc[month_data["AQI"].idxmax()]

    best_location = best_row["Location"]
    best_aqi = best_row["AQI"]

    worst_location = worst_row["Location"]
    worst_aqi = worst_row["AQI"]

    status, color = aqi_status(aqi)

    main_pollutant = "PM10" if pm10 > pm25 else "PM2.5"

    return render_template(
        "result.html",
        city=city,
        location=location,
        month=month,
        age=age,
        health=health,
        pm25=pm25,
        pm10=pm10,
        aqi=aqi,
        future_aqi=future_aqi,
        pm25_percent=pm25_percent,
        pm10_percent=pm10_percent,
        risk=risk,
        risk_level=risk_level,
        activity=activity,
        source=source,
        locations=locations,
        aqi_values=aqi_values,
        best_location=best_location,
        best_aqi=best_aqi,
        worst_location=worst_location,
        worst_aqi=worst_aqi,
        status=status,
        color=color,
        main_pollutant=main_pollutant
    )


if __name__ == "__main__":
    app.run(debug=True)
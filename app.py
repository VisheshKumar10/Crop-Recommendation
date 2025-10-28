from flask import Flask, render_template, request
import joblib
import random
import pandas as pd

app = Flask(__name__)

# Load your trained model
model = joblib.load(open("crop_model.pkl", "rb"))

# ---------------- Ranges ---------------- #
soil_to_npk_range = {
    "clay": [(85, 95), (35, 45), (35, 45)],
    "sandy": [(15, 25), (10, 20), (15, 25)],
    "loamy": [(55, 65), (50, 60), (40, 50)],
    "red": [(50, 60), (25, 35), (30, 40)],
    "black": [(80, 90), (40, 50), (40, 50)],
    "laterite": [(30, 45), (15, 25), (20, 30)],
    "alluvial": [(60, 70), (35, 45), (35, 45)],
}

weather_to_temp_range = {
    "hot": (32, 38),
    "warm": (25, 30),
    "cool": (18, 22),
}

moisture_to_humidity_range = {
    "dry": (25, 35),
    "normal": (55, 65),
    "wet": (75, 85),
}

ph_range = {
    "acidic": (5.0, 6.0),
    "neutral": (6.5, 7.5),
    "alkaline": (8.0, 9.0),
}
rainfall_range = {
    "low": (0, 50),
    "medium": (51, 150),
    "high": (151, 300)
}

# -------------- Helper functions -------------- #
def pick_from_range(r):
    return round(random.uniform(r[0], r[1]), 2)

def map_soil(soil):
    return [pick_from_range(r) for r in soil_to_npk_range[soil]]

def map_weather(weather):
    return pick_from_range(weather_to_temp_range[weather])

def map_moisture(moisture):
    return pick_from_range(moisture_to_humidity_range[moisture])

def map_ph(acidity):
    return pick_from_range(ph_range[acidity])

def map_rainfall(category):
    return round(random.uniform(*rainfall_range[category]), 2)


# ---------------- Routes ---------------- #
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        soil = request.form["soil"]
        weather = request.form["weather"]
        moisture = request.form["moisture"]
        acidity = request.form["acidity"]
        rainfall = request.form["rainfall"]

        # Map friendly inputs to numeric values
        N, P, K = map_soil(soil)
        temperature = map_weather(weather)
        humidity = map_moisture(moisture)
        ph = map_ph(acidity)
        rainfall=map_rainfall(rainfall)


        # Prepare input for model
        columns = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        input_df=pd.DataFrame( [[N, P, K, temperature, humidity, ph,rainfall]],columns=columns)

        # Predict crop
        prediction = model.predict(input_df)[0]

        return render_template("index.html", prediction=prediction)

    return render_template("index.html", prediction=None)

if __name__ == "__main__":
    app.run(debug=True)


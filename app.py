from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load saved model
model = pickle.load(open("model.pkl", "rb"))

def get_vehicle_type_numeric(vehicle_type):
    return {"Premium": 1, "Economy": 0}.get(vehicle_type)

@app.route("/", methods=["GET", "POST"])
def index():
    predicted_price = None

    if request.method == "POST":
        riders = int(request.form["riders"])
        drivers = int(request.form["drivers"])
        vehicle_type = request.form["vehicle_type"]
        duration = int(request.form["duration"])

        vt = get_vehicle_type_numeric(vehicle_type)

        input_data = np.array([[riders, drivers, vt, duration]])
        predicted_price = model.predict(input_data)[0]

    return render_template("index.html", predicted_price=predicted_price)

if __name__ == "__main__":
    app.run(debug=True)

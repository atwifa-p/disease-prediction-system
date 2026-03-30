from flask import Flask, render_template, request
import pickle
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/model.pkl", "rb"))

# Load scaler (only if you used StandardScaler during training)
try:
    scaler = pickle.load(open("model/scaler.pkl", "rb"))
except:
    scaler = None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get input values from form
    features = [float(x) for x in request.form.values()]

    # Convert to numpy array
    final_features = np.array([features])

    # Apply scaling if scaler exists
    if scaler:
        final_features = scaler.transform(final_features)

    # Make prediction
    prediction = model.predict(final_features)

    # Result
    if prediction[0] == 1:
        result = "Diabetes Detected"
    else:
        result = "No Diabetes"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)
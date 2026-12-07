
from pathlib import Path
import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained model and scaler
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_knn.pkl"

with open(MODEL_PATH, "rb") as file:
    model_data = pickle.load(file)

knn = model_data["model"]
scaler = model_data["scaler"]

# Input fields in the exact training order
fields = [
    {"name": "Age", "label": "Age"},
    {"name": "Gender", "label": "Gender",
     "options": [("0", "Female"), ("1", "Male")]},
    {"name": "Blood Pressure", "label": "Blood Pressure"},
    {"name": "Cholesterol Level", "label": "Cholesterol Level"},
    {"name": "Exercise Habits", "label": "Exercise Habits",
     "options": [("0", "Low"), ("2", "Medium"), ("1", "High")]},
    {"name": "Smoking", "label": "Smoking",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "Family Heart Disease", "label": "Family Heart Disease",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "Diabetes", "label": "Diabetes",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "BMI", "label": "BMI"},
    {"name": "High Blood Pressure", "label": "High Blood Pressure",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "Low HDL Cholesterol", "label": "Low HDL Cholesterol",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "High LDL Cholesterol", "label": "High LDL Cholesterol",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "Alcohol Consumption", "label": "Alcohol Consumption",
     "options": [("0", "Low"), ("2", "Medium"), ("1", "High")]},
    {"name": "Stress Level", "label": "Stress Level",
     "options": [("0", "Low"), ("2", "Medium"), ("1", "High")]},
    {"name": "Sleep Hours", "label": "Sleep Hours"},
    {"name": "Sugar Consumption", "label": "Sugar Consumption",
     "options": [("0", "Low"), ("2", "Medium"), ("1", "High")]},
    {"name": "Triglyceride Level", "label": "Triglyceride Level"},
    {"name": "Fasting Blood Sugar", "label": "Fasting Blood Sugar"},
    {"name": "CRP Level", "label": "CRP Level"},
    {"name": "Homocysteine Level", "label": "Homocysteine Level"}
]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None

    if request.method == "POST":
        try:
            values = [
                float(request.form[field["name"]])
                for field in fields
            ]

            new_data = np.array(values).reshape(1, 20)

            # Apply the same scaler used during training
            scaled_data = scaler.transform(new_data)

            prediction = knn.predict(scaled_data)

            if prediction[0] == 1:
                result = "Heart Disease: Yes"
            else:
                result = "Heart Disease: No"

        except Exception as e:
            print("ERROR:", e)
            print("FORM DATA:", request.form)
            error = "Something went wrong. Check the PyCharm terminal."


    return render_template(
        "index.html",
        fields=fields,
        result=result,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)

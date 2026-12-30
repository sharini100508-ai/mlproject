import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, render_template_string


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "artifacts" / "proprocessor.pkl"

app = Flask(__name__)


def load_artifacts():
    with PREPROCESSOR_PATH.open("rb") as file:
        preprocessor = pickle.load(file)
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    return preprocessor, model


preprocessor, model = load_artifacts()


FORM_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Student Exam Performance Predictor</title>
  </head>
  <body>
    <main>
      <h1>Student Exam Performance Predictor</h1>
      <form action="{{ url_for('predict_data') }}" method="post">
        <label for="gender">Gender</label>
        <select id="gender" name="gender" required>
          <option value="female">female</option>
          <option value="male">male</option>
        </select>

        <label for="race_ethnicity">Race or ethnicity</label>
        <select id="race_ethnicity" name="race_ethnicity" required>
          {% for value in ['group A', 'group B', 'group C', 'group D', 'group E'] %}
            <option value="{{ value }}">{{ value }}</option>
          {% endfor %}
        </select>

        <label for="parental_level_of_education">Parental level of education</label>
        <select id="parental_level_of_education" name="parental_level_of_education" required>
          {% for value in [
            "associate's degree",
            "bachelor's degree",
            "high school",
            "master's degree",
            "some college",
            "some high school"
          ] %}
            <option value="{{ value }}">{{ value }}</option>
          {% endfor %}
        </select>

        <label for="lunch">Lunch</label>
        <select id="lunch" name="lunch" required>
          <option value="standard">standard</option>
          <option value="free/reduced">free/reduced</option>
        </select>

        <label for="test_preparation_course">Test preparation course</label>
        <select id="test_preparation_course" name="test_preparation_course" required>
          <option value="none">none</option>
          <option value="completed">completed</option>
        </select>

        <label for="reading_score">Reading score</label>
        <input id="reading_score" name="reading_score" type="number" min="0" max="100" required>

        <label for="writing_score">Writing score</label>
        <input id="writing_score" name="writing_score" type="number" min="0" max="100" required>

        <button type="submit">Predict math score</button>
      </form>
      {% if prediction is not none %}
        <h2>Predicted math score: {{ prediction }}</h2>
      {% endif %}
      {% if error %}
        <p role="alert">{{ error }}</p>
      {% endif %}
    </main>
  </body>
</html>
"""


def get_input_data():
    payload = request.get_json(silent=True) if request.is_json else request.form
    if payload is None:
        raise ValueError("No input data was provided.")

    required_fields = [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "reading_score",
        "writing_score",
    ]
    missing = [field for field in required_fields if not payload.get(field)]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))

    try:
        reading_score = float(payload["reading_score"])
        writing_score = float(payload["writing_score"])
    except (TypeError, ValueError):
        raise ValueError("Reading and writing scores must be numbers.")

    if not (0 <= reading_score <= 100 and 0 <= writing_score <= 100):
        raise ValueError("Reading and writing scores must be between 0 and 100.")

    return pd.DataFrame(
        [
            {
                "gender": payload["gender"],
                "race_ethnicity": payload["race_ethnicity"],
                "parental_level_of_education": payload["parental_level_of_education"],
                "lunch": payload["lunch"],
                "test_preparation_course": payload["test_preparation_course"],
                "reading_score": reading_score,
                "writing_score": writing_score,
            }
        ]
    )


def predict(input_data):
    transformed_data = preprocessor.transform(input_data)
    prediction = model.predict(transformed_data)
    return round(float(prediction[0]), 2)


@app.route("/", methods=["GET"])
def index():
    return render_template_string(FORM_TEMPLATE, prediction=None, error=None)


@app.route("/predictdata", methods=["GET", "POST"])
@app.route("/predict", methods=["POST"])
def predict_data():
    if request.method == "GET":
        return render_template_string(FORM_TEMPLATE, prediction=None, error=None)

    try:
        input_data = get_input_data()
        prediction = predict(input_data)
    except (ValueError, KeyError) as error:
        message = str(error)
        if request.is_json:
            return jsonify({"error": message}), 400
        return render_template_string(FORM_TEMPLATE, prediction=None, error=message), 400

    if request.is_json:
        return jsonify({"math_score": prediction})
    return render_template_string(FORM_TEMPLATE, prediction=prediction, error=None)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

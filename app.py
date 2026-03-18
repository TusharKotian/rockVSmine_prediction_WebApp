from flask import Flask, render_template, request, redirect, url_for, session, flash
import pickle
import pandas as pd

app = Flask(__name__)
app.secret_key = "dev-secret-key-please-change"

# In-memory users store (for demo/prototype only)
users = {}

# Notebook artifacts: StandardScaler + SVC model
with open("scaler.pkl", "rb") as scaler_file:
    scaler = pickle.load(scaler_file)

with open("SVC.pkl", "rb") as model_file:
    model = pickle.load(model_file)

EXPECTED_FEATURES = 60


def _prepare_features(uploaded_file):
    """Convert uploaded sonar CSV to numeric feature matrix expected by scaler/model."""
    df = pd.read_csv(uploaded_file)

    # Support files with or without headers.
    if df.shape[1] == 1:
        # Retry as headerless in case first row was parsed as header.
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, header=None)

    # Remove known non-feature columns if present.
    if "target" in df.columns:
        df = df.drop(columns=["target"])
    if "sample_id" in df.columns:
        df = df.drop(columns=["sample_id"])

    # Convert values to numeric and discard fully non-numeric columns.
    # This allows uploads that contain label/id columns alongside features.
    numeric_df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")

    # Handle a common case: one sample uploaded as a single column of 60 rows.
    if numeric_df.shape == (EXPECTED_FEATURES, 1):
        numeric_df = numeric_df.T

    # Drop rows with missing feature values.
    numeric_df = numeric_df.dropna(axis=0, how="any")

    if numeric_df.empty:
        raise ValueError("No valid numeric rows found in CSV.")

    if numeric_df.shape[1] > EXPECTED_FEATURES:
        numeric_df = numeric_df.iloc[:, :EXPECTED_FEATURES]

    if numeric_df.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} feature columns, found {numeric_df.shape[1]}."
        )

    return numeric_df


@app.route("/")
def home():
    return render_template("index.html", username=session.get("username"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not username or not password:
            flash("Username and password are required.", "error")
            return render_template("register.html")

        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("register.html")

        if username in users:
            flash("Username already registered. Please log in.", "error")
            return render_template("register.html")

        users[username] = password
        flash("Registration successful. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if username in users and users[username] == password:
            session["username"] = username
            flash(f"Welcome, {username}!", "success")
            return redirect(url_for("home"))

        flash("Invalid username or password.", "error")
        return render_template("login.html")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("username", None)
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "username" not in session:
        flash("Please login to access prediction.", "error")
        return redirect(url_for("login"))

    if request.method == "GET":
        return render_template("predict.html", username=session.get("username"))

    uploaded_file = request.files.get("input_file")
    if not uploaded_file or uploaded_file.filename == "":
        return render_template(
            "predict.html",
            username=session.get("username"),
            error_message="Please upload a CSV file.",
        )

    try:
        features = _prepare_features(uploaded_file)
        scaled_features = scaler.transform(features)
        raw_predictions = model.predict(scaled_features)

        # Friendly labels for UI.
        predictions = ["Mine" if pred == "M" else "Rock" for pred in raw_predictions]

        return render_template(
            "predict.html",
            username=session.get("username"),
            predictions=predictions,
            rows_processed=len(predictions),
        )
    except Exception as exc:
        return render_template(
            "predict.html",
            username=session.get("username"),
            error_message=str(exc),
        )


if __name__ == "__main__":
    app.run(debug=True)

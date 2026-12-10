
import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, session
import tensorflow as tf
import plotly.graph_objs as go
import plotly
import json
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = "your_secret_key_123"

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# ---------------- USER DATABASE ----------------
user_db = os.path.join(BASE_DIR, "users.csv")

if not os.path.exists(user_db):
    pd.DataFrame(columns=["username", "password"]).to_csv(
        user_db, index=False
    )

# ---------------- DATASET ----------------
dataset_path = os.path.join(BASE_DIR, "crop_yield.csv")
df = pd.read_csv(dataset_path)

df["Production"] = pd.to_numeric(
    df["Production"], errors="coerce"
).fillna(0)

df["Yield"] = pd.to_numeric(
    df["Yield"], errors="coerce"
).fillna(0)

unique_crops = sorted(df["Crop"].dropna().unique())
unique_states = sorted(df["State"].dropna().unique())
unique_seasons = sorted(df["Season"].dropna().unique())

# ---------------- MODEL ----------------
# Recreate original architecture because the saved H5
# configuration uses newer Keras serialization settings.

model_path = os.path.join(
    BASE_DIR, "downloads", "crop_rnn_model (3).h5"
)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1, 97)),
    tf.keras.layers.SimpleRNN(128, return_sequences=True),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.SimpleRNN(64, return_sequences=False),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="linear")
])

model.build(input_shape=(None, 1, 97))

model.load_weights(
    model_path,
    by_name=True,
    skip_mismatch=False
)

print("Crop yield model loaded successfully!")

# ---------------- AUTH FUNCTIONS ----------------
def register_user(username, password):
    users = pd.read_csv(user_db)

    if username in users["username"].values:
        return False

    password_hash = generate_password_hash(password)

    users.loc[len(users)] = [username, password_hash]
    users.to_csv(user_db, index=False)

    return True


def validate_user(username, password):
    users = pd.read_csv(user_db)

    if username not in users["username"].values:
        return False

    saved_hash = users[
        users["username"] == username
    ]["password"].values[0]

    return check_password_hash(saved_hash, password)


# ---------------- RECOMMENDATIONS ----------------
def generate_recommendations(input_data, predicted_yield, crop_name):

    recommendations = []

    area = input_data[0][0][4]

    thresholds = {
        "rice": 6.0,
        "wheat": 4.5,
        "maize": 5.0,
        "cotton": 2.0
    }

    optimal_yield = thresholds.get(
        crop_name.lower(), 5.0
    )

    if predicted_yield < 0.5 * optimal_yield:

        recommendations.append(
            f"Yield is very low for {crop_name}. "
            "Consider high-yield seeds and improve soil quality."
        )

    elif predicted_yield < optimal_yield:

        recommendations.append(
            f"Yield below optimal for {crop_name}. "
            "Improve irrigation, fertilization, and pest management."
        )

    else:

        recommendations.append(
            f"Yield is good for {crop_name}. "
            "Maintain current farming practices."
        )

    if area > 10:
        recommendations.append(
            "Large farm detected. Consider mechanization and labor optimization."
        )

    return recommendations


# ---------------- GRAPH ----------------
def generate_graphs(crop, state):

    crop_data = df[df["Crop"] == crop]

    years = sorted(
        crop_data["Crop_Year"].unique()
    )[-10:]

    avg_yields = [
        crop_data[
            crop_data["Crop_Year"] == year
        ]["Yield"].mean()
        for year in years
    ]

    trend_fig = go.Figure()

    trend_fig.add_trace(
        go.Scatter(
            x=years,
            y=avg_yields,
            mode="lines+markers",
            name="Avg Yield"
        )
    )

    trend_fig.update_layout(
        title=f"Last 10 Years Yield Trends for {crop}",
        xaxis_title="Year",
        yaxis_title="Yield"
    )

    state_avg = [
        df[
            (df["Crop_Year"] == year) &
            (df["State"] == state)
        ]["Yield"].mean()
        for year in years
    ]

    comp_fig = go.Figure()

    comp_fig.add_trace(
        go.Scatter(
            x=years,
            y=avg_yields,
            mode="lines+markers",
            name=f"{crop} Avg"
        )
    )

    comp_fig.add_trace(
        go.Scatter(
            x=years,
            y=state_avg,
            mode="lines+markers",
            name=f"{state} Avg"
        )
    )

    comp_fig.update_layout(
        title=f"{crop} vs {state} Average Yield",
        xaxis_title="Year",
        yaxis_title="Yield"
    )

    state_prod = (
        crop_data.groupby("State")["Production"]
        .sum()
        .reset_index()
    )

    top_states = ", ".join(
        state_prod.sort_values(
            by="Production",
            ascending=False
        ).head(3)["State"].tolist()
    )

    return (
        json.dumps(trend_fig, cls=plotly.utils.PlotlyJSONEncoder),
        json.dumps(comp_fig, cls=plotly.utils.PlotlyJSONEncoder),
        top_states
    )


# ---------------- ROUTES ----------------
@app.route("/")
def home():

    if "user" not in session:
        return redirect("/login")

    return render_template(
        "index.html",
        crops=unique_crops,
        states=unique_states,
        seasons=unique_seasons
    )


@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if validate_user(username, password):

            session["user"] = username

            return redirect("/")

        return render_template(
            "login.html",
            error="Invalid username or password"
        )

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if register_user(username, password):
            return redirect("/login")

        return render_template(
            "register.html",
            error="User already exists!"
        )

    return render_template("register.html")


@app.route("/logout")
def logout():

    session.pop("user", None)

    return redirect("/login")


@app.route("/predict", methods=["POST"])
def predict():

    if "user" not in session:
        return redirect("/login")

    try:

        crop = request.form["Crop"]
        crop_year = int(request.form["Crop_Year"])
        season = request.form["Season"]
        state = request.form["State"]
        area = float(request.form["Area"])

        crop_id = unique_crops.index(crop)
        season_id = unique_seasons.index(season)
        state_id = unique_states.index(state)

        features = np.zeros(97, dtype=np.float32)

        features[0] = crop_id
        features[1] = crop_year
        features[2] = season_id
        features[3] = state_id
        features[4] = area

        input_data = features.reshape(1, 1, 97)

        prediction = model.predict(
            input_data,
            verbose=0
        )

        yield_pred = float(prediction[0][0])

        recommendations = generate_recommendations(
            input_data,
            yield_pred,
            crop
        )

        trend_graph, comp_graph, top_states = generate_graphs(
            crop,
            state
        )

        return render_template(
            "index.html",
            crops=unique_crops,
            states=unique_states,
            seasons=unique_seasons,
            prediction_text=f"Predicted Yield: {yield_pred:.2f} tons/ha",
            recommendations=recommendations,
            trend_graph=trend_graph,
            comp_graph=comp_graph,
            top_states=top_states,
            crop=crop
        )

    except Exception as e:

        return render_template(
            "index.html",
            crops=unique_crops,
            states=unique_states,
            seasons=unique_seasons,
            prediction_text=f"Error: {str(e)}"
        )


# ---------------- RUN APPLICATION ----------------
if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )

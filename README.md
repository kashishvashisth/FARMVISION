<div align="center">

# 🌾 FARMVISION — Crop Yield Predictor

**A web application that predicts crop yield using a Recurrent Neural Network (SimpleRNN) trained on Indian agricultural data — with user authentication, interactive Plotly visualizations, and smart farming recommendations.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Plotly](https://img.shields.io/badge/Plotly-5.x-3F4F75)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📸 Screenshots

| Login | Register |
| :---: | :---: |
| ![Login](screenshots/login.png) | ![Register](screenshots/register.png) |

| Prediction Dashboard | Prediction Result with Charts |
| :---: | :---: |
| ![Dashboard](screenshots/dashboard.png) | ![Prediction](screenshots/prediction.png) |

---

## ✨ Features

- 🔐 **User authentication** — register, login, logout with securely hashed passwords (Werkzeug)
- 🤖 **Deep learning prediction** — a trained **SimpleRNN** model (TensorFlow/Keras) predicts crop yield in tons/hectare
- 📊 **Interactive visualizations** — Plotly charts showing 10-year yield trends and crop-vs-state comparisons
- 💡 **Smart recommendations** — rule-based farming advice based on the predicted yield and farm size
- 🏆 **Top producing states** — automatically identifies the top 3 states for the selected crop
- 🗄️ **Rich dataset** — 19,689 records covering **55 crops**, **30 states**, and **6 seasons** (1997–2020)

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Python, Flask |
| Machine Learning | TensorFlow / Keras (SimpleRNN) |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Authentication | Werkzeug (password hashing) |
| Database | CSV file (`users.csv`) |
| Frontend | HTML, CSS, Jinja2 templates |

---

## 📁 Project Structure

```
crop-yield-prediction/
├── app.py                  # Main Flask application (routes, auth, prediction)
├── test_model.py           # Script to verify the trained model loads & predicts
├── reset_user.py           # Utility to create/reset a user account password
├── crop_yield.csv          # Dataset: 19,689 rows of Indian crop data
├── users.csv               # User database (auto-created, starts empty)
├── requirements.txt        # Python dependencies
├── run.bat                 # One-click Windows launcher
├── templates/
│   ├── index.html          # Prediction dashboard
│   ├── login.html          # Login page
│   └── register.html       # Registration page
├── downloads/
│   └── crop_rnn_model (3).h5   # Trained RNN model weights (add yours here)
└── screenshots/            # Images used in this README
```

---

## 🚀 Getting Started

### Option 1 — One-click (Windows)

1. Clone or download this repository.
2. Place your trained model file at `downloads/crop_rnn_model (3).h5`
   *(see [Model File](#-model-file) below)*.
3. Double-click **`run.bat`** — it will create a virtual environment, install all dependencies, check for the model file, and start the server.
4. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

### Option 2 — Manual (any OS)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your trained model file (see below)

# 4. Run the app
python app.py
```

Then visit [http://127.0.0.1:5000](http://127.0.0.1:5000) and register a new account to get started.

---

## 🤖 Model File

The app loads trained model weights from:

```
downloads/crop_rnn_model (3).h5
```

The model is a **SimpleRNN** network:

```
Input (1 × 97) → SimpleRNN(128) → Dropout(0.3) → SimpleRNN(64) → Dropout(0.2) → Dense(32, ReLU) → Dense(1)
```

> ⚠️ **Note:** The model file is not included in this repository. Place your own trained
> `crop_rnn_model (3).h5` file inside the `downloads/` folder before running the app.
> You can verify your model loads correctly with:
>
> ```bash
> python test_model.py
> ```

---

## 🗄️ Dataset

`crop_yield.csv` contains **19,689 records** of Indian crop production data:

| Column | Description |
|--------|-------------|
| `Crop` | Name of the crop (55 unique crops) |
| `Crop_Year` | Year of production (1997–2020) |
| `Season` | Growing season (Kharif, Rabi, Summer, Winter, Autumn, Whole Year) |
| `State` | Indian state (30 unique states) |
| `Area` | Area under cultivation (hectares) |
| `Production` | Total production (tons) |
| `Annual_Rainfall` | Annual rainfall (mm) |
| `Fertilizer` | Fertilizer usage |
| `Pesticide` | Pesticide usage |
| `Yield` | Yield (tons/hectare) |

---

## 🔑 Routes

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Prediction dashboard (login required) |
| `GET/POST` | `/login` | User login |
| `GET/POST` | `/register` | User registration |
| `GET` | `/logout` | Logout |
| `POST` | `/predict` | Predict yield + show charts & recommendations |

---

## 👤 Managing Users

To create or reset an account password from the terminal:

```bash
python reset_user.py
```

This prompts for an email/username and a new password, then updates `users.csv`.

---

## 🧪 Note on Form Fields

The dashboard form currently sends **Nitrogen (N), Phosphorus (P), Potassium (K), Soil pH, and Soil Moisture** in addition to Crop, Season, State, Crop Year, and Area. The backend (`app.py`) only reads **Crop, Crop_Year, Season, State, and Area** for prediction — the soil/nutrient fields are accepted but not yet used by the model. Wire them into the feature vector (or remove them from `templates/index.html`) if needed.

---

## ⚠️ Security Note

The Flask `secret_key` in `app.py` is a placeholder (`"your_secret_key_123"`).
For production use, replace it with a strong random value — ideally loaded from an
environment variable.

---

## 📄 License

This project is released under the [MIT License](LICENSE).

## 🌐 Live Demo

**Try FARMVISION here:** https://farmvision-v265.onrender.com/

Explore crop yield prediction, user registration, login and personalized agricultural recommendations.

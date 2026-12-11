from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Godavari Smart Electrical Safety Grid", page_icon="⚡", layout="wide")
st.title("Godavari Smart Electrical Safety Grid")
st.caption("Software-only prototype using simulated sensor data")

st.info(
    "This dashboard is a simulation. The supplied development CSV is synthetic. "
    "Its predictions demonstrate the software workflow only; they are not validated "
    "electrical safety decisions."
)

DATA_FILE = Path(__file__).with_name("godavari_sensor_ml_starter_dataset.csv")

@st.cache_resource
def train_model(csv_path: str, modified_time: float):
    data = pd.read_csv(csv_path)
    required = ["rain_level_pct", "humidity_pct", "leakage_current_ma", "label"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")

    data = data.dropna(subset=required)
    X = data[["rain_level_pct", "humidity_pct", "leakage_current_ma"]]
    y = data["label"].astype(str)
    if y.nunique() < 2:
        raise ValueError("The dataset must contain at least two label classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    return model, score, len(data), sorted(y.unique().tolist())

if not DATA_FILE.exists():
    st.error(
        "Dataset not found. Download 'godavari_sensor_ml_starter_dataset.csv' "
        "and put it in the same folder as this Python file."
    )
    st.stop()

try:
    model, test_score, row_count, label_names = train_model(
        str(DATA_FILE), DATA_FILE.stat().st_mtime
    )
except Exception as error:
    st.error(f"Could not train the demonstration model: {error}")
    st.stop()

st.subheader("1. Change the simulated sensor readings")
c1, c2, c3 = st.columns(3)
with c1:
    rain = st.slider(
        "Rain / wetness level (illustrative scale)", 0, 100, 50,
        help="0–100 demonstration scale, not rainfall in millimetres."
    )
with c2:
    humidity = st.slider("Humidity (%)", 0, 100, 70)
with c3:
    leakage = st.slider(
        "Residual leakage current (mA)", 0.0, 30.0, 5.0, 0.5,
        help="Illustrative input only; not a protection threshold."
    )

new_reading = pd.DataFrame([{
    "rain_level_pct": float(rain),
    "humidity_pct": float(humidity),
    "leakage_current_ma": float(leakage),
}])

prediction = model.predict(new_reading)[0]
class_probabilities = model.predict_proba(new_reading)[0]
confidence = float(class_probabilities.max()) * 100

st.subheader("2. Model result")
m1, m2, m3 = st.columns(3)
m1.metric("Rain / wetness input", f"{rain}/100")
m2.metric("Humidity input", f"{humidity}%")
m3.metric("Leakage input", f"{leakage:.1f} mA")

st.write("**Predicted Electrical Condition:**")

predicted_status = str(prediction).strip().upper()

if predicted_status == "NORMAL":
    st.success("🟢 NORMAL - Normal simulated condition")

elif predicted_status == "WARNING":
    st.warning("🟡 WARNING - Increased simulated leakage")

elif predicted_status == "ABNORMAL":
    st.error("🔴 ABNORMAL - High simulated leakage")

else:
    st.info(f"Model prediction: {prediction}")

st.caption(
    f"Highest model class probability: {confidence:.1f}%"
)


st.caption(
    f"Highest model class probability: {confidence:.1f}%. "
    "This is not a calibrated probability of electrical safety or danger."
)

with st.expander("Show model and dataset information"):
    st.write(f"Rows used: {row_count}")
    st.write(f"Labels in dataset: {', '.join(label_names)}")
    st.write(f"Hold-out test accuracy on simulated data: {test_score:.3f}")
    st.warning(
        "Accuracy on synthetic data does not establish real-world performance. "
        "Replace simulated records with synchronized, calibrated sensor data "
        "and independently verified labels before making research claims."
    )

st.subheader("3. Future hardware connection")
st.write(
    "Later, the ESP32 can send calibrated rain/wetness, humidity, and ZCT "
    "residual-current measurements to Python. This version uses sliders so you "
    "can test the ML workflow without physical sensors."
)
st.error(
    "Electrical safety: never use this ML prediction to control a breaker or "
    "decide whether a circuit is safe. Actual leakage protection and isolation "
    "must be provided by properly rated, independently operating protection "
    "equipment designed by a qualified professional."
)

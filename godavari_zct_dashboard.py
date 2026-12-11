

import streamlit as st
if "history" not in st.session_state:
    st.session_state.history = []
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Godavari Electrical Safety Grid",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Godavari Electrical Safety Grid")
st.subheader("ZCT-Based Electrical Leakage Monitoring")

st.info(
    "Software simulation: readings are manually entered, "
    "and the training dataset contains synthetic data."
)

# LOAD DATASET
DATA_FILE = Path(__file__).with_name(
    "godavari_sensor_ml_starter_dataset.csv"
)

if not DATA_FILE.exists():
    st.error("Dataset file not found in the project folder.")
    st.stop()

data = pd.read_csv(DATA_FILE)

# USE ONLY LEAKAGE CURRENT
X = data[["leakage_current_ma"]]

y = (
    data["label"] == "simulated_leakage_anomaly"
).astype(int)

# TRAIN ML MODEL
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# STORE READING HISTORY

# PERMANENT READING HISTORY

from pathlib import Path

HISTORY_FILE = Path(__file__).with_name(
    "godavari_reading_history.csv"
)

COLUMNS = [
    "Time",
    "Ghat ID",
    "Group Number",
    "Leakage Current (mA)",
    "ML Prediction"
]

def load_history():
    if HISTORY_FILE.exists():
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=COLUMNS)


# Load previous readings
history_df = load_history()


# MODEL PERFORMANCE
st.header("1. ML Model Performance")

st.metric(
    "Synthetic test accuracy",
    f"{accuracy * 100:.2f}%"
)
def save_reading(ghat, group, current, prediction):

    new_record = pd.DataFrame([{
        "Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Ghat ID": ghat,
        "Group Number": group,
        "Leakage Current (mA)": current,
        "ML Prediction": prediction
    }])

    old_records = load_history()

    updated_records = pd.concat(
        [old_records, new_record],
        ignore_index=True
    )

    updated_records.to_csv(
        HISTORY_FILE,
        index=False
    )
st.caption(
    "Accuracy is measured on the held-out synthetic dataset, "
    "not on real electrical installations."
)

# LEAKAGE INPUT
# GHAT AND GROUP SELECTION

st.header("2. Ghat and Group Monitoring")

col1, col2 = st.columns(2)

with col1:
    ghat_id = st.selectbox(
        "Select Ghat ID",
        ["GH01", "GH02", "GH03", "GH04"]
    )

with col2:
    group_id = st.selectbox(
        "Select Group Number",
        ["G01", "G02", "G03", "G04", "G05"]
    )

leakage = st.slider(
    "Simulated ZCT Leakage Current (mA)",
    min_value=0.0,
    max_value=30.0,
    value=1.0,
    step=0.5
)

# RUN ML PREDICTION

if st.button("Run ML Prediction"):

    new_data = pd.DataFrame({
        "leakage_current_ma": [leakage]
    })

    result = int(model.predict(new_data)[0])

    if result == 1:
        status = "Simulated leakage anomaly"
    else:
        status = "No simulated leakage"

    save_reading(
        ghat_id,
        group_id,
        leakage,
        status
    )

    st.success("Reading saved permanently!")

    st.rerun()

# DISPLAY LATEST PREDICTION
if st.session_state.history:

    latest = st.session_state.history[-1]

    st.subheader("Latest ML Prediction")

    st.metric(
        "Leakage Current",
        f"{latest['Leakage Current (mA)']:.2f} mA"
    )

    if latest["ML Prediction"] == "Simulated leakage anomaly":
        st.warning(latest["ML Prediction"])
    else:
        st.success(latest["ML Prediction"])


# LEAKAGE TREND GRAPH

st.header("3. Leakage Current Trend")

# Always load the latest permanent CSV data
history_df = load_history()

if not history_df.empty:

    # Convert readings into numeric values
    history_df["Leakage Current (mA)"] = pd.to_numeric(
        history_df["Leakage Current (mA)"],
        errors="coerce"
    )

    # Remove invalid readings
    history_df = history_df.dropna(
        subset=["Leakage Current (mA)"]
    )

    # Display updated graph
    st.line_chart(
        history_df["Leakage Current (mA)"].reset_index(drop=True)
    )

    st.caption(
        "Each point represents a permanently saved leakage reading."
    )

else:
    st.info("No readings available. Run an ML prediction first.")

# HISTORY TABLE

# READING HISTORY

st.header("4. Leakage Reading History")

history_df = load_history()

if not history_df.empty:

    st.dataframe(
        history_df,
        use_container_width=True
    )

    st.line_chart(
        history_df["Leakage Current (mA)"]
    )

    st.download_button(
        "Download Reading History",
        history_df.to_csv(index=False),
        file_name="godavari_reading_history.csv",
        mime="text/csv"
    )

else:
    st.info("No readings recorded yet.")


# GROUP-WISE LEAKAGE COMPARISON

st.header("5. Group-wise Leakage Comparison")

group_data = load_history()

if not group_data.empty:

    group_data["Leakage Current (mA)"] = pd.to_numeric(
        group_data["Leakage Current (mA)"],
        errors="coerce"
    )

    latest_groups = (
        group_data
        .dropna(subset=["Leakage Current (mA)"])
        .groupby(
            ["Ghat ID", "Group Number"],
            as_index=False
        )
        .tail(1)
    )

    st.dataframe(
        latest_groups[
            [
                "Ghat ID",
                "Group Number",
                "Leakage Current (mA)",
                "ML Prediction"
            ]
        ],
        use_container_width=True
    )

    st.subheader("Latest Leakage Comparison")

    latest_groups["Group Label"] = (
        latest_groups["Ghat ID"] + " - " +
        latest_groups["Group Number"]
    )

    chart_data = latest_groups.set_index(
        "Group Label"
    )[["Leakage Current (mA)"]]

    st.bar_chart(chart_data)

else:
    st.info("No group readings available yet.")


# SAFETY NOTE
st.divider()

st.warning(
    "This is a simulated ML demonstration, not a certified "
    "electrical protection system. Do not use ML predictions "
    "to determine whether an electrical circuit is safe or to "
    "operate a breaker. Independent, properly rated electrical "
    "protection must handle fault isolation."
)

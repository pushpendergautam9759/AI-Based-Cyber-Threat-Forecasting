import matplotlib.pyplot as plt
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "cyber_threat_lstm.keras"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "feature_scaler.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR, "model_dataset.csv"
)

LOOKBACK = 10

FEATURES = [
    "Total_Flows",
    "Benign_Flows",
    "Malicious_Flows"
]

# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Cyber Threat Forecasting",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI-Based Cyber Threat Forecasting")
st.caption(
    "LSTM + Attention Mechanism | NIELIT AIDA Project"
)

st.divider()

# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_trained_model():

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    scaler = joblib.load(
        SCALER_PATH
    )

    return model, scaler


@st.cache_data
def load_dataset():

    data = pd.read_csv(DATA_PATH)

    data["Time"] = pd.to_datetime(
        data["Time"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["Time"]
    )

    data = data.sort_values(
        ["Session_ID", "Time"]
    ).reset_index(drop=True)

    return data


# ==========================================
# 4. CHECK FILES
# ==========================================

required_files = [
    MODEL_PATH,
    SCALER_PATH,
    DATA_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:

    st.error(
        "Required project files are missing."
    )

    for path in missing_files:
        st.write(path)

    st.stop()


# ==========================================
# 5. LOAD RESOURCES
# ==========================================

try:

    with st.spinner("Loading trained AI model..."):

        model, scaler = load_trained_model()

        df = load_dataset()

except Exception as error:

    st.error(f"Unable to load project files: {error}")
    st.stop()


# ==========================================
# 6. DATASET OVERVIEW
# ==========================================

st.header("📊 Dataset Overview")

total_flows = int(df["Total_Flows"].sum())

benign_flows = int(df["Benign_Flows"].sum())

malicious_flows = int(df["Malicious_Flows"].sum())

total_minutes = len(df)

total_sessions = df["Session_ID"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Flows",
    f"{total_flows:,}"
)

col2.metric(
    "Benign Flows",
    f"{benign_flows:,}"
)

col3.metric(
    "Malicious Flows",
    f"{malicious_flows:,}"
)

col4.metric(
    "Capture Sessions",
    total_sessions
)

st.write(
    f"**Total Records:** {total_minutes:,} minutes"
)

st.divider()


# ==========================================
# TRAFFIC DISTRIBUTION
# ==========================================

st.subheader("📊 Traffic Distribution")

# Calculate actual flow totals from dataset
benign_total = int(df["Benign_Flows"].sum())
malicious_total = int(df["Malicious_Flows"].sum())

# Prepare chart data
traffic_labels = ["Benign", "Malicious"]
traffic_values = [benign_total, malicious_total]

# Create chart
fig, ax = plt.subplots(figsize=(9, 4))

bars = ax.bar(
    traffic_labels,
    traffic_values
)

# Start Y-axis from zero
ax.set_ylim(0, max(traffic_values) * 1.20)

ax.set_ylabel("Number of Flows")
ax.set_title("Benign vs Malicious Traffic")

# Display actual values above bars
for bar, value in zip(bars, traffic_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom",
        fontsize=10
    )

ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

st.pyplot(fig)
plt.close(fig)

# Display totals below chart
col1, col2 = st.columns(2)

with col1:
    st.metric("Benign Flows", f"{benign_total:,}")

with col2:
    st.metric("Malicious Flows", f"{malicious_total:,}")

# ==========================================
# 8. LATEST PREDICTION
# ==========================================

st.divider()

st.header("🔮 Next Minute Cyber Threat Forecast")

latest_session_id = int(
    df["Session_ID"].max()
)

latest_session = df[
    df["Session_ID"] == latest_session_id
].copy()

latest_session = latest_session.sort_values(
    "Time"
)

last_10_minutes = latest_session.tail(
    LOOKBACK
)

if len(last_10_minutes) < LOOKBACK:

    st.error("Not enough data for prediction.")
    st.stop()


input_data = last_10_minutes[
    FEATURES
].values.astype(np.float32)

scaled_data = scaler.transform(
    input_data
)

X_input = scaled_data.reshape(
    1,
    LOOKBACK,
    len(FEATURES)
)

prediction_log = model.predict(
    X_input,
    verbose=0
)

predicted_flows = float(
    np.maximum(
        0,
        np.expm1(prediction_log[0][0])
    )
)

last_time = last_10_minutes["Time"].iloc[-1]

forecast_time = (
    last_time + pd.Timedelta(minutes=1)
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Latest Observed Time",
    last_time.strftime("%d-%m-%Y %H:%M")
)

col2.metric(
    "Forecast Time",
    forecast_time.strftime("%d-%m-%Y %H:%M")
)

col3.metric(
    "Predicted Malicious Flows",
    f"{predicted_flows:.2f}"
)

# ==========================================
# 9. DEMONSTRATION THREAT INDICATOR
# ==========================================

st.subheader("Threat Indicator")

st.caption(
    "Illustrative demo thresholds only. "
    "These are not validated cybersecurity severity levels."
)

if predicted_flows < 1:

    st.success(
        "LOW — Model predicts fewer than 1 malicious flow."
    )

elif predicted_flows < 10:

    st.warning(
        "MEDIUM — Model predicts between 1 and 9.99 malicious flows."
    )

else:

    st.error(
        "HIGH — Model predicts 10 or more malicious flows."
    )

st.info(
    "This is a historical dataset demonstration, "
    "not a live network security alert."
)

# ==========================================
# 10. SHOW LAST 10 MINUTES INPUT
# ==========================================

with st.expander("View Previous 10 Minutes Input Data"):

    st.dataframe(
        last_10_minutes[
            ["Time"] + FEATURES
        ],
        use_container_width=True
    )

# ==========================================
# 11. GENERATE HISTORICAL PREDICTIONS
# ==========================================

@st.cache_data
def create_historical_predictions(
    data,
    model,
    _scaler
):
    all_X = []
    actual_values = []
    baseline_values = []
    timestamps = []
    session_ids = []

    for sid in sorted(data["Session_ID"].unique()):

        session = data[
            data["Session_ID"] == sid
        ].sort_values("Time").reset_index(drop=True)

        values = session[
            FEATURES
        ].values.astype(np.float32)

        for i in range(LOOKBACK, len(session)):

            all_X.append(
                values[i - LOOKBACK:i]
            )

            actual_values.append(
                values[i, 2]
            )

            baseline_values.append(
                values[i - 1, 2]
            )

            timestamps.append(
                session["Time"].iloc[i]
            )

            session_ids.append(sid)

    X = np.array(
        all_X,
        dtype=np.float32
    )

    original_shape = X.shape

    X_scaled = _scaler.transform(
        X.reshape(-1, len(FEATURES))
    ).reshape(original_shape)

    predictions_log = model.predict(
        X_scaled,
        verbose=0,
        batch_size=128
    ).flatten()

    predictions = np.maximum(
        0,
        np.expm1(predictions_log)
    )

    result = pd.DataFrame({
        "Time": timestamps,
        "Session_ID": session_ids,
        "Actual": actual_values,
        "LSTM Prediction": predictions,
        "Baseline": baseline_values
    })

    return result


# ==========================================
# 12. ACTUAL VS PREDICTED GRAPH
# ==========================================

st.divider()

st.header("📈 Actual vs Predicted Analysis")

try:

    with st.spinner("Preparing historical predictions..."):

       prediction_df = create_historical_predictions(
    df,
    model,
    scaler
)

except Exception as error:

    st.error(
        f"Could not generate historical graph: {error}"
    )

    st.stop()


available_sessions = sorted(
    prediction_df["Session_ID"].unique()
)

selected_session = st.selectbox(
    "Select Capture Session",
    available_sessions,
    index=(
        available_sessions.index(latest_session_id)
        if latest_session_id in available_sessions
        else len(available_sessions) - 1
    )
)

selected_data = prediction_df[
    prediction_df["Session_ID"] == selected_session
].copy()

chart_data = selected_data.set_index("Time")[
    ["Actual", "LSTM Prediction", "Baseline"]
]

st.line_chart(
    chart_data,
    height=400
)

# ==========================================
# 13. MODEL PERFORMANCE
# ==========================================

st.divider()

st.header("📋 Model Performance Evaluation")

test_data = prediction_df[
    prediction_df["Session_ID"].isin([9, 10])
]

if not test_data.empty:

    lstm_mae = np.mean(
        np.abs(
            test_data["Actual"] -
            test_data["LSTM Prediction"]
        )
    )

    baseline_mae = np.mean(
        np.abs(
            test_data["Actual"] -
            test_data["Baseline"]
        )
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "LSTM MAE",
        f"{lstm_mae:.2f}"
    )

    col2.metric(
        "Baseline MAE",
        f"{baseline_mae:.2f}"
    )

    if lstm_mae < baseline_mae:

        st.success(
            "LSTM has lower MAE than the Baseline."
        )

    else:

        st.warning(
            "Baseline currently performs better than LSTM."
        )

else:

    st.warning(
        "Test session predictions are unavailable."
    )

# ==========================================
# 14. MODEL INFORMATION
# ==========================================

st.divider()

st.header("🧠 AI Model Information")

col1, col2 = st.columns(2)

with col1:

    st.write("**Model Architecture**")

    st.write("""
    - Input Layer
    - LSTM Layer (64 units)
    - Attention Mechanism
    - Global Average Pooling
    - Dropout (0.2)
    - Dense Layer
    - Output Layer
    """)

with col2:

    st.write("**Forecasting Configuration**")

    st.write("""
    - Dataset: CIC-IDS-2017
    - Input Window: Previous 10 Minutes
    - Forecast Horizon: Next 1 Minute
    - Target: Malicious Network Flows
    - Loss: Huber
    - Optimizer: Adam
    """)

# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Based Cyber Threat Forecasting Using "
    "LSTM and Attention Mechanism | NIELIT AIDA"
)

st.caption(
    "Educational project using historical CIC-IDS-2017 data. "
    "Predictions are experimental and not intended for "
    "production security decisions."
)

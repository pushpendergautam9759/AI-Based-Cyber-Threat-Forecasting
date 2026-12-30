
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "cyber_threat_lstm.keras"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "feature_scaler.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "model_dataset.csv"
)

LOOKBACK = 10

FEATURES = [
    "Total_Flows",
    "Benign_Flows",
    "Malicious_Flows"
]

# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

for path in [MODEL_PATH, SCALER_PATH, DATA_PATH]:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

# ==========================================
# 3. LOAD SAVED MODEL AND SCALER
# ==========================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

scaler = joblib.load(
    SCALER_PATH
)

print("Model loaded successfully.")

# ==========================================
# 4. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

df["Time"] = pd.to_datetime(
    df["Time"],
    errors="coerce"
)

df = df.dropna(
    subset=["Time"]
)

df = df.sort_values(
    ["Session_ID", "Time"]
)

# ==========================================
# 5. SELECT LAST 10 MINUTES
# ==========================================

latest_session_id = df["Session_ID"].max()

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
    raise ValueError(
        "Not enough records for prediction."
    )

input_data = last_10_minutes[
    FEATURES
].values.astype(np.float32)

print("\nINPUT DATA")
print("=" * 45)

print(
    last_10_minutes[
        ["Time"] + FEATURES
    ].to_string(index=False)
)

# ==========================================
# 6. SCALE INPUT DATA
# ==========================================

scaled_data = scaler.transform(
    input_data
)

X_input = scaled_data.reshape(
    1,
    LOOKBACK,
    len(FEATURES)
)

# ==========================================
# 7. PREDICT NEXT MINUTE
# ==========================================

prediction_log = model.predict(
    X_input,
    verbose=0
)

predicted_flows = np.expm1(
    prediction_log[0][0]
)

predicted_flows = max(
    0,
    float(predicted_flows)
)

# ==========================================
# 8. DISPLAY RESULT
# ==========================================

last_time = last_10_minutes["Time"].iloc[-1]

next_time = last_time + pd.Timedelta(minutes=1)

print("\n" + "=" * 45)
print("CYBER THREAT FORECAST")
print("=" * 45)

print("Latest Session:", latest_session_id)

print("Last Observed Time:", last_time)

print("Forecast Time:", next_time)

print(
    "Predicted Malicious Flows:",
    round(predicted_flows, 2)
)

print("=" * 45)

print("\nPrediction completed successfully.")

import joblib
import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Attention,
    GlobalAveragePooling1D,
    Dropout,
    Dense
)
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TIME_SERIES_FILE = os.path.join(BASE_DIR, "time_series_dataset.csv")
MODEL_DATA_FILE = os.path.join(BASE_DIR, "model_dataset.csv")

LOOKBACK = 10
EPOCHS = 50
BATCH_SIZE = 32

TRAIN_SESSIONS = [1, 2, 3, 4, 5, 6, 7]
VALIDATION_SESSIONS = [8]
TEST_SESSIONS = [9, 10]

FEATURES = [
    "Total_Flows",
    "Benign_Flows",
    "Malicious_Flows"
]

TARGET = "Malicious_Flows"

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ==========================================
# 2. LOAD TIME SERIES DATA
# ==========================================

print("\n" + "=" * 55)
print("CYBER THREAT FORECASTING PROJECT")
print("=" * 55)

if not os.path.exists(TIME_SERIES_FILE):
    raise FileNotFoundError(
        "time_series_dataset.csv not found!"
    )

df = pd.read_csv(TIME_SERIES_FILE)

df.columns = df.columns.str.strip()

df["Time"] = pd.to_datetime(
    df["Time"],
    errors="coerce"
)

df = df.dropna(subset=["Time"])

required_columns = [
    "Time",
    "Total_Flows",
    "Benign_Flows",
    "Malicious_Flows"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

df = df[required_columns].copy()

df = df.sort_values("Time").reset_index(drop=True)

for col in FEATURES:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    ).fillna(0)

print("\nTime Series Loaded Successfully")

print("Total Rows:", len(df))


# ==========================================
# 3. REBUILD CAPTURE SESSIONS
# ==========================================

session_ranges = [
    ("2017-07-03 01:00", "2017-07-03 05:01"),
    ("2017-07-03 08:55", "2017-07-03 12:59"),

    ("2017-07-04 01:00", "2017-07-04 05:00"),
    ("2017-07-04 08:53", "2017-07-04 12:59"),

    ("2017-07-05 01:00", "2017-07-05 05:10"),
    ("2017-07-05 08:42", "2017-07-05 12:59"),

    ("2017-07-06 01:00", "2017-07-06 05:04"),
    ("2017-07-06 08:59", "2017-07-06 12:59"),

    ("2017-07-07 01:00", "2017-07-07 05:02"),
    ("2017-07-07 08:59", "2017-07-07 12:59")
]

session_frames = []

for session_id, (start, end) in enumerate(
    session_ranges, start=1
):

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    session = df[
        (df["Time"] >= start) &
        (df["Time"] <= end)
    ].copy()

    if session.empty:
        print(f"Warning: Session {session_id} is empty")
        continue

    session = session.set_index("Time")

    minute_index = pd.date_range(
        start=start,
        end=end,
        freq="min"
    )

    session = session[FEATURES].resample("min").sum()

    session = session.reindex(
        minute_index,
        fill_value=0
    )

    session.index.name = "Time"

    session = session.reset_index()

    session["Session_ID"] = session_id

    session_frames.append(session)


if not session_frames:
    raise ValueError("No valid capture sessions found.")

model_df = pd.concat(
    session_frames,
    ignore_index=True
)

model_df.to_csv(
    MODEL_DATA_FILE,
    index=False
)

print("\nMODEL DATASET REBUILT")
print("=" * 55)

print("Total Minutes:", len(model_df))

print("\nSession Records:")

print(
    model_df.groupby("Session_ID").size()
)

print("\nTotal Flows:", int(model_df["Total_Flows"].sum()))

print("Benign Flows:", int(model_df["Benign_Flows"].sum()))

print("Malicious Flows:", int(model_df["Malicious_Flows"].sum()))

print(
    "Zero Flow Minutes:",
    int((model_df["Total_Flows"] == 0).sum())
)


# ==========================================
# 4. CREATE TIME SERIES SEQUENCES
# ==========================================

X_train_list = []
y_train_list = []

X_val_list = []
y_val_list = []

X_test_list = []
y_test_list = []

test_session_ids = []
test_times = []

for session_id in sorted(
    model_df["Session_ID"].unique()
):

    session_data = model_df[
        model_df["Session_ID"] == session_id
    ].copy()

    session_data = session_data.sort_values(
        "Time"
    ).reset_index(drop=True)

    feature_values = session_data[FEATURES].values

    target_values = session_data[TARGET].values

    X_session = []
    y_session = []

    for i in range(
        LOOKBACK,
        len(session_data)
    ):

        X_session.append(
            feature_values[i - LOOKBACK:i]
        )

        y_session.append(
            target_values[i]
        )

    if len(X_session) == 0:
        continue

    X_session = np.array(
        X_session,
        dtype=np.float32
    )

    y_session = np.array(
        y_session,
        dtype=np.float32
    )

    session_times = session_data[
        "Time"
    ].iloc[LOOKBACK:].tolist()

    if session_id in TRAIN_SESSIONS:

        X_train_list.append(X_session)
        y_train_list.append(y_session)

    elif session_id in VALIDATION_SESSIONS:

        X_val_list.append(X_session)
        y_val_list.append(y_session)

    elif session_id in TEST_SESSIONS:

        X_test_list.append(X_session)
        y_test_list.append(y_session)

        test_session_ids.extend(
            [session_id] * len(y_session)
        )

        test_times.extend(session_times)


X_train = np.concatenate(X_train_list)
y_train = np.concatenate(y_train_list)

X_val = np.concatenate(X_val_list)
y_val = np.concatenate(y_val_list)

X_test = np.concatenate(X_test_list)
y_test = np.concatenate(y_test_list)

test_session_ids = np.array(
    test_session_ids
)

test_times = np.array(
    test_times,
    dtype="datetime64[ns]"
)

print("\nSEQUENCE SHAPES")
print("=" * 55)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ==========================================
# 5. TARGET DISTRIBUTION
# ==========================================

def show_target_stats(name, values):

    print(f"\n{name}")

    print("Samples:", len(values))
    print("Total:", int(values.sum()))
    print("Mean:", round(float(values.mean()), 2))
    print("Median:", float(np.median(values)))
    print("Minimum:", float(values.min()))
    print("Maximum:", float(values.max()))
    print("Zero Targets:", int((values == 0).sum()))
    print("Non-Zero Targets:", int((values > 0).sum()))


print("\nTARGET DISTRIBUTION")
print("=" * 55)

show_target_stats("TRAINING", y_train)
show_target_stats("VALIDATION", y_val)
show_target_stats("TEST", y_test)


# ==========================================
# 6. FEATURE SCALING
# ==========================================

scaler = MinMaxScaler()

X_train_2d = X_train.reshape(
    -1,
    len(FEATURES)
)

scaler.fit(X_train_2d)


def scale_data(data):

    original_shape = data.shape

    data_2d = data.reshape(
        -1,
        len(FEATURES)
    )

    scaled = scaler.transform(data_2d)

    return scaled.reshape(original_shape)


X_train = scale_data(X_train)
X_val = scale_data(X_val)
X_test = scale_data(X_test)


# Log transformation of target

y_train_log = np.log1p(y_train)
y_val_log = np.log1p(y_val)


# ==========================================
# 7. BUILD LSTM + ATTENTION MODEL
# ==========================================

inputs = Input(
    shape=(LOOKBACK, len(FEATURES))
)

lstm_output = LSTM(
    64,
    return_sequences=True
)(inputs)

attention_output = Attention()(
    [lstm_output, lstm_output]
)

pool_output = GlobalAveragePooling1D()(
    attention_output
)

dropout_output = Dropout(0.2)(
    pool_output
)

dense_output = Dense(32, activation="relu")(
    dropout_output
)

outputs = Dense(1)(
    dense_output
)

model = Model(
    inputs=inputs,
    outputs=outputs
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss=Huber(),
    metrics=["mae"]
)

print("\nMODEL SUMMARY")
model.summary()


# ==========================================
# 8. MODEL TRAINING
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=0.00001
)

print("\nMODEL TRAINING STARTED")

history = model.fit(
    X_train,
    y_train_log,
    validation_data=(X_val, y_val_log),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[
        early_stopping,
        reduce_lr
    ],
    shuffle=False,
    verbose=1
)


# ==========================================
# 9. TEST PREDICTIONS
# ==========================================

test_loss, test_mae_log = model.evaluate(
    X_test,
    np.log1p(y_test),
    verbose=0
)

print("\nMODEL TEST RESULTS")
print("=" * 55)

print("Test Loss:", round(float(test_loss), 4))

print(
    "Test MAE (Log Scale):",
    round(float(test_mae_log), 4)
)

predictions_log = model.predict(
    X_test,
    verbose=0
)

predicted_flows = np.expm1(
    predictions_log.flatten()
)

predicted_flows = np.maximum(
    0,
    predicted_flows
)

actual_flows = y_test.copy()


# ==========================================
# 10. BASELINE COMPARISON
# ==========================================

baseline_predictions = X_test[:, -1, 2].copy()

# Convert scaled last-minute malicious flows
# back to their original values

baseline_predictions = (
    baseline_predictions *
    scaler.data_range_[2]
    + scaler.data_min_[2]
)

baseline_predictions = np.maximum(
    0,
    baseline_predictions
)

lstm_mae = mean_absolute_error(
    actual_flows,
    predicted_flows
)

baseline_mae = mean_absolute_error(
    actual_flows,
    baseline_predictions
)

print("\nPERFORMANCE COMPARISON")
print("=" * 55)

print(
    "Actual Average:",
    round(float(actual_flows.mean()), 2)
)

print(
    "LSTM Predicted Average:",
    round(float(predicted_flows.mean()), 2)
)

print(
    "LSTM MAE:",
    round(float(lstm_mae), 2)
)

print(
    "Baseline MAE:",
    round(float(baseline_mae), 2)
)

if lstm_mae < baseline_mae:

    print("\nLSTM performed better than Baseline.")

else:

    print("\nBaseline performed better than LSTM.")


# ==========================================
# 11. SESSION-WISE PERFORMANCE
# ==========================================

print("\nSESSION-WISE PERFORMANCE")
print("=" * 55)

for sid in TEST_SESSIONS:

    mask = test_session_ids == sid

    session_actual = actual_flows[mask]
    session_lstm = predicted_flows[mask]
    session_baseline = baseline_predictions[mask]

    if len(session_actual) == 0:
        continue

    print(f"\nSESSION {sid}")

    print(
        "Actual Total:",
        round(float(session_actual.sum()), 2)
    )

    print(
        "Predicted Total:",
        round(float(session_lstm.sum()), 2)
    )

    print(
        "Actual Maximum:",
        round(float(session_actual.max()), 2)
    )

    print(
        "Predicted Maximum:",
        round(float(session_lstm.max()), 2)
    )

    print(
        "LSTM MAE:",
        round(
            float(
                mean_absolute_error(
                    session_actual,
                    session_lstm
                )
            ),
            2
        )
    )

    print(
        "Baseline MAE:",
        round(
            float(
                mean_absolute_error(
                    session_actual,
                    session_baseline
                )
            ),
            2
        )
    )


# ==========================================
# 12. ACTUAL VS PREDICTED GRAPHS
# ==========================================

print("\nGENERATING ACTUAL VS PREDICTED GRAPHS")

for sid in TEST_SESSIONS:

    mask = test_session_ids == sid

    session_times = test_times[mask]

    session_actual = actual_flows[mask]

    session_lstm = predicted_flows[mask]

    session_baseline = baseline_predictions[mask]

    plt.figure(figsize=(14, 5))

    plt.plot(
        session_times,
        session_actual,
        label="Actual Malicious Flows",
        linewidth=1.5
    )

    plt.plot(
        session_times,
        session_lstm,
        label="LSTM Prediction",
        linewidth=1.2
    )

    plt.plot(
        session_times,
        session_baseline,
        label="Baseline Prediction",
        linewidth=1.2
    )

    plt.title(
        f"Session {sid}: Actual vs Predicted Malicious Flows"
    )

    plt.xlabel("Time")

    plt.ylabel("Malicious Flows")

    plt.xticks(rotation=45)

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.show()


# ==========================================
# 13. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("LSTM Model Training and Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Huber Loss")

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.show()


# ==========================================
# 14. SAMPLE PREDICTIONS
# ==========================================

print("\nSAMPLE PREDICTIONS")
print("=" * 55)

print(
    f"{'Actual':>12} {'LSTM':>12} {'Baseline':>12}"
)

for i in range(min(20, len(actual_flows))):

    print(
        f"{actual_flows[i]:12.2f} "
        f"{predicted_flows[i]:12.2f} "
        f"{baseline_predictions[i]:12.2f}"
    )


print("\nPROJECT EXECUTION COMPLETED")
print("=" * 55)
# ==========================================
# 15. SAVE TRAINED MODEL
# ==========================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "cyber_threat_lstm.keras"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "feature_scaler.pkl"
)

# Save trained model
model.save(MODEL_PATH)

# Save feature scaler
joblib.dump(scaler, SCALER_PATH)

print("\nMODEL SAVED SUCCESSFULLY")
print("Model:", MODEL_PATH)
print("Scaler:", SCALER_PATH)
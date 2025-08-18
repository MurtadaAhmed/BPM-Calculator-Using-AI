import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.optimizers import Adam

DATASET_PATH = "generated_dataset/merged_dataset_light.csv"
MODEL_PATH = "bpm_model.keras"
SCALER_PATH = "scaler.pkl"

dataset = pd.read_csv(DATASET_PATH)

# X = dataset.drop(columns=["file", "bpm"]).values
X = dataset.drop(columns=["file", "bpm", "tempogram_max", "autocorr_peak", "onset_std", "autocorr_std", "tempogram_mean", "autocorr_mean"]).values
y = dataset["bpm"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    # Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    Dense(64, activation="relu", input_shape=(X_train.shape[1],), kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    # Dense(64, activation="relu", input_shape=(X_train.shape[1],)),
    # Dropout(0.3),
    # Dense(64, activation="relu"),
    # Dense(32, activation="relu"),

    Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01)),

    # Dense(16, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01)),

    # Dropout(0.3),
    Dense(1, activation="linear")
])


optimizer = Adam(learning_rate=0.001)

model.compile(optimizer=optimizer, loss="mae", metrics=["mae"])

early_stop = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)

model_result = model.fit(
    X_train, y_train,
    # validation_split=0.2,
    validation_split=0.1,
    epochs=500,
    # batch_size=32,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"Test MAE: {mae:.2f} BPM")

plt.figure(figsize=(10,5))
plt.plot(model_result.history["loss"], label="Train Loss (MAE)")
plt.plot(model_result.history["val_loss"], label="Val Loss (MAE)")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Training Curves")
plt.show()

model.save(MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
print(f"Model saved to {MODEL_PATH}")
print(f"Scaler saved to {SCALER_PATH}")

preds = model.predict(X_test)
print("First 10 predictions vs actual:")
print(np.round(preds[:10].flatten()), "vs", y_test[:10])
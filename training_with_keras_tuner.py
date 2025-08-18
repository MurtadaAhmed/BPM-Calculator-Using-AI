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
import keras_tuner as kt

DATASET_PATH = "generated_dataset/merged_dataset_light.csv"
MODEL_PATH = "best_bpm_model.keras"
SCALER_PATH = "best_scaler.pkl"

dataset = pd.read_csv(DATASET_PATH)
X = dataset.drop(columns=["file", "bpm"]).values
y = dataset["bpm"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, SCALER_PATH)


def build_model(hp):
    model = Sequential()

    model.add(Dense(
        units=hp.Int("units_1", min_value=32, max_value=128, step=32),
        activation="relu",
        input_shape=(X_train.shape[1],),
        kernel_regularizer=tf.keras.regularizers.l2(0.01)
    ))

    model.add(Dropout(rate=hp.Float("dropout_1", min_value=0.0, max_value=0.5, step=0.1)))

    model.add(Dense(
        units=hp.Int("units_2", min_value=16, max_value=64, step=16),
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(0.01)
    ))

    model.add(Dropout(rate=hp.Float("dropout_2", min_value=0.0, max_value=0.5, step=0.1)))

    model.add(Dense(1, activation="linear"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=hp.Choice("learning_rate", [1e-2, 1e-3, 5e-4])
        ),
        loss="mae",
        metrics=["mae"]
    )

    return model


tuner = kt.RandomSearch(
    build_model,
    objective="val_mae",
    max_trials=30,
    executions_per_trial=1,
    directory="tuner_results",
    project_name="bpm_model"
)


early_stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)


tuner.search(
    X_train, y_train,
    validation_split=0.1,
    epochs=200,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)


best_model = tuner.get_best_models(num_models=1)[0]
best_hyperparameters = tuner.get_best_hyperparameters(num_trials=1)[0]


loss, mae = best_model.evaluate(X_test, y_test, verbose=0)
print(f"Best Test MAE: {mae:.2f} BPM")
print("Best hyperparameters:", best_hyperparameters.values)


best_model.save(MODEL_PATH)
print(f"Best model saved to {MODEL_PATH}")

history = best_model.history if hasattr(best_model, 'history') else None
if history:
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Train Loss (MAE)")
    plt.plot(history.history["val_loss"], label="Val Loss (MAE)")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training Curves for Best Model")
    plt.show()

preds = best_model.predict(X_test)
print("First 10 predictions vs actual:")
print(np.round(preds[:10].flatten()), "vs", y_test[:10])

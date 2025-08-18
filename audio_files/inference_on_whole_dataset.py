import pandas as pd
import librosa
import tensorflow as tf
import joblib
import numpy as np

MODEL_PATH = "../bpm_model.keras"
SCALER_PATH = "../scaler.pkl"
DATASET_PATH = "../generated_dataset/merged_dataset_light.csv"

# Load model and scaler
model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Load dataset
dataset = pd.read_csv(DATASET_PATH)

def extract_bpm_features(file_path):
    y, sr = librosa.load(file_path)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_mean = float(onset_env.mean())
    onset_max = float(onset_env.max())
    librosa_tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # Only using the features your model was trained on
    return [onset_mean,onset_max, float(librosa_tempo)]

def predict_bpm(features):
    X_scaled = scaler.transform([features])
    bpm_pred = model.predict(X_scaled, verbose=0)
    return bpm_pred[0][0]

# Run inference on all files
predictions = []
for idx, row in dataset.iterrows():
    file_path = row["file"]
    try:
        features = extract_bpm_features(file_path)
        bpm_pred = predict_bpm(features)
        predictions.append(bpm_pred)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        predictions.append(np.nan)

# Add predictions to the dataset and save
dataset["predicted_bpm"] = predictions
dataset.to_csv("generated_dataset/predicted_bpm.csv", index=False)
print("Predictions saved to generated_dataset/predicted_bpm.csv")

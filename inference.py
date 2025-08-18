import librosa
import os
import numpy as np
import tensorflow as tf
import joblib

MODEL_PATH = "bpm_model.keras"
SCALER_PATH = "scaler.pkl"

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

def extract_bpm_features(file_path):
    y, sr = librosa.load(file_path)

    # onset_env = librosa.onset.onset_strength(y=y, sr=sr) <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_mean = float(onset_env.mean())
    onset_std = float(onset_env.std())
    onset_max = float(onset_env.max())

    autocorr = librosa.autocorrelate(onset_env)
    autocorr_peak = float(autocorr.max())
    autocorr_mean = float(autocorr.mean())
    autocorr_std = float(autocorr.std())

    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr)
    tempogram_mean = float(tempogram.mean())
    tempogram_max = float(tempogram.max())

    librosa_tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # return [
    #     onset_mean, onset_std, onset_max,
    #     autocorr_peak, autocorr_mean, autocorr_std,
    #     tempogram_mean, tempogram_max,
    #     float(librosa_tempo)
    # ]
    return [
        onset_mean, onset_max,  float(librosa_tempo)
    ]

def predict_bpm(file_path):
    features = extract_bpm_features(file_path)
    X_scaled = scaler.transform([features])
    bpm_pred = model.predict(X_scaled)
    return bpm_pred[0][0]

new_file = "audio_files/10. Fly Away (Butterfly Reprise) - Mariah Carey.flac"
predicted_bpm = predict_bpm(new_file)
print(f"Predicted BPM: {predicted_bpm:.2f}")
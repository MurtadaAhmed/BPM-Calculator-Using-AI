import librosa
import numpy as np
import tensorflow as tf
import joblib

MODEL_PATH = "../bpm_model.keras"
SCALER_PATH = "../scaler.pkl"

# Load model and scaler
model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Buffer for incremental fine-tuning
correction_buffer = []
batch_size = 1  # fine-tune after this many corrections


def extract_bpm_features(file_path):
    y, sr = librosa.load(file_path)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_mean = float(onset_env.mean())
    onset_max = float(onset_env.max())

    librosa_tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    return [onset_mean, onset_max, float(librosa_tempo)]


def predict_bpm(file_path):
    features = extract_bpm_features(file_path)
    X_scaled = scaler.transform([features])
    bpm_pred = model.predict(X_scaled, verbose=0)
    return bpm_pred[0][0]


def add_correction(file_path, correct_bpm):
    """Add user-corrected BPM to buffer and fine-tune if buffer full."""
    features = extract_bpm_features(file_path)
    X_scaled = scaler.transform([features])

    correction_buffer.append((X_scaled, np.array([correct_bpm])))

    if len(correction_buffer) >= batch_size:
        # Prepare batch
        X_batch = np.vstack([x for x, y in correction_buffer])
        y_batch = np.hstack([y for x, y in correction_buffer])

        # Fine-tune model on this batch
        model.fit(
            X_batch, y_batch,
            epochs=5,  # small number of epochs to adjust gently
            batch_size=batch_size,
            verbose=1
        )

        # Clear buffer after fine-tuning
        correction_buffer.clear()
        # Optionally, save model after batch update
        model.save(MODEL_PATH)
        print("Model fine-tuned and saved after batch correction.")


# Example usage:
new_file = "11. The Beautiful Ones - Mariah Carey.flac"
predicted_bpm = predict_bpm(new_file)
print(f"Predicted BPM: {predicted_bpm:.2f}")

# User provides corrected BPM
user_corrected_bpm = input("Do you want to correct it? (Y/N)")
if user_corrected_bpm == "Y":
    corrected_value = int(input("Enter corrected value: "))
    add_correction(new_file, corrected_value)
else:
    input("Press any key to quit")

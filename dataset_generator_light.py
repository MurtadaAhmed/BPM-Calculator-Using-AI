import librosa
import os
import pandas as pd
import csv

INPUT_CSV = "existing_dataset.txt"
OUTPUT_CSV = "generated_dataset/merged_dataset_light.csv"
ERROR_LOG = "generated_dataset/error_log.txt"

SUPPORTED_EXTENSIONS = [".mp3", ".flac", ".m4a", ".wav", ".wma", ".ogg", ".aac"]

# Columns must match exactly the extracted features + manual BPM
COLUMNS = [
    "file",
    "onset_mean", "onset_std", "onset_max",
    "autocorr_peak", "autocorr_mean", "autocorr_std",
    "tempogram_mean", "tempogram_max",
    "librosa_tempo",
    "bpm"
]

# Function to extract aggregated features from a single file
def extract_bpm_features(file_path):
    print(f"Processing file: {file_path}")
    y, sr = librosa.load(file_path)

    # Onset envelope features
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_mean = float(onset_env.mean())
    onset_std = float(onset_env.std())
    onset_max = float(onset_env.max())

    # Autocorrelation features
    autocorr = librosa.autocorrelate(onset_env)
    autocorr_peak = float(autocorr.max())
    autocorr_mean = float(autocorr.mean())
    autocorr_std = float(autocorr.std())

    # Tempogram features
    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr)
    tempogram_mean = float(tempogram.mean())
    tempogram_max = float(tempogram.max())

    # Librosa estimated tempo
    librosa_tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    features = {
        "file": os.path.basename(file_path),
        "onset_mean": onset_mean,
        "onset_std": onset_std,
        "onset_max": onset_max,
        "autocorr_peak": autocorr_peak,
        "autocorr_mean": autocorr_mean,
        "autocorr_std": autocorr_std,
        "tempogram_mean": tempogram_mean,
        "tempogram_max": tempogram_max,
        "librosa_tempo": float(librosa_tempo)
    }

    return features

# Make sure output folder exists
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

# Write CSV header
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()

# Read the existing dataset
df_existing = pd.read_csv(INPUT_CSV)

for index, row in df_existing.iterrows():
    file_path = row['file_path']
    manual_bpm = row['bpm']

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        print(f"Unsupported file format: {file_path}")
        continue

    try:
        features = extract_bpm_features(file_path)
        features['bpm'] = manual_bpm  # Add manual BPM

        # Append the row to the CSV
        with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writerow(features)

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        # Log the error
        with open(ERROR_LOG, "a", encoding="utf-8") as log_file:
            log_file.write(f"{file_path}: {e}\n")

print(f"Dataset generation completed. Saved to {OUTPUT_CSV}")
print(f"Any errors are logged in {ERROR_LOG}")

import librosa
import os
import json
import pandas as pd
import csv

INPUT_CSV = "existing_dataset.txt"
OUTPUT_CSV = "generated_dataset/merged_dataset.csv"
ERROR_LOG = "generated_dataset/error_log.txt"

SUPPORTED_EXTENSIONS = [".mp3", ".flac", ".m4a", ".wav", ".wma", ".ogg", ".aac"]

COLUMNS = ["file", "onset_env", "autocorrelation", "tempogram", "bpm"]

# Function to extract features from a single file
def extract_bpm_features(file_path):
    print(f"Processing file: {file_path}")
    y, sr = librosa.load(file_path)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    autocorr = librosa.autocorrelate(onset_env)
    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr)

    features = {
        "file": os.path.basename(file_path),
        "onset_env": json.dumps(onset_env.tolist()),
        "autocorrelation": json.dumps(autocorr.tolist()),
        "tempogram": json.dumps(tempogram.tolist())
    }

    return features

os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()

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
        features['bpm'] = manual_bpm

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

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

DATASET_PATH = "generated_dataset/merged_dataset_light.csv"
dataset = pd.read_csv(DATASET_PATH)

X = dataset.drop(columns=["file", "bpm"])
y = dataset["bpm"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

rf = RandomForestRegressor(n_estimators=500, random_state=42)
rf.fit(X_scaled, y)

importances = rf.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print(importance_df)

import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
plt.barh(importance_df["feature"], importance_df["importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Feature Importance using Random Forest")
plt.show()

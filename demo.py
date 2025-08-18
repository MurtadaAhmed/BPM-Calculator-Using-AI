import pandas as pd

pd.set_option('display.max_rows', None)

df = pd.read_csv('audio_files/generated_dataset/predicted_bpm.csv')
last_two = df.iloc[:, -2:]
print(last_two)





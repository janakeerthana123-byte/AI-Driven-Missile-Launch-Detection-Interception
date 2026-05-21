import os
import numpy as np
import pandas as pd

dataset_path =r"C:\Users\sastra\Desktop\Missile detection"

X = []
y = []

label_map = {
    "cars": 0,
    "drones": 1,
    "people": 2
}

for label_name in ["cars", "drones", "people"]:
    folder_path = os.path.join(dataset_path, label_name)
    
    for subfolder in os.listdir(folder_path):
        sub_path = os.path.join(folder_path, subfolder)
        
        for file in os.listdir(sub_path):
            file_path = os.path.join(sub_path, file)
            
            df = pd.read_csv(file_path, header=None)
            data = df.values.flatten()
            
            X.append(data)
            y.append(label_map[label_name])

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)
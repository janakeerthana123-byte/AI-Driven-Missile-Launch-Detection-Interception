import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

# =============================
# AUTOENCODER MODEL
# =============================

class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(671, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 671),
            nn.Sigmoid()
        )

    def forward(self, x):
        latent = self.encoder(x)
        output = self.decoder(latent)
        return output


# =============================
# TRAIN AUTOENCODER
# =============================

if __name__ == "__main__":

    dataset_path = r"C:/Users/sastra/Desktop/Missile detection"

    X = []

    for label_name in ["cars", "drones", "people"]:
        folder_path = os.path.join(dataset_path, label_name)

        for subfolder in os.listdir(folder_path):
            sub_path = os.path.join(folder_path, subfolder)

            for file in os.listdir(sub_path):
                file_path = os.path.join(sub_path, file)

                df = pd.read_csv(file_path, header=None)
                data = df.values.flatten()

                X.append(data)

    X = np.array(X)

    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    X_tensor = torch.tensor(X, dtype=torch.float32)

    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = Autoencoder()

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 30

    for epoch in range(epochs):

        total_loss = 0

        for batch in loader:
            data = batch[0]

            output = model(data)

            loss = criterion(output, data)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "radar_autoencoder.pth")

    print("Autoencoder training complete.")
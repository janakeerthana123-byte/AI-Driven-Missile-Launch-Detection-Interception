"""
train.py — Professional Radar Signal Classification Pipeline
Uses 1D-CNN for time-series RF signal classification.
No pretrained models. Fully custom architecture trained on your data.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import json
import logging
from datetime import datetime

# =============================
# CONFIGURATION
# =============================

CONFIG = {
    # ⬇ Set this to your actual dataset folder path
    "dataset_path": os.environ.get("DATASET_PATH", r"C:\Users\sastra\Desktop\Missile detection"),
    "signal_length": 671,
    "num_classes": 4,
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 1e-3,
    "k_folds": 5,
    "random_seed": 42,
    "model_save_path": "./models",
    "log_path": "./logs",
}

LABEL_MAP = {
    "cars": 0,
    "drones": 1,
    "people": 2,
    "missiles": 3,
}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}

os.makedirs(CONFIG["model_save_path"], exist_ok=True)
os.makedirs(CONFIG["log_path"], exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"{CONFIG['log_path']}/train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

torch.manual_seed(CONFIG["random_seed"])
np.random.seed(CONFIG["random_seed"])


# =============================
# STEP 1: CUSTOM 1D-CNN MODEL
# Built from scratch — no pretrained weights
# =============================

class RadarCNN(nn.Module):
    """
    1D Convolutional Neural Network for radar signal classification.
    Designed specifically for time-series RF/radar signatures.
    Learns frequency patterns directly from raw signal — no manual feature extraction.
    """

    def __init__(self, signal_length: int, num_classes: int):
        super(RadarCNN, self).__init__()

        # Feature extraction layers — learn signal patterns
        self.features = nn.Sequential(

            # Block 1: detect low-level signal edges
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2),

            # Block 2: detect mid-level patterns
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2),

            # Block 3: detect high-level signatures (missile vs drone vs car)
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(output_size=16),
            nn.Dropout(0.3),
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
            # No softmax here — CrossEntropyLoss handles it
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# =============================
# STEP 2: DATASET CLASS
# =============================

class RadarDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, scaler=None, fit_scaler=False):
        if fit_scaler:
            scaler.fit(X)
        if scaler:
            X = scaler.transform(X)

        # Shape: (N, 1, signal_length) for Conv1d
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =============================
# STEP 3: LOAD DATA
# =============================

def load_data(dataset_path: str) -> tuple:
    X, y = [], []

    for label_name, label_id in LABEL_MAP.items():
        folder_path = os.path.join(dataset_path, label_name)

        if not os.path.exists(folder_path):
            log.warning(f"Folder not found: {folder_path} — skipping")
            continue

        files_loaded = 0

        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)

            try:
                # Handle both flat files and subfolders
                csv_files = []
                if os.path.isdir(item_path):
                    csv_files = [os.path.join(item_path, f) for f in os.listdir(item_path) if f.endswith(".csv")]
                elif item.endswith(".csv"):
                    csv_files = [item_path]

                for fpath in csv_files:
                    df = pd.read_csv(fpath, header=None)
                    data = df.values.flatten()

                    # Enforce consistent signal length
                    if len(data) < CONFIG["signal_length"]:
                        data = np.pad(data, (0, CONFIG["signal_length"] - len(data)))
                    else:
                        data = data[:CONFIG["signal_length"]]

                    X.append(data)
                    y.append(label_id)
                    files_loaded += 1

            except Exception as e:
                log.warning(f"Skipping {item_path}: {e}")

        log.info(f"Loaded {files_loaded} samples for class '{label_name}'")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    present_classes = sorted(set(y.tolist()))
    log.info(f"Total dataset shape: {X.shape}")
    log.info(f"Class distribution: { {LABEL_NAMES[i]: int(np.sum(y==i)) for i in present_classes} }")

    if len(present_classes) < CONFIG["num_classes"]:
        missing = [LABEL_NAMES[i] for i in range(CONFIG["num_classes"]) if i not in present_classes]
        log.warning(f"Missing classes (no data found): {missing}")
        log.warning("Model will still train on available classes but missile detection requires missile data!")

    return X, y, present_classes


# =============================
# STEP 4: HANDLE CLASS IMBALANCE
# Uses weighted sampling so missiles (rare) get equal training attention
# =============================

def get_weighted_sampler(y: np.ndarray) -> WeightedRandomSampler:
    # Remap labels to contiguous range for bincount
    unique_classes = sorted(set(y.tolist()))
    class_counts = np.array([np.sum(y == c) for c in unique_classes], dtype=np.float32)
    class_weights_map = {c: 1.0 / (count + 1e-6) for c, count in zip(unique_classes, class_counts)}
    sample_weights = np.array([class_weights_map[label] for label in y], dtype=np.float32)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float32),
        num_samples=len(sample_weights),
        replacement=True
    )


# =============================
# STEP 5: TRAIN ONE EPOCH
# =============================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds = outputs.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total


# =============================
# STEP 6: EVALUATE
# =============================

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            total_loss += loss.item() * len(y_batch)
            preds = outputs.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


# =============================
# STEP 7: K-FOLD CROSS VALIDATION
# More reliable than single train/test split
# =============================

def train_with_kfold(X: np.ndarray, y: np.ndarray, present_classes: list, device: torch.device):
    kf = StratifiedKFold(n_splits=CONFIG["k_folds"], shuffle=True, random_state=CONFIG["random_seed"])
    fold_results = []

    # Build class weights only for classes that exist
    # Missile (class 3) gets 3x weight if present, else ignored
    weight_map = {0: 1.0, 1: 1.0, 2: 1.0, 3: 3.0}
    class_weights_list = [weight_map.get(c, 1.0) for c in range(CONFIG["num_classes"])]
    class_weights_tensor = torch.tensor(class_weights_list, dtype=torch.float32).to(device)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        log.info(f"\n{'='*40}")
        log.info(f"FOLD {fold + 1}/{CONFIG['k_folds']}")
        log.info(f"{'='*40}")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Fit scaler on training fold only — no data leakage
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        train_dataset = RadarDataset(X_train_scaled, y_train)
        val_dataset = RadarDataset(X_val_scaled, y_val)

        sampler = get_weighted_sampler(y_train)
        train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], sampler=sampler)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"])

        model = RadarCNN(CONFIG["signal_length"], CONFIG["num_classes"]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

        best_val_acc = 0
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step(val_loss)

            if epoch % 10 == 0 or epoch == CONFIG["epochs"] - 1:
                log.info(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(model.state_dict(), f"{CONFIG['model_save_path']}/best_fold{fold}.pth")
            else:
                patience_counter += 1
                if patience_counter >= 10:
                    log.info(f"Early stopping at epoch {epoch+1}")
                    break

        # Final evaluation on this fold
        model.load_state_dict(torch.load(f"{CONFIG['model_save_path']}/best_fold{fold}.pth"))
        _, val_acc, preds, labels = evaluate(model, val_loader, criterion, device)

        log.info(f"\nFold {fold+1} Best Val Accuracy: {val_acc:.4f}")

        # ✅ FIX: only report on classes actually present in this fold's val set
        fold_present = sorted(set(labels.tolist()))
        fold_names = [LABEL_NAMES[i] for i in fold_present]
        log.info(f"\n{classification_report(labels, preds, labels=fold_present, target_names=fold_names)}")

        fold_results.append({
            "fold": fold,
            "val_accuracy": val_acc,
            "scaler": scaler
        })

    avg_acc = np.mean([r["val_accuracy"] for r in fold_results])
    log.info(f"\nMEAN CROSS-VAL ACCURACY: {avg_acc:.4f}")

    return fold_results


# =============================
# STEP 8: TRAIN FINAL MODEL ON ALL DATA
# =============================

def train_final_model(X: np.ndarray, y: np.ndarray, present_classes: list, device: torch.device):
    log.info("\nTraining final model on full dataset...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    dataset = RadarDataset(X_scaled, y)
    sampler = get_weighted_sampler(y)
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], sampler=sampler)

    model = RadarCNN(CONFIG["signal_length"], CONFIG["num_classes"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

    weight_map = {0: 1.0, 1: 1.0, 2: 1.0, 3: 3.0}
    class_weights_list = [weight_map.get(c, 1.0) for c in range(CONFIG["num_classes"])]
    class_weights_tensor = torch.tensor(class_weights_list, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    for epoch in range(CONFIG["epochs"]):
        loss, acc = train_epoch(model, loader, optimizer, criterion, device)
        if epoch % 10 == 0 or epoch == CONFIG["epochs"] - 1:
            log.info(f"Epoch {epoch+1:3d} | Loss: {loss:.4f} | Acc: {acc:.4f}")

    # Save final model and scaler
    torch.save(model.state_dict(), f"{CONFIG['model_save_path']}/radar_classifier_final.pth")
    joblib.dump(scaler, f"{CONFIG['model_save_path']}/scaler.pkl")

    # Save config for reproducibility
    with open(f"{CONFIG['model_save_path']}/config.json", "w") as f:
        json.dump({k: v for k, v in CONFIG.items() if isinstance(v, (str, int, float))}, f, indent=2)

    log.info("Final model, scaler, and config saved.")
    return model, scaler


# =============================
# MAIN
# =============================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # Load data
    X, y, present_classes = load_data(CONFIG["dataset_path"])

    if len(X) == 0:
        log.error("No data loaded. Check your dataset_path in CONFIG.")
        exit(1)

    # Cross-validation to validate model reliability
    fold_results = train_with_kfold(X, y, present_classes, device)

    # Train final model on all data for deployment
    final_model, final_scaler = train_final_model(X, y, present_classes, device)

    log.info("\nTraining complete. Model ready for deployment.")
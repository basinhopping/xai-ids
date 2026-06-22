# CNN-BiLSTM model for flow-level intrusion detection.
# NetFlow records are tabular, and the leakage-prevention column drops remove
# the host, port, and timestamp fields that would be needed to build temporal
# sequences across flows. So each flow's feature vector is treated as a 1D
# signal of length n_features: the 1D-CNN learns local interactions between
# nearby features and the BiLSTM captures longer-range dependencies along the
# feature axis. Each flow is classified independently, keeping the task
# identical to the tree baselines for a fair XAI comparison.

import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CNNBiLSTM(nn.Module):
    def __init__(self, n_features, n_classes, conv_channels=64, lstm_hidden=64, dropout=0.3):
        super().__init__()
        # Conv over the feature axis. Input is reshaped to one channel of
        # length n_features; padding keeps the length unchanged.
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # BiLSTM treats each feature position as a step in the sequence.
        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)            # (batch, 1, n_features)
        x = self.conv(x)             # (batch, conv_channels, n_features)
        x = x.permute(0, 2, 1)       # (batch, n_features, conv_channels)
        out, _ = self.lstm(x)        # (batch, n_features, 2 * lstm_hidden)
        out = out.mean(dim=1)        # mean-pool across feature steps
        out = self.dropout(out)
        return self.fc(out)          # (batch, n_classes)


def _make_loader(X, y, batch_size, shuffle):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)


# Train the model with class-weighted cross-entropy, mirroring the balanced
# weighting used for the tree baselines. Returns (model, train_time_seconds).
# Outputs n_classes logits for both tasks (2 for binary, 7 for multi-class) so
# predict() returns probabilities in the same shape the metrics code expects.
#
# The optional arguments carry the calibrated multi-class configuration without
# changing the default behavior used for the binary task. max_weight caps the
# balanced class weights so the rarest classes do not flood the majority class.
# lr_schedule halves the learning rate when the validation macro F1 stalls,
# grad_clip bounds the gradient norm, and select_best keeps the epoch with the
# best validation macro F1 rather than the last. The validation macro F1 the
# schedule and the selection need is computed only when those options are on.
def train_cnn_bilstm(X_train, y_train, X_val=None, y_val=None, n_classes=None,
                     epochs=15, batch_size=1024, lr=1e-3, seed=42, device=None,
                     max_weight=None, lr_schedule=False, grad_clip=None,
                     select_best=False):
    import copy
    from sklearn.metrics import f1_score
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or get_device()
    n_features = X_train.shape[1]
    if n_classes is None:
        n_classes = int(y_train.max()) + 1

    model = CNNBiLSTM(n_features, n_classes).to(device)

    # Balanced class weights over the classes present in y_train, optionally
    # capped at max_weight. A class absent from this split keeps weight 1.0; since
    # it never appears as a target its value is never used.
    weight_vec = np.ones(n_classes, dtype=np.float32)
    present = np.unique(y_train)
    weight_vec[present] = compute_class_weight("balanced", classes=present, y=y_train)
    if max_weight is not None:
        weight_vec = np.minimum(weight_vec, max_weight)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weight_vec, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = None
    if lr_schedule:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    train_loader = _make_loader(X_train, y_train, batch_size, shuffle=True)
    val_loader = _make_loader(X_val, y_val, batch_size, shuffle=False) if X_val is not None else None

    print(f"Training CNN-BiLSTM on {device} ({n_classes} classes)")
    print(f"  Data: {X_train.shape[0]:,} samples x {n_features} features")
    start = time.time()
    best_f1, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running += loss.item() * xb.size(0)
        train_loss = running / len(train_loader.dataset)

        msg = f"  epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f}"
        if val_loader is not None:
            model.eval()
            preds, trues, correct, total = [], [], 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    out = model(xb).argmax(dim=1)
                    correct += (out == yb).sum().item()
                    total += yb.size(0)
                    if lr_schedule or select_best:
                        preds.append(out.cpu().numpy())
                        trues.append(yb.cpu().numpy())
            msg += f", val_acc={correct / total:.4f}"
            if lr_schedule or select_best:
                vf1 = f1_score(np.concatenate(trues), np.concatenate(preds),
                               average="macro", zero_division=0)
                msg += f", val_macroF1={vf1:.4f}"
                if scheduler is not None:
                    scheduler.step(vf1)
                if select_best and vf1 > best_f1:
                    best_f1, best_state = vf1, copy.deepcopy(model.state_dict())
        print(msg)

    if select_best and best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Loaded best epoch (val macro F1 {best_f1:.4f})")

    elapsed = time.time() - start
    print(f"  Training time: {elapsed:.1f}s")
    return model, elapsed


# Predict labels and probabilities on X. Returns (y_pred, y_proba, seconds).
def predict(model, X, batch_size=2048, device=None):
    device = device or get_device()
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=batch_size, shuffle=False,
    )
    probs = []
    start = time.time()
    with torch.no_grad():
        for (xb,) in loader:
            probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu().numpy())
    y_proba = np.concatenate(probs)
    y_pred = y_proba.argmax(axis=1)
    elapsed = time.time() - start
    print(f"  Prediction time: {elapsed:.1f}s")
    return y_pred, y_proba, elapsed


# Predict on X and save labels and probabilities, mirroring the tree-phase
# predict_and_save so the results notebook loads predictions the same way.
def predict_and_save(model, X, filepath, batch_size=2048, device=None):
    y_pred, y_proba, elapsed = predict(model, X, batch_size=batch_size, device=device)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, y_pred=y_pred, y_proba=y_proba)
    print(f"  Saved predictions to {path}")
    return y_pred, y_proba, elapsed


def save_model(model, filepath):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"  Saved model to {path} ({path.stat().st_size / 1e6:.1f} MB)")


def load_model(filepath, n_features, n_classes, device=None):
    device = device or get_device()
    model = CNNBiLSTM(n_features, n_classes).to(device)
    model.load_state_dict(torch.load(filepath, map_location=device))
    model.eval()
    return model


# Thin sklearn-style wrapper (numpy in, numpy out) so the existing LIME helper,
# which expects .predict_proba and .predict, works unchanged on the torch model.
class SklearnLikeModel:
    def __init__(self, model, device=None):
        self.model = model
        self.device = device or get_device()

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            xb = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device)
            return torch.softmax(self.model(xb), dim=1).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

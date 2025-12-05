import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------


def enrich_with_time_features(df: pd.DataFrame, date_col: str = "Date_time") -> pd.DataFrame:
    """Add cyclical time features (hour/day/month) to dataframe."""
    if date_col not in df.columns:
        raise ValueError(f"{date_col} not in dataframe.")
    enriched = df.copy()
    dt = pd.to_datetime(enriched[date_col])

    def _encode(values: pd.Series, period: int, prefix: str):
        enriched[f"{prefix}_sin"] = np.sin(2 * math.pi * values / period)
        enriched[f"{prefix}_cos"] = np.cos(2 * math.pi * values / period)

    _encode(dt.dt.hour, 24, "hour")
    _encode(dt.dt.dayofweek, 7, "dow")
    _encode(dt.dt.month, 12, "month")
    return enriched


def build_sliding_windows(
    features: np.ndarray,
    target: np.ndarray,
    look_back: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding windows from feature/target arrays."""
    xs, ys = [], []
    for idx in range(len(target) - look_back):
        xs.append(features[idx : idx + look_back])
        ys.append(target[idx + look_back])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


def train_val_loaders(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    look_back: int,
    split_ratio: float,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, StandardScaler, StandardScaler]:
    """Create PyTorch dataloaders plus fitted scalers."""
    features = df[feature_cols].values.astype(np.float32)
    target = df[target_col].values.astype(np.float32)

    split_idx = int(len(df) * split_ratio)
    feature_scaler = StandardScaler().fit(features[:split_idx])
    target_scaler = StandardScaler().fit(target[:split_idx].reshape(-1, 1))

    features_scaled = feature_scaler.transform(features)
    target_scaled = target_scaler.transform(target.reshape(-1, 1)).ravel()

    X_all, y_all = build_sliding_windows(features_scaled, target_scaled, look_back)
    split_windows = int(len(X_all) * split_ratio)

    X_train, y_train = X_all[:split_windows], y_all[:split_windows]
    X_val, y_val = X_all[split_windows:], y_all[split_windows:]

    train_loader = DataLoader(
        SequenceDataset(X_train, y_train), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        SequenceDataset(X_val, y_val), batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader, feature_scaler, target_scaler


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.net(x)
        if self.downsample is not None:
            x = self.downsample(x)
        out = out[:, :, -x.size(2) :]
        return out + x


class TCNForecaster(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_channels: List[int],
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers = []
        in_ch = input_size
        for idx, out_ch in enumerate(hidden_channels):
            layers.append(
                TemporalBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=2**idx,
                    dropout=dropout,
                )
            )
            in_ch = out_ch
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_channels[-1], 1)

    def forward(self, x):
        # x: [B, L, C] -> [B, C, L]
        x = x.transpose(1, 2)
        out = self.network(x)
        out = out[:, :, -1]
        return self.head(out)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, cap: float) -> Dict[str, float]:
    mape = np.mean(np.abs(y_true - y_pred) / max(cap, 1e-6)) * 100
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return {"MAPE": mape, "RMSE": rmse, "MAE": mae}


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    target_scaler: StandardScaler,
    cap: float,
    epochs: int = 50,
    lr: float = 1e-3,
    device: Optional[str] = None,
) -> Dict[str, float]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb).squeeze(-1)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

    preds, targets = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            out = model(xb).squeeze(-1).cpu().numpy()
            preds.append(out)
            targets.append(yb.numpy())

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    preds_inv = target_scaler.inverse_transform(preds.reshape(-1, 1)).ravel()
    targets_inv = target_scaler.inverse_transform(targets.reshape(-1, 1)).ravel()
    cap_value = cap if cap is not None else max(np.max(np.abs(targets_inv)), 1e-6)
    return compute_metrics(targets_inv, preds_inv, cap_value)


# ---------------------------------------------------------------------------
# Experiment helpers
# ---------------------------------------------------------------------------

@dataclass
class BaselineConfig:
    look_back: int = 6
    split_ratio: float = 0.8
    batch_size: int = 128
    epochs: int = 50
    lr: float = 3e-4
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.1


def lstm_univariate_baseline(
    df: pd.DataFrame,
    target_col: str,
    config: BaselineConfig,
) -> Dict[str, float]:
    feature_cols = [target_col]
    train_loader, val_loader, _, target_scaler = train_val_loaders(
        df, target_col, feature_cols, config.look_back, config.split_ratio, config.batch_size
    )
    model = LSTMForecaster(
        input_size=1,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    )
    cap = df[target_col].max()
    return train_model(
        model,
        train_loader,
        val_loader,
        target_scaler,
        cap,
        config.epochs,
        config.lr,
    )


def lstm_multivariate_baseline(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    config: BaselineConfig,
) -> Dict[str, float]:
    train_loader, val_loader, _, target_scaler = train_val_loaders(
        df, target_col, feature_cols, config.look_back, config.split_ratio, config.batch_size
    )
    model = LSTMForecaster(
        input_size=len(feature_cols),
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    )
    cap = df[target_col].max()
    return train_model(
        model,
        train_loader,
        val_loader,
        target_scaler,
        cap,
        config.epochs,
        config.lr,
    )


def tcn_multivariate_baseline(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    config: BaselineConfig,
) -> Dict[str, float]:
    train_loader, val_loader, _, target_scaler = train_val_loaders(
        df, target_col, feature_cols, config.look_back, config.split_ratio, config.batch_size
    )
    model = TCNForecaster(
        input_size=len(feature_cols),
        hidden_channels=[config.hidden_size, config.hidden_size],
        kernel_size=3,
        dropout=config.dropout,
    )
    cap = df[target_col].max()
    return train_model(
        model,
        train_loader,
        val_loader,
        target_scaler,
        cap,
        config.epochs,
        config.lr,
    )



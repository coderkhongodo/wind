#!/usr/bin/env python
# coding: utf-8

import os
from math import sqrt

import ewtpy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from bayes_opt import BayesianOptimization
from PyEMD import CEEMDAN, EEMD, EMD
from sklearn import metrics
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

MONTH_COL = 'Month'
VALUE_COL = 'P_avg'

# Compatibility shim for older PyEMD expecting numpy.find_common_type
if not hasattr(np, "find_common_type"):
    def _find_common_type(arr_list, scalar_types=[]):  # type: ignore[override]
        dtypes = [np.dtype(getattr(arr, "dtype", arr)) for arr in arr_list]
        scalar_dtypes = [np.dtype(st) for st in scalar_types]
        return np.result_type(*dtypes, *scalar_dtypes)

    np.find_common_type = _find_common_type  # type: ignore[attr-defined]


def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        dataX.append(dataset[i:(i + look_back), 0])
        dataY.append(dataset[i + look_back, 0])
    return np.array(dataX), np.array(dataY)


def set_seed(seed=1234):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def scale_datasets(trainX, trainY, testX, testY):
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    X_train = sc_X.fit_transform(trainX)
    X_test = sc_X.transform(testX)
    y_train = sc_y.fit_transform(np.asarray(trainY).reshape(-1, 1)).ravel()
    y_test = sc_y.transform(np.asarray(testY).reshape(-1, 1)).ravel()
    return X_train, y_train, X_test, y_test, sc_y


class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


class SimpleRNNRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        return self.fc(out)


class ANNRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_sequence_model(
    X,
    y,
    X_test,
    epochs=100,
    batch_size=64,
    lr=1e-3,
    hidden_size=128,
    num_layers=1,
    model_type="lstm",
):
    """Train an LSTM or Simple RNN on scaled sequences."""
    set_seed()
    X_t = torch.from_numpy(X).float().reshape(X.shape[0], X.shape[1], 1).to(DEVICE)
    y_t = torch.from_numpy(y).float().reshape(-1, 1).to(DEVICE)
    X_test_t = torch.from_numpy(X_test).float().reshape(X_test.shape[0], X_test.shape[1], 1).to(DEVICE)

    if model_type == "lstm":
        model = LSTMRegressor(hidden_size=hidden_size, num_layers=num_layers).to(DEVICE)
    elif model_type == "rnn":
        model = SimpleRNNRegressor(hidden_size=hidden_size, num_layers=num_layers).to(DEVICE)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred_train = model(X_t).cpu().numpy().ravel()
        y_pred_test = model(X_test_t).cpu().numpy().ravel()
    return y_pred_train, y_pred_test


def train_ann_model(X, y, X_test, epochs=100, batch_size=64, lr=1e-3, hidden_size=128):
    """Train a simple ANN baseline (fully connected)."""
    set_seed()
    X_t = torch.from_numpy(X).float().to(DEVICE)
    y_t = torch.from_numpy(y).float().reshape(-1, 1).to(DEVICE)
    X_test_t = torch.from_numpy(X_test).float().to(DEVICE)

    model = ANNRegressor(input_dim=X.shape[1], hidden_dim=hidden_size).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred_train = model(X_t).cpu().numpy().ravel()
        y_pred_test = model(X_test_t).cpu().numpy().ravel()
    return y_pred_train, y_pred_test


def evaluate_predictions(y_true, y_pred, cap):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mape = np.mean((np.abs(y_true - y_pred)) / cap) * 100
    rmse = sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print('MAPE', float(mape))
    print('RMSE', rmse)
    print('MAE', mae)


def prepare_values(new_data, months, month_col=MONTH_COL, value_col=VALUE_COL):
    x = months if isinstance(months, list) else [months]
    data1 = new_data.loc[new_data[month_col].isin(x)]
    data1 = data1.reset_index(drop=True).dropna(subset=[value_col])
    if data1.empty:
        available = sorted(new_data[month_col].dropna().unique().tolist())
        raise ValueError(f"No data found for month(s) {x}. Available months: {available}")
    return data1, data1[value_col]


def prepare_sequences(values, look_back, data_partition):
    datasets = values.values.reshape(-1, 1)
    train_size = int(len(datasets) * data_partition)
    if train_size <= look_back or len(datasets) - train_size <= look_back:
        raise ValueError("Insufficient data for the given look_back or data_partition.")
    train, test = datasets[:train_size], datasets[train_size:]
    trainX, trainY = create_dataset(train, look_back)
    testX, testY = create_dataset(test, look_back)
    if len(trainX) == 0 or len(testX) == 0:
        raise ValueError("Insufficient data after applying look_back.")
    return trainX, trainY, testX, testY


def _hybrid_forecast(data_decomp, look_back, data_partition, trainer_kwargs):
    pred_test = []
    for col in data_decomp:
        component = data_decomp[col].values.reshape(-1, 1)
        train_size = int(len(component) * data_partition)
        if train_size <= look_back or len(component) - train_size <= look_back:
            continue
        train, test = component[:train_size], component[train_size:]
        trainX, trainY = create_dataset(train, look_back)
        testX, testY = create_dataset(test, look_back)
        if len(trainX) == 0 or len(testX) == 0:
            continue
        X_train, y_train, X_test, y_test, sc_y = scale_datasets(trainX, trainY, testX, testY)
        _, y_pred_scaled = train_sequence_model(X_train, y_train, X_test, **trainer_kwargs)
        y_pred = sc_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        pred_test.append(pd.Series(y_pred))

    if not pred_test:
        raise ValueError("No decomposed components produced predictions.")

    result_pred_test = pd.DataFrame(pred_test)
    aggregated_pred = result_pred_test.sum(axis=0, skipna=True).values.reshape(-1, 1)
    return aggregated_pred


def _evaluate_series(values, aggregated_pred, look_back, data_partition, cap):
    dataset = values.values.reshape(-1, 1)
    train_size = int(len(dataset) * data_partition)
    train, test = dataset[:train_size], dataset[train_size:]
    trainX, trainY = create_dataset(train, look_back)
    testX, testY = create_dataset(test, look_back)
    _, _, _, y_test_scaled, sc_y = scale_datasets(trainX, trainY, testX, testY)
    y_test = sc_y.inverse_transform(y_test_scaled.reshape(-1, 1))
    evaluate_predictions(y_test, aggregated_pred, cap)


# ---------------------------------------------------------------------------
# Baseline models
# ---------------------------------------------------------------------------

def svr_model(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    trainX, trainY, testX, testY = prepare_sequences(values, look_back, data_partition)
    X_train, y_train, X_test, y_test, sc_y = scale_datasets(trainX, trainY, testX, testY)

    model = SVR(kernel='rbf')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test).reshape(-1, 1)
    y_pred_inv = sc_y.inverse_transform(y_pred)
    y_test_inv = sc_y.inverse_transform(y_test.reshape(-1, 1))
    evaluate_predictions(y_test_inv, y_pred_inv, cap)


def ann_model(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    trainX, trainY, testX, testY = prepare_sequences(values, look_back, data_partition)
    X_train, y_train, X_test, y_test, sc_y = scale_datasets(trainX, trainY, testX, testY)

    _, y_pred = train_ann_model(X_train, y_train, X_test, epochs=100, batch_size=64, hidden_size=128)
    y_pred_inv = sc_y.inverse_transform(y_pred.reshape(-1, 1))
    y_test_inv = sc_y.inverse_transform(y_test.reshape(-1, 1))
    evaluate_predictions(y_test_inv, y_pred_inv, cap)


def rf_model(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    trainX, trainY, testX, testY = prepare_sequences(values, look_back, data_partition)
    X_train, y_train, X_test, y_test, sc_y = scale_datasets(trainX, trainY, testX, testY)

    model = RandomForestRegressor()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test).reshape(-1, 1)
    y_pred_inv = sc_y.inverse_transform(y_pred)
    y_test_inv = sc_y.inverse_transform(y_test.reshape(-1, 1))
    evaluate_predictions(y_test_inv, y_pred_inv, cap)


def lstm_model(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    trainX, trainY, testX, testY = prepare_sequences(values, look_back, data_partition)
    X_train, y_train, X_test, y_test, sc_y = scale_datasets(trainX, trainY, testX, testY)

    _, y_pred = train_sequence_model(
        X_train,
        y_train,
        X_test,
        epochs=100,
        batch_size=64,
        lr=1e-3,
        hidden_size=128,
        model_type="lstm",
    )
    y_pred_inv = sc_y.inverse_transform(y_pred.reshape(-1, 1))
    y_test_inv = sc_y.inverse_transform(y_test.reshape(-1, 1))
    evaluate_predictions(y_test_inv, y_pred_inv, cap)


# ---------------------------------------------------------------------------
# Hybrid models
# ---------------------------------------------------------------------------

def emd_lstm(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    emd = EMD()
    IMFs = emd(values.values)
    data_decomp = pd.DataFrame(IMFs).T

    aggregated_pred = _hybrid_forecast(
        data_decomp,
        look_back,
        data_partition,
        {'model_type': 'lstm', 'hidden_size': 128, 'epochs': 100, 'batch_size': 64, 'lr': 1e-3},
    )
    _evaluate_series(values, aggregated_pred, look_back, data_partition, cap)


def eemd_lstm(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    eemd = EEMD(noise_width=0.02)
    eemd.noise_seed(12345)
    IMFs = eemd(values.values)
    data_decomp = pd.DataFrame(IMFs).T

    aggregated_pred = _hybrid_forecast(
        data_decomp,
        look_back,
        data_partition,
        {'model_type': 'lstm', 'hidden_size': 128, 'epochs': 100, 'batch_size': 64, 'lr': 1e-3},
    )
    _evaluate_series(values, aggregated_pred, look_back, data_partition, cap)


def ceemdan_lstm(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    ceemdan = CEEMDAN(epsilon=0.05)
    ceemdan.noise_seed(12345)
    IMFs = ceemdan(values.values)
    data_decomp = pd.DataFrame(IMFs).T

    aggregated_pred = _hybrid_forecast(
        data_decomp,
        look_back,
        data_partition,
        {'model_type': 'lstm', 'hidden_size': 128, 'epochs': 100, 'batch_size': 64, 'lr': 1e-3},
    )
    _evaluate_series(values, aggregated_pred, look_back, data_partition, cap)


def proposed_method(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    ceemdan = CEEMDAN(epsilon=0.05)
    ceemdan.noise_seed(12345)
    IMFs = ceemdan(values.values)
    ceemdan_df = pd.DataFrame(IMFs).T

    imf1 = ceemdan_df.iloc[:, 0]
    ewt, _, _ = ewtpy.EWT1D(imf1, N=3)
    df_ewt = pd.DataFrame(ewt)
    if df_ewt.shape[1] > 2:
        df_ewt.drop(df_ewt.columns[2], axis=1, inplace=True)
    denoised = df_ewt.sum(axis=1, skipna=True)
    ceemdan_without_first = ceemdan_df.iloc[:, 1:]
    new_ceemdan = pd.concat([denoised, ceemdan_without_first], axis=1)

    aggregated_pred = _hybrid_forecast(
        new_ceemdan,
        look_back,
        data_partition,
        {'model_type': 'lstm', 'hidden_size': 128, 'epochs': 100, 'batch_size': 64, 'lr': 1e-3},
    )
    _evaluate_series(values, aggregated_pred, look_back, data_partition, cap)


def eemd_bo_lstm(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    eemd = EEMD(noise_width=0.02)
    eemd.noise_seed(12345)
    IMFs = eemd(values.values)
    data_decomp = pd.DataFrame(IMFs).T

    def train_component(X, y, X_test, y_test):
        def lstm_cv(units, learning_rate):
            units = int(units)
            _, y_pred = train_sequence_model(
                X,
                y,
                X_test,
                epochs=100,
                batch_size=32,
                lr=learning_rate,
                hidden_size=units,
                model_type="lstm",
            )
            return -mean_squared_error(y_test, y_pred)

        pbounds = {'units': (50, 200), 'learning_rate': (0.001, 0.01)}
        optimizer = BayesianOptimization(f=lstm_cv, pbounds=pbounds, random_state=42, allow_duplicate_points=True)
        optimizer.maximize(init_points=5, n_iter=10, acq='ei')

        best_units = int(optimizer.max['params']['units'])
        best_lr = optimizer.max['params']['learning_rate']

        _, y_pred = train_sequence_model(
            X,
            y,
            X_test,
            epochs=100,
            batch_size=64,
            lr=best_lr,
            hidden_size=best_units,
            model_type="lstm",
        )
        return y_pred

    pred_test = []
    for col in data_decomp:
        component = data_decomp[col].values.reshape(-1, 1)
        train_size = int(len(component) * data_partition)
        if train_size <= look_back or len(component) - train_size <= look_back:
            continue
        train, test = component[:train_size], component[train_size:]
        trainX, trainY = create_dataset(train, look_back)
        testX, testY = create_dataset(test, look_back)
        if len(trainX) == 0 or len(testX) == 0:
            continue
        X_train, y_train, X_test, y_test, sc_y = scale_datasets(trainX, trainY, testX, testY)
        y_pred_scaled = train_component(X_train, y_train, X_test, y_test)
        y_pred = sc_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        pred_test.append(pd.Series(y_pred))

    if not pred_test:
        raise ValueError("Bayesian optimized model could not train on any component.")

    aggregated_pred = pd.DataFrame(pred_test).sum(axis=0, skipna=True).values.reshape(-1, 1)
    _evaluate_series(values, aggregated_pred, look_back, data_partition, cap)


def emd_enn(new_data, i, look_back, data_partition, cap):
    _, values = prepare_values(new_data, i)
    emd = EMD()
    IMFs = emd(values.values)
    data_decomp = pd.DataFrame(IMFs).T

    aggregated_pred = _hybrid_forecast(
        data_decomp,
        look_back,
        data_partition,
        {
            'model_type': 'rnn',
            'hidden_size': 128,
            'epochs': 100,
            'batch_size': 64,
            'lr': 1e-3,
        },
    )
    _evaluate_series(values, aggregated_pred, look_back, data_partition, cap)


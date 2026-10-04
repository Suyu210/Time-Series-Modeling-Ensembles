"""PyTorch deep learning models for phase 4."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from stock_predictor.phase_04_deep_learning.data import Phase04Dataset


@dataclass(frozen=True)
class DeepLearningResult:
    """Forecast outputs and metadata for one P4 deep learning model."""

    model_name: str
    validation_forecast: np.ndarray
    test_forecast: np.ndarray
    metadata: dict[str, Any]
    training_seconds: float
    inference_seconds: float
    training_history: pd.DataFrame
    lag_sensitivity: pd.DataFrame


def fit_lstm_forecast(
    dataset: Phase04Dataset,
    hidden_size: int = 32,
    num_layers: int = 1,
    dropout: float = 0.0,
    learning_rate: float = 0.001,
    epochs: int = 120,
    batch_size: int = 16,
    patience: int = 20,
    random_state: int = 42,
    device: str = "auto",
) -> DeepLearningResult:
    """Fit an LSTM next-day close forecaster."""

    torch = _torch()
    resolved_device = _resolve_device(torch, device)
    input_size = len(dataset.feature_columns)

    def factory() -> Any:
        return _LSTMForecaster(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )

    return _fit_sequence_model(
        model_name="lstm",
        model_factory=factory,
        dataset=dataset,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
        resolved_device=resolved_device,
        selected_params={
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "patience": patience,
        },
        implementation="torch.nn.LSTM",
    )


def fit_transformer_forecast(
    dataset: Phase04Dataset,
    d_model: int = 32,
    nhead: int = 4,
    num_layers: int = 1,
    dim_feedforward: int = 64,
    dropout: float = 0.1,
    learning_rate: float = 0.001,
    epochs: int = 120,
    batch_size: int = 16,
    patience: int = 20,
    random_state: int = 42,
    device: str = "auto",
) -> DeepLearningResult:
    """Fit a Transformer encoder next-day close forecaster."""

    if d_model % nhead != 0:
        raise ValueError("d_model must be divisible by nhead")
    torch = _torch()
    resolved_device = _resolve_device(torch, device)
    input_size = len(dataset.feature_columns)

    def factory() -> Any:
        return _TransformerForecaster(
            input_size=input_size,
            sequence_length=dataset.sequence_length,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    return _fit_sequence_model(
        model_name="transformer",
        model_factory=factory,
        dataset=dataset,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
        resolved_device=resolved_device,
        selected_params={
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "patience": patience,
        },
        implementation="torch.nn.TransformerEncoder",
    )


def _fit_sequence_model(
    model_name: str,
    model_factory: Callable[[], Any],
    dataset: Phase04Dataset,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    patience: int,
    random_state: int,
    resolved_device: Any,
    selected_params: dict[str, Any],
    implementation: str,
) -> DeepLearningResult:
    torch = _torch()
    _set_seed(torch, random_state)
    model = model_factory().to(resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()
    train_loader = _make_loader(torch, dataset.train.x, dataset.train.y_scaled, batch_size, random_state)

    best_state = copy.deepcopy(model.state_dict())
    best_validation_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    history_rows: list[dict[str, Any]] = []

    training_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_rows = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(resolved_device)
            batch_y = batch_y.to(resolved_device)
            optimizer.zero_grad(set_to_none=True)
            forecast = model(batch_x)
            loss = loss_fn(forecast, batch_y)
            loss.backward()
            optimizer.step()
            rows = int(batch_x.shape[0])
            total_loss += float(loss.detach().cpu()) * rows
            total_rows += rows

        train_loss = total_loss / max(total_rows, 1)
        validation_loss = _evaluate_scaled_loss(torch, model, dataset.validation.x, dataset.validation.y_scaled, resolved_device, loss_fn)
        history_rows.append(
            {
                "model_name": model_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": learning_rate,
                "device": str(resolved_device),
            }
        )

        if validation_loss < best_validation_loss - 1e-8:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    training_seconds = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    validation_scaled = _predict_scaled(torch, model, dataset.validation.x, resolved_device)
    test_scaled = _predict_scaled(torch, model, dataset.test.x, resolved_device)
    inference_seconds = time.perf_counter() - inference_start

    validation_forecast = _scaled_target_to_price(dataset, dataset.validation.metadata, validation_scaled)
    test_forecast = _scaled_target_to_price(dataset, dataset.test.metadata, test_scaled)
    lag_sensitivity = _calculate_lag_sensitivity(torch, model, dataset, resolved_device, model_name)
    history = pd.DataFrame(history_rows)

    return DeepLearningResult(
        model_name=model_name,
        validation_forecast=validation_forecast,
        test_forecast=test_forecast,
        metadata={
            "implementation": implementation,
            "selected_params": selected_params,
            "device": str(resolved_device),
            "cuda_available": bool(torch.cuda.is_available()),
            "best_epoch": int(best_epoch),
            "stopped_epoch": int(history["epoch"].iloc[-1]) if not history.empty else 0,
            "best_validation_loss_scaled": float(best_validation_loss),
            "sequence_length": int(dataset.sequence_length),
            "feature_count": int(len(dataset.feature_columns)),
            "target_mode": dataset.target_mode,
            "target_mean": float(dataset.target_mean),
            "target_scale": float(dataset.target_scale),
        },
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        training_history=history,
        lag_sensitivity=lag_sensitivity,
    )


class _LSTMForecaster:
    """Small LSTM regressor using the last hidden state."""

    def __new__(cls, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> Any:
        torch = _torch()

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                effective_dropout = dropout if num_layers > 1 else 0.0
                self.lstm = torch.nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=effective_dropout,
                    batch_first=True,
                )
                self.head = torch.nn.Sequential(
                    torch.nn.LayerNorm(hidden_size),
                    torch.nn.Linear(hidden_size, 1),
                )

            def forward(self, x: Any) -> Any:
                output, _ = self.lstm(x)
                return self.head(output[:, -1, :]).squeeze(-1)

        return Model()


class _TransformerForecaster:
    """Small Transformer encoder regressor with learnable positional encoding."""

    def __new__(
        cls,
        input_size: int,
        sequence_length: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> Any:
        torch = _torch()

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_projection = torch.nn.Linear(input_size, d_model)
                self.position_embedding = torch.nn.Parameter(torch.zeros(1, sequence_length, d_model))
                encoder_layer = torch.nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                )
                self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
                self.head = torch.nn.Sequential(
                    torch.nn.LayerNorm(d_model),
                    torch.nn.Linear(d_model, 1),
                )

            def forward(self, x: Any) -> Any:
                sequence_width = x.shape[1]
                encoded_input = self.input_projection(x) + self.position_embedding[:, :sequence_width, :]
                encoded = self.encoder(encoded_input)
                return self.head(encoded[:, -1, :]).squeeze(-1)

        return Model()


def _make_loader(torch: Any, x: np.ndarray, y: np.ndarray, batch_size: int, random_state: int) -> Any:
    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    generator = torch.Generator()
    generator.manual_seed(random_state)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)


def _evaluate_scaled_loss(torch: Any, model: Any, x: np.ndarray, y: np.ndarray, device: Any, loss_fn: Any) -> float:
    model.eval()
    with torch.no_grad():
        x_tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
        y_tensor = torch.as_tensor(y, dtype=torch.float32, device=device)
        forecast = model(x_tensor)
        return float(loss_fn(forecast, y_tensor).detach().cpu())


def _predict_scaled(torch: Any, model: Any, x: np.ndarray, device: Any, batch_size: int = 256) -> np.ndarray:
    model.eval()
    forecasts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32, device=device)
            forecasts.append(model(batch).detach().cpu().numpy().astype(np.float32))
    if not forecasts:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(forecasts).astype(np.float32)


def _calculate_lag_sensitivity(
    torch: Any,
    model: Any,
    dataset: Phase04Dataset,
    device: Any,
    model_name: str,
) -> pd.DataFrame:
    base_scaled = _predict_scaled(torch, model, dataset.test.x, device)
    base_price = _scaled_target_to_price(dataset, dataset.test.metadata, base_scaled)
    rows: list[dict[str, Any]] = []
    for lag_index in range(dataset.sequence_length):
        mutated = dataset.test.x.copy()
        mutated[:, lag_index, :] = 0.0
        mutated_price = _scaled_target_to_price(dataset, dataset.test.metadata, _predict_scaled(torch, model, mutated, device))
        mean_abs_change = float(np.mean(np.abs(base_price - mutated_price))) if len(base_price) else math.nan
        rows.append(
            {
                "model_name": model_name,
                "lag_index": int(lag_index),
                "lag_from_target": int(dataset.sequence_length - lag_index),
                "mean_abs_prediction_change": mean_abs_change,
                "test_rows": int(len(dataset.test.metadata)),
            }
        )
    frame = pd.DataFrame(rows)
    total = float(frame["mean_abs_prediction_change"].sum()) if not frame.empty else 0.0
    frame["relative_importance"] = frame["mean_abs_prediction_change"] / total if total > 0.0 else 0.0
    return frame


def _inverse_scaled_target(dataset: Phase04Dataset, values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32) * dataset.target_scale + dataset.target_mean).astype(float)


def _scaled_target_to_price(dataset: Phase04Dataset, metadata: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    target_values = _inverse_scaled_target(dataset, values)
    if dataset.target_mode == "price":
        return target_values
    previous_close = metadata["previous_close"].astype(float).to_numpy()
    return (previous_close * np.exp(target_values)).astype(float)


def _resolve_device(torch: Any, requested_device: str) -> Any:
    requested = requested_device.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but torch.cuda.is_available() is False")
    return torch.device(requested)


def _set_seed(torch: Any, random_state: int) -> None:
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - dependency validation path
        raise RuntimeError("PyTorch is required for phase 4 deep learning models") from exc
    return torch

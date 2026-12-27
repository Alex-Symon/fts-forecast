"""Рекурентна мережа LSTM. Потребує додаткового пакета tensorflow."""

from __future__ import annotations

import numpy as np

from .base import Forecaster, register


@register
class LstmForecaster(Forecaster):
    """Архітектура початкової системи: чотири шари LSTM по 50 нейронів.

    На відміну від неї, масштабування й навчання бачать лише передану історію.
    """

    name = "lstm"
    title = "LSTM"

    def __init__(self, look_back: int = 7, epochs: int = 25, seed: int = 42) -> None:
        self._look_back = look_back
        self._epochs = epochs
        self._seed = seed
        self._low = 0.0
        self._span = 1.0
        self._network = None

    def fit(self, history: np.ndarray) -> "LstmForecaster":
        import keras  # pylint: disable=import-outside-toplevel

        keras.utils.set_random_seed(self._seed)
        self._low = float(history.min())
        self._span = float(history.max() - history.min()) or 1.0
        scaled = self._scale(history)
        inputs = np.lib.stride_tricks.sliding_window_view(scaled, self._look_back)[:-1]
        layers = keras.layers
        network = keras.Sequential([layers.Input((self._look_back, 1))])
        for index in range(4):
            network.add(layers.LSTM(50, return_sequences=index < 3))
            network.add(layers.Dropout(0.1))
        network.add(layers.Dense(1))
        network.compile(optimizer="adam", loss="mean_squared_error")
        network.fit(
            inputs[..., None],
            scaled[self._look_back :],
            epochs=self._epochs,
            batch_size=32,
            verbose=0,
        )
        self._network = network
        return self

    def _predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        if self._network is None:
            raise RuntimeError("Модель не навчено")
        window = list(self._scale(history[-self._look_back :]))
        for _ in range(horizon):
            batch = np.array(window[-self._look_back :])[None, :, None]
            window.append(float(np.asarray(self._network(batch, training=False))[0, 0]))
        return np.array(window[self._look_back :]) * self._span + self._low

    def _scale(self, values: np.ndarray) -> np.ndarray:
        return (values - self._low) / self._span

"""Regressione lineare multipla con Gradient Descent e MSE."""

import numpy as np


def predict(X, w, b):
    """Calcola le previsioni con i pesi w e il bias b."""
    # X: matrice (n osservazioni, 5 caratteristiche).
    # w: vettore di 5 pesi. Il prodotto @ dà una previsione per ogni riga.
    # Il bias viene aggiunto a tutte le previsioni.
    return X @ w + b


def mse(predictions, actual_values):
    """Media degli errori al quadrato: (1/n) * somma((previsto - reale)^2)."""
    return float(np.mean((predictions - actual_values) ** 2))


def compute_gradient(X, y, w, b):
    """Calcola le derivate della MSE rispetto ai pesi e al bias."""
    predictions = predict(X, w, b)
    errors = predictions - y
    n = len(y)

    # X.T: trasposta di X. Una riga per ogni caratteristica.
    # Moltiplicando per gli errori otteniamo un contributo per ogni peso.
    dw = (2 / n) * (X.T @ errors)

    # Il bias agisce allo stesso modo su tutte le previsioni.
    db = (2 / n) * np.sum(errors)

    return dw, db


def train(X, y, w, b, learning_rate, epochs):
    """Aggiorna i parametri usando tutto il Training set a ogni epoca."""
    for _ in range(epochs):
        # I due gradienti sono calcolati con gli stessi parametri attuali.
        dw, db = compute_gradient(X, y, w, b)

        # Ci muoviamo in direzione opposta al gradiente.
        w = w - learning_rate * dw
        b = b - learning_rate * db

    return w, b


if __name__ == "__main__":
    # Stesso esempio didattico della regressione con una sola caratteristica.
    X = np.array([[20], [25], [30]], dtype=float)
    y = np.array([70, 85, 100], dtype=float)

    w, b = train(X, y, np.array([3.0]), 5.0, 0.0001, 100)
    print("Peso finale:", w)
    print("Bias finale:", b)
    print("MSE finale:", mse(predict(X, w, b), y))

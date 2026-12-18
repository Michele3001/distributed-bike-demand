"""Lettura del CSV, preparazione e suddivisione cronologica dei dati."""

import csv


def load_dataset(file_path):
    """Restituisce X (caratteristiche) e y (noleggi reali) come liste."""
    X = []
    y = []

    with open(file_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        # Ordine cronologico: prima la data (YYYY-MM-DD), poi l'ora.
        rows = sorted(reader, key=lambda row: (row["dteday"], int(row["hr"])))

        for row in rows:
            # Temperatura, umidità e vento sono già normalizzati nel CSV.
            # L'ora viene riportata tra 0 e 1 dividendo per 23.
            X.append([
                float(row["temp"]),
                float(row["hum"]),
                float(row["windspeed"]),
                float(row["hr"]) / 23,
                float(row["workingday"])
            ])

            # Target: totale dei noleggi. Non usiamo casual e registered
            # come input perché la loro somma è proprio cnt (data leakage).
            y.append(float(row["cnt"]))

    return X, y


def split_dataset(X, y):
    """Divide X e y nello stesso ordine: 70% training, 15% validation, 15% test."""
    if len(X) != len(y):
        raise ValueError("Il numero di osservazioni e target deve coincidere.")

    n = len(X)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    # Le slice escludono l'indice finale: gli insiemi non si sovrappongono.
    training = (X[:train_end], y[:train_end])
    validation = (X[train_end:val_end], y[train_end:val_end])
    test = (X[val_end:], y[val_end:])

    return training, validation, test


def prepare_dataset(file_path="data/hour.csv"):
    """Carica i dati, li converte in array NumPy e li divide nei tre insiemi."""
    import numpy as np

    X, y = load_dataset(file_path)
    return split_dataset(np.array(X, dtype=float), np.array(y, dtype=float))


if __name__ == "__main__":
    training, validation, test = prepare_dataset()

    print("Dataset totale:", sum(len(part[0]) for part in (training, validation, test)))
    print("Training:", len(training[0]))
    print("Validazione:", len(validation[0]))
    print("Test:", len(test[0]))

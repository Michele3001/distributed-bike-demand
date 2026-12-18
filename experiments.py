"""Esperimenti indipendenti e coordinamento sequenziale/parallelo."""

import os

# Prima di importare NumPy, limitiamo i thread interni delle librerie
# numeriche per isolare, per quanto possibile, il parallelismo dei processi.
# Il rispetto di queste impostazioni dipende dal backend numerico.
for variable in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"
):
    os.environ[variable] = "1"

import numpy as np
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from model import train, predict, mse


# Stesse configurazioni per il benchmark e la valutazione.
LEARNING_RATES = [0.001, 0.01, 0.05, 0.1]
EPOCH_COUNTS = [1000, 5000]


def run_experiment(X_train, y_train, X_val, y_val, learning_rate, epochs):
    """Addestra un singolo modello e restituisce parametri e metriche."""
    # Ogni esperimento crea parametri propri, senza pesi condivisi.
    w = np.zeros(X_train.shape[1])
    b = 0.0

    w, b = train(X_train, y_train, w, b, learning_rate, epochs)

    training_loss = mse(predict(X_train, w, b), y_train)
    validation_loss = mse(predict(X_val, w, b), y_val)

    return {
        "learning_rate": learning_rate,
        "epochs": epochs,
        "w": w,
        "b": b,
        "training_mse": training_loss,
        "validation_mse": validation_loss
    }


def run_trial(training, validation, epochs, workers):
    """Esegue tutti gli esperimenti e misura il loro tempo totale."""
    X_train, y_train = training
    X_val, y_val = validation
    results = []

    # La lettura del dataset avviene prima di chiamare questa funzione.
    start = perf_counter()

    if workers == 0:
        # Esecuzione sequenziale: quattro modelli, uno alla volta.
        for lr in LEARNING_RATES:
            result = run_experiment(
                X_train, y_train, X_val, y_val, lr, epochs
            )
            results.append(result)

    else:
        # Anche la creazione e la chiusura del pool sono nel tempo misurato.
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = []

            # FAN-OUT: invio una attività indipendente per ogni Learning Rate.
            for lr in LEARNING_RATES:
                future = executor.submit(
                    run_experiment, X_train, y_train, X_val, y_val, lr, epochs
                )
                futures.append(future)

            # FAN-IN: attendo e raccolgo i risultati (non sommo i pesi).
            for future in futures:
                results.append(future.result())

    elapsed = perf_counter() - start
    return elapsed, results


def select_best(results):
    """Seleziona il modello con la MSE di validazione minore."""
    return min(results, key=lambda result: result["validation_mse"])

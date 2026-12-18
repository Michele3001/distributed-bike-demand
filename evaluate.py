"""Scelta sulla validazione e valutazione finale sul Test set."""

from experiments import run_trial, select_best, EPOCH_COUNTS
from data_loader import prepare_dataset
from model import predict, mse
import numpy as np


def main():
    training, validation, test = prepare_dataset()
    _, y_train = training
    X_test, y_test = test

    results = []

    # Quattro Learning Rate per ciascuno dei due numeri di epoche.
    # Il Test set non viene passato agli esperimenti.
    for epochs in EPOCH_COUNTS:
        _, models = run_trial(training, validation, epochs, workers=4)
        results.extend(models)

    # Scelgo fra gli otto modelli usando esclusivamente la validazione.
    best = select_best(results)

    # Solo ora misuro le previsioni sui dati mai usati per la selezione.
    predictions = predict(X_test, best["w"], best["b"])
    test_loss = mse(predictions, y_test)

    # Baseline ingenua: per ogni esempio prevedo la media del training.
    baseline = np.full(len(y_test), np.mean(y_train))
    baseline_loss = mse(baseline, y_test)

    print("Migliore Learning Rate:", best["learning_rate"])
    print("Epoche:", best["epochs"])
    print("MSE training:", best["training_mse"])
    print("MSE validation:", best["validation_mse"])
    print("MSE test:", test_loss)
    print("MSE baseline test:", baseline_loss)


if __name__ == "__main__":
    main()

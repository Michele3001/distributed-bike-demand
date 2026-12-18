"""Primo confronto: stesso lavoro in sequenziale e con quattro worker."""

# Importare experiments prima di usare NumPy imposta i limiti dei thread.
from experiments import run_trial, select_best
from data_loader import prepare_dataset


def main():
    training, validation, _ = prepare_dataset()

    # Stesso dataset, stesse epoche e stessi Learning Rate in entrambe le prove.
    for workers in (0, 4):
        elapsed, results = run_trial(training, validation, 1000, workers)
        best = select_best(results)

        label = "Sequenziale" if workers == 0 else "Parallelo (4 worker)"
        print(f"\n--- {label} ---")

        for result in results:
            print("LR:", result["learning_rate"],
                  "MSE validazione:", result["validation_mse"])

        print("Migliore Learning Rate:", best["learning_rate"])
        print("Migliore MSE:", best["validation_mse"])
        print("Tempo:", elapsed, "secondi")


# Necessario con i processi: impedisce di avviare nuovamente il main
# quando un worker importa il modulo iniziale.
if __name__ == "__main__":
    main()

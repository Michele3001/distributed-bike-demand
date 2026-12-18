"""Benchmark: mediana di cinque misure per ogni configurazione."""

from experiments import run_trial, EPOCH_COUNTS
from data_loader import prepare_dataset
import numpy as np
from statistics import median


def main():
    training, validation, _ = prepare_dataset()
    repetitions = 5

    for epochs in EPOCH_COUNTS:
        # workers=0 significa senza pool di processi.
        times = {0: [], 1: [], 2: [], 4: []}
        print(f"\n--- Benchmark: {epochs} epoche ---")

        for repetition in range(repetitions):
            reference = None

            for workers in times:
                elapsed, results = run_trial(
                    training, validation, epochs, workers
                )
                times[workers].append(elapsed)

                # Controllo le MSE di validazione fuori dalla misura del tempo.
                losses = [result["validation_mse"] for result in results]
                if workers == 0:
                    reference = losses
                elif not np.allclose(reference, losses):
                    raise RuntimeError("Risultati non equivalenti.")

            print(f"Ripetizione {repetition + 1} completata")

        # Mediana delle cinque esecuzioni sequenziali per lo Speedup.
        sequential_time = median(times[0])

        for workers in times:
            elapsed = median(times[workers])
            speedup = sequential_time / elapsed
            # Il caso sequenziale usa un esecutore, senza pool.
            efficiency = speedup / max(1, workers) * 100

            label = "Sequenziale" if workers == 0 else f"{workers} worker"
            print(
                f"{label}: Tempo={elapsed:.4f}s | "
                f"Speedup={speedup:.2f}x | Efficienza={efficiency:.2f}%"
            )


if __name__ == "__main__":
    main()

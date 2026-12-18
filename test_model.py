import unittest
from experiments import run_trial, select_best
from data_loader import prepare_dataset
import numpy as np

from model import predict, mse, compute_gradient, train
from data_loader import split_dataset


class TestModel(unittest.TestCase):

    def setUp(self):
        # Dataset didattico utilizzato durante lo sviluppo
        self.X = np.array([[20], [25], [30]], dtype=float)
        self.y = np.array([70, 85, 100], dtype=float)
        self.w = np.array([3.0])
        self.b = 5.0

    def test_prediction(self):
        predictions = predict(self.X, self.w, self.b)

        np.testing.assert_allclose(
            predictions, [65, 80, 95]
        )

    def test_mse(self):
        predictions = predict(self.X, self.w, self.b)

        self.assertAlmostEqual(mse(predictions, self.y), 25.0)

    def test_gradient(self):
        dw, db = compute_gradient(
            self.X, self.y, self.w, self.b
        )

        np.testing.assert_allclose(dw, [-250])
        self.assertAlmostEqual(db, -10.0)

    def test_training(self):
        initial_loss = mse(
            predict(self.X, self.w, self.b), self.y
        )

        w, b = train(
            self.X, self.y, self.w, self.b,
            0.0001, 100
        )

        final_loss = mse(predict(self.X, w, b), self.y)

        self.assertLess(final_loss, initial_loss)
        self.assertAlmostEqual(final_loss, 0.646712389709231)

    def test_dataset_split(self):
        X = list(range(20))
        y = list(range(100, 120))

        training, validation, test = split_dataset(X, y)

        self.assertEqual(len(training[0]), 14)
        self.assertEqual(len(validation[0]), 3)
        self.assertEqual(len(test[0]), 3)

        self.assertEqual(
            training[0] + validation[0] + test[0], X
        )
        self.assertEqual(training[1] + validation[1] + test[1], y)
        self.assertEqual(validation[1][0], 114)

    def test_dataset_reale(self):
        training, validation, test = prepare_dataset()
        self.assertEqual(training[0].shape, (12165, 5))
        self.assertEqual(validation[0].shape, (2607, 5))
        self.assertEqual(test[0].shape, (2607, 5))
        self.assertEqual(training[1][0], 16.0)

    def test_equivalenza_sequenziale_parallela(self):
        # Un dataset piccolo basta per verificare le due modalità.
        # Non usiamo il Test set reale per selezionare la configurazione.
        X = np.array([[0.2], [0.4], [0.6]], dtype=float)
        y = np.array([2, 4, 6], dtype=float)
        training = (X, y)
        validation = (X, y)

        _, sequential = run_trial(training, validation, epochs=20, workers=0)
        _, parallel = run_trial(training, validation, epochs=20, workers=2)

        for result_seq, result_par in zip(sequential, parallel):
            self.assertEqual(result_seq["learning_rate"], result_par["learning_rate"])
            np.testing.assert_allclose(result_seq["w"], result_par["w"])
            self.assertAlmostEqual(result_seq["b"], result_par["b"])
            self.assertAlmostEqual(
                result_seq["validation_mse"], result_par["validation_mse"]
            )

        self.assertEqual(
            select_best(sequential)["learning_rate"],
            select_best(parallel)["learning_rate"]
        )


if __name__ == "__main__":
    unittest.main()
"""Esempio didattico senza NumPy: una sola caratteristica (temperatura)."""


def predict(x, w, b):
    return w * x + b


def mse(predictions, actual_values):
    total_error = 0
    for prediction, actual in zip(predictions, actual_values):
        total_error += (prediction - actual) ** 2
    return total_error / len(predictions)


def compute_gradient(temperatures, actual_values, w, b):
    dw = 0
    db = 0
    n = len(temperatures)

    # Ricalcolo gli errori con i parametri attuali.
    for x, actual in zip(temperatures, actual_values):
        error = predict(x, w, b) - actual
        dw += error * x
        db += error

    return (2 / n) * dw, (2 / n) * db


def train(temperatures, actual_values, w, b, learning_rate, epochs):
    for _ in range(epochs):
        dw, db = compute_gradient(temperatures, actual_values, w, b)
        w = w - learning_rate * dw
        b = b - learning_rate * db
    return w, b


if __name__ == "__main__":
    # Dati inventati: servono per capire l'algoritmo, non per l'elaborato reale.
    temperatures = [20, 25, 30]
    actual_values = [70, 85, 100]
    w, b = train(temperatures, actual_values, 3, 5, 0.0001, 100)

    predictions = [predict(x, w, b) for x in temperatures]

    print("Peso finale:", w)
    print("Bias finale:", b)
    print("Valori previsti:", predictions)
    print("Valori reali:", actual_values)
    print("MSE finale:", mse(predictions, actual_values))

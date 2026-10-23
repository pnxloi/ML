import numpy as np

class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, n_iters=1000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        y = y.ravel()

        for _ in range(self.n_iters):
            y_predicted = np.dot(X, self.weights) + self.bias

            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


if __name__ == "__main__":
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    true_w = 3.0
    true_b = 4.0
    y = true_w * X.ravel() + true_b + np.random.randn(100) * 0.5

    model = LinearRegressionScratch(learning_rate=0.01, n_iters=1000)
    model.fit(X, y)

    print(f"Trọng số thực tế (True weights): w = {true_w}, b = {true_b}")
    print(f"Trọng số mô hình học được: w = {model.weights[0]:.4f}, b = {model.bias:.4f}")

    X_test = np.array([[1.0], [5.0], [10.0]])
    predictions = model.predict(X_test)
    print("Dự đoán cho X_test [1, 5, 10]:", predictions)
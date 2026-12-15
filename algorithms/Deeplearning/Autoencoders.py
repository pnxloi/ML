import numpy as np
from algorithms.base import BaseEstimator
from algorithms.Deeplearning.FeedforwardAndBackprop import ActivationLayer, DenseLayer


# Mạng Tự mã hóa (Undercomplete Autoencoder) nén dữ liệu qua nút cổ chai và tối thiểu hóa sai số tái tạo MSE.
class Autoencoder(BaseEstimator):
    # Khởi tạo chiều vào, chiều ẩn, chiều nút cổ chai, tốc độ học, số epoch và seed.
    def __init__(self, input_dim, latent_dim=4, hidden_dim=16, lr=0.05, epochs=150, random_state=None):
        self.lr = lr
        self.epochs = epochs
        self.encoder = [
            DenseLayer(input_dim, hidden_dim, random_state=random_state),
            ActivationLayer("tanh"),
            DenseLayer(hidden_dim, latent_dim, random_state=None if random_state is None else random_state + 1),
        ]
        self.decoder = [
            DenseLayer(latent_dim, hidden_dim, random_state=None if random_state is None else random_state + 2),
            ActivationLayer("tanh"),
            DenseLayer(hidden_dim, input_dim, random_state=None if random_state is None else random_state + 3),
        ]
        self.loss_history_ = []

    # Mã hóa X thành biểu diễn ẩn Z.
    def encode(self, X):
        out = np.asarray(X, dtype=float)
        for layer in self.encoder:
            out = layer.forward(out)
        return out

    # Giải mã biểu diễn ẩn Z về không gian dữ liệu gốc.
    def decode(self, Z):
        out = np.asarray(Z, dtype=float)
        for layer in self.decoder:
            out = layer.forward(out)
        return out

    # Thực hiện một bước tối ưu tái tạo X_target từ X_input bằng Backpropagation.
    def _train_step(self, X_input, X_target):
        X_hat = self.decode(self.encode(X_input))
        diff = X_hat - X_target
        loss = float(0.5 * np.mean(diff ** 2))
        grad = diff / X_target.shape[0]
        for layer in reversed(self.encoder + self.decoder):
            grad = layer.backward(grad)
        for layer in self.encoder + self.decoder:
            for p, g in layer.params_and_grads():
                p -= self.lr * g
        return loss

    # Huấn luyện Autoencoder tối thiểu hóa sai số tái tạo trên X.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.loss_history_ = [self._train_step(X, X) for _ in range(self.epochs)]
        return self


# Denoising Autoencoder (DAE) làm nhiễu đầu vào và học ánh xạ khử nhiễu chiếu ngược về đa tạp sạch.
class DenoisingAutoencoder(Autoencoder):
    # Khởi tạo kiến trúc thừa kế từ Autoencoder kèm độ lệch chuẩn nhiễu noise_level.
    def __init__(self, input_dim, latent_dim=4, hidden_dim=16, noise_level=0.2, lr=0.05, epochs=150, random_state=None):
        super().__init__(input_dim, latent_dim, hidden_dim, lr, epochs, random_state)
        self.noise_level = noise_level
        self.rng = np.random.default_rng(random_state)

    # Huấn luyện tái tạo X sạch từ phiên bản nhiễu X + noise_level * N(0, I).
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.loss_history_ = []
        for _ in range(self.epochs):
            X_noisy = X + self.noise_level * self.rng.normal(size=X.shape)
            self.loss_history_.append(self._train_step(X_noisy, X))
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(40, 2))
    X = Z @ rng.normal(size=(2, 6))
    ae = Autoencoder(6, 2, 12, lr=0.1, epochs=120, random_state=0).fit(X)
    dae = DenoisingAutoencoder(6, 2, 12, noise_level=0.1, lr=0.1, epochs=120, random_state=0).fit(X)
    print("AE loss:", round(ae.loss_history_[0], 4), "->", round(ae.loss_history_[-1], 4))
    print("DAE loss:", round(dae.loss_history_[0], 4), "->", round(dae.loss_history_[-1], 4))

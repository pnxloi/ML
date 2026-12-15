import numpy as np
from algorithms.Deeplearning.FeedforwardAndBackprop import ActivationLayer, DenseLayer
from algorithms.utils import sigmoid


# Mạng Sinh Đối nghịch (GAN) gồm Generator và Discriminator huấn luyện luân phiên theo Non-Saturating Loss.
class GenerativeAdversarialNetwork:
    # Khởi tạo chiều nhiễu latent_dim, chiều dữ liệu data_dim, chiều ẩn, tốc độ học và seed.
    def __init__(self, latent_dim=4, data_dim=2, hidden_dim=16, lr=0.01, d_steps=1, random_state=None):
        self.latent_dim = latent_dim
        self.data_dim = data_dim
        self.lr = lr
        self.d_steps = d_steps
        self.rng = np.random.default_rng(random_state)
        self.G = [
            DenseLayer(latent_dim, hidden_dim, random_state=random_state),
            ActivationLayer("leaky_relu", alpha=0.2),
            DenseLayer(hidden_dim, data_dim, random_state=None if random_state is None else random_state + 1),
        ]
        self.D = [
            DenseLayer(data_dim, hidden_dim, random_state=None if random_state is None else random_state + 2),
            ActivationLayer("leaky_relu", alpha=0.2),
            DenseLayer(hidden_dim, 1, random_state=None if random_state is None else random_state + 3),
        ]

    # Lan truyền xuôi qua chuỗi tầng bất kỳ.
    @staticmethod
    def _forward_seq(layers, x):
        for layer in layers:
            x = layer.forward(x)
        return x

    # Lan truyền ngược qua chuỗi tầng và tùy chọn cập nhật tham số.
    def _backward_seq(self, layers, grad, update=True):
        for layer in reversed(layers):
            grad = layer.backward(grad)
        if update:
            for layer in layers:
                for p, g in layer.params_and_grads():
                    p -= self.lr * g
        return grad

    # Sinh mẫu giả từ vector nhiễu chuẩn z.
    def generate(self, z):
        return self._forward_seq(self.G, np.asarray(z, dtype=float))

    # Ước lượng xác suất mẫu x thuộc phân phối dữ liệu thật.
    def discriminate(self, x):
        return sigmoid(self._forward_seq(self.D, np.asarray(x, dtype=float)))

    # Huấn luyện luân phiên Discriminator (BCE thật/giả) và Generator (Non-Saturating Loss).
    def fit(self, X_real, epochs=60, batch_size=16):
        X_real = np.asarray(X_real, dtype=float)
        n = X_real.shape[0]
        for _ in range(epochs):
            for _ in range(self.d_steps):
                idx = self.rng.integers(0, n, size=batch_size)
                x_r = X_real[idx]
                z = self.rng.normal(size=(batch_size, self.latent_dim))
                x_f = self.generate(z)
                p_r = self.discriminate(x_r)
                self._backward_seq(self.D, (p_r - 1.0) / batch_size, update=True)
                p_f = self.discriminate(x_f)
                self._backward_seq(self.D, p_f / batch_size, update=True)

            z = self.rng.normal(size=(batch_size, self.latent_dim))
            x_f = self.generate(z)
            p_f = self.discriminate(x_f)
            d_x_f = self._backward_seq(self.D, (p_f - 1.0) / batch_size, update=False)
            self._backward_seq(self.G, d_x_f, update=True)
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_real = rng.normal(2.0, 0.5, (40, 2))
    gan = GenerativeAdversarialNetwork(latent_dim=4, data_dim=2, random_state=0).fit(X_real, epochs=40)
    samples = gan.generate(rng.normal(size=(5, 4)))
    print("GAN samples shape:", samples.shape, "D(real) mean:", round(float(np.mean(gan.discriminate(X_real))), 3))

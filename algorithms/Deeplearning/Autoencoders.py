import numpy as np


# Mạng Tự mã hóa (Undercomplete Autoencoder) nén dữ liệu qua nút cổ chai z = Enc(x) và tái tạo x_hat = Dec(z).
class Autoencoder:
    # Khởi tạo kích thước đầu vào, chiều không gian ẩn latent_dim, tốc độ học và số epoch.
    def __init__(self, input_dim, latent_dim=8, hidden_dim=32, lr=0.01, epochs=100):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.params_ = {}

    # Mã hóa đầu vào X thành biểu diễn ẩn thấp chiều Z.
    def encode(self, X):
        # Hướng dẫn:
        # 1. Truyền X qua các tầng Dense + Activation của Encoder để thu được Z (N, latent_dim).
        raise NotImplementedError("Hãy tự cài đặt hàm encode tại đây")

    # Giải mã biểu diễn ẩn Z về không gian dữ liệu gốc X_hat.
    def decode(self, Z):
        # Hướng dẫn:
        # 1. Truyền Z qua các tầng Decoder để tái tạo X_hat (N, input_dim).
        raise NotImplementedError("Hãy tự cài đặt hàm decode tại đây")

    # Huấn luyện tối thiểu hóa sai số tái tạo MSE (1/N) ||X - Dec(Enc(X))||_F^2 bằng Backpropagation.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo trọng số Encoder/Decoder theo Xavier/He.
        # 2. Lặp qua self.epochs: chạy encode -> decode -> tính MSE loss và lan truyền ngược cập nhật tham số.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


# Denoising Autoencoder (DAE) làm nhiễu đầu vào x_tilde và học ánh xạ khử nhiễu chiếu ngược về đa tạp dữ liệu.
class DenoisingAutoencoder(Autoencoder):
    # Khởi tạo kiến trúc thừa kế từ Autoencoder kèm cường độ nhiễu Gaussian hoặc masking noise_level.
    def __init__(self, input_dim, latent_dim=8, hidden_dim=32, noise_level=0.2, lr=0.01, epochs=100):
        super().__init__(input_dim=input_dim, latent_dim=latent_dim, hidden_dim=hidden_dim, lr=lr, epochs=epochs)
        self.noise_level = noise_level

    # Gây nhiễu đầu vào X (cộng Gaussian noise hoặc tắt ngẫu nhiên tọa độ) rồi huấn luyện tái tạo X sạch ban đầu.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Ở mỗi bước, sinh X_corrupted = X + noise_level * normal(0, 1, size=X.shape).
        # 2. Chạy X_hat = self.decode(self.encode(X_corrupted)) và tính mất mát MSE so với X sạch gốc.
        # 3. Lan truyền ngược và cập nhật tham số.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    print(Autoencoder(16, 4), DenoisingAutoencoder(16, 4))

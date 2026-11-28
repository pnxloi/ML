import numpy as np

# Mạng Autoencoder học biểu diễn nén phi tuyến không giám sát gồm bộ mã hóa Encoder và giải mã Decoder.
class Autoencoder:
    # Khởi tạo số chiều dữ liệu gốc input_dim, số chiều không gian ẩn latent_dim và learning rate.
    def __init__(self, input_dim, latent_dim, lr=0.01):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.lr = lr

    # Nén dữ liệu đầu vào X thành vector biểu diễn trong không gian ẩn z = f_enc(X).
    def encode(self, X):
        # Hướng dẫn:
        # 1. Lan truyền qua các tầng mã hóa.
        # 2. Trả về ma trận vector tiềm ẩn z.
        raise NotImplementedError("Hãy tự cài đặt hàm encode tại đây")

    # Tái tạo lại dữ liệu gốc từ vector tiềm ẩn: X_recon = f_dec(z).
    def decode(self, z):
        # Hướng dẫn:
        # 1. Lan truyền z qua các tầng giải mã.
        # 2. Trả về dữ liệu tái tạo X_recon.
        raise NotImplementedError("Hãy tự cài đặt hàm decode tại đây")

    # Tối thiểu hóa sai số tái tạo Reconstruction Loss (MSE) giữa X và X_recon.
    def fit(self, X, epochs=100):
        # Hướng dẫn:
        # 1. Trong mỗi epoch:
        #    a. z = self.encode(X).
        #    b. X_hat = self.decode(z).
        #    c. Tính loss = MSE(X, X_hat).
        #    d. Lan truyền ngược cập nhật trọng số cho cả decoder và encoder.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    ae = Autoencoder(10, 2)
    print('Autoencoder initialized successfully.')

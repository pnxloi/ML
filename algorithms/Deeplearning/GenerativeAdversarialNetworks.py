import numpy as np


# Mạng Sinh Đối nghịch (GAN) gồm Generator G(z) và Discriminator D(x) huấn luyện luân phiên theo trò chơi Minimax.
class GenerativeAdversarialNetwork:
    # Khởi tạo chiều nhiễu ẩn latent_dim, chiều dữ liệu data_dim, tốc độ học và số bước cập nhật D mỗi bước G.
    def __init__(self, latent_dim=16, data_dim=2, hidden_dim=32, lr=0.001, d_steps=1, random_state=None):
        self.latent_dim = latent_dim
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.d_steps = d_steps
        self.random_state = random_state
        self.G_params_ = {}
        self.D_params_ = {}

    # Lan truyền xuôi Generator ánh xạ nhiễu chuẩn z ~ N(0, I) thành mẫu giả x_fake.
    def generate(self, z):
        # Hướng dẫn:
        # 1. Đưa z qua mạng MLP của Generator (ví dụ LeakyReLU ở tầng ẩn) và trả về x_fake.
        raise NotImplementedError("Hãy tự cài đặt hàm generate tại đây")

    # Lan truyền xuôi Discriminator ước lượng xác suất D(x) in (0, 1) rằng x đến từ phân phối dữ liệu thật.
    def discriminate(self, x):
        # Hướng dẫn:
        # 1. Đưa x qua mạng MLP của Discriminator kết thúc bằng Sigmoid trả về xác suất thật.
        raise NotImplementedError("Hãy tự cài đặt hàm discriminate tại đây")

    # Huấn luyện luân phiên: cực đại hóa mục tiêu của D rồi tối ưu G theo Non-Saturating Loss -log D(G(z)).
    def fit(self, X_real, epochs=200, batch_size=32):
        # Hướng dẫn:
        # 1. Khởi tạo trọng số cho Generator và Discriminator.
        # 2. Mỗi vòng lặp:
        #    a. Lặp self.d_steps lần: lấy batch thật x_real và sinh z -> x_fake;
        #       tính BCE loss cho D (nhãn 1 cho thật, 0 cho giả), lan truyền ngược và CHỈ cập nhật D_params_.
        #    b. Giữ cố định D: rút z mới, tính non-saturating loss L_G = -mean(log(D(G(z)) + 1e-8)),
        #       lan truyền gradient qua D về G và CHỈ cập nhật G_params_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    print(GenerativeAdversarialNetwork())

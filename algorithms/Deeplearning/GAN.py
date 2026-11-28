import numpy as np

# Mạng sinh đối kháng GAN tối ưu hóa trò chơi Minimax giữa bộ sinh Generator và bộ phân biệt Discriminator.
class GenerativeAdversarialNetwork:
    # Khởi tạo mô hình mạng sinh generator, mạng phân biệt discriminator và learning rate.
    def __init__(self, generator, discriminator, lr=0.0002):
        self.generator = generator
        self.discriminator = discriminator
        self.lr = lr

    # Huấn luyện đồng thời Generator và Discriminator bằng chiến lược cập nhật xen kẽ.
    def train(self, X_real, latent_dim=100, epochs=1000, batch_size=64):
        # Hướng dẫn:
        # 1. Trong từng bước huấn luyện:
        #    a. Huấn luyện Discriminator: tối đa hóa log D(x_real) + log(1 - D(G(z_noise))).
        #    b. Huấn luyện Generator: tối đa hóa log D(G(z_noise)) (hoặc tối thiểu hóa log(1 - D(G(z)))).
        # 2. Ghi lại giá trị mất mát của cả 2 mô hình.
        raise NotImplementedError("Hãy tự cài đặt hàm train tại đây")

    # Sinh các mẫu giả lập mới từ phân phối nhiễu chuẩn trong không gian tiềm ẩn.
    def generate(self, n_samples, latent_dim=100):
        # Hướng dẫn:
        # 1. Lấy mẫu nhiễu z ~ Normal(0, 1) kích thước (n_samples, latent_dim).
        # 2. Đưa qua self.generator để tạo dữ liệu tổng hợp.
        # 3. Trả về các mẫu đã sinh.
        raise NotImplementedError("Hãy tự cài đặt hàm generate tại đây")


if __name__ == "__main__":
    gan = GenerativeAdversarialNetwork(None, None)
    print('GenerativeAdversarialNetwork initialized successfully.')

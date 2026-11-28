import numpy as np

# Biến đổi dữ liệu dương về phân phối tiệm cận phân phối chuẩn bằng Box-Cox Transform.
class BoxCoxTransformer:
    # Khởi tạo bộ biến đổi Box-Cox.
    def __init__(self):
        self.lambda_ = None

    # Tìm giá trị tham số lambda tối ưu tối đa hóa hàm Log-Likelihood.
    def fit(self, x):
        # Hướng dẫn:
        # 1. Đảm bảo toàn bộ giá trị trong x > 0.
        # 2. Thiết lập hàm Log-Likelihood phụ thuộc vào tham số lambda.
        # 3. Tìm giá trị lambda tối ưu bằng phương pháp tối ưu hóa 1 chiều.
        # 4. Lưu lambda vào self.lambda_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Biến đổi x theo lambda đã tìm: y = (x^lambda - 1) / lambda (hoặc log(x) nếu lambda = 0).
    def transform(self, x):
        # Hướng dẫn:
        # 1. Nếu self.lambda_ == 0: trả về np.log(x).
        # 2. Ngược lại: trả về (x ** self.lambda_ - 1.0) / self.lambda_.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Chuyển đổi ngược từ dữ liệu đã biến đổi về thang đo ban đầu.
    def inverse_transform(self, y):
        # Hướng dẫn:
        # 1. Nếu self.lambda_ == 0: trả về np.exp(y).
        # 2. Ngược lại: trả về (y * self.lambda_ + 1.0) ** (1.0 / self.lambda_).
        raise NotImplementedError("Hãy tự cài đặt hàm inverse_transform tại đây")


if __name__ == "__main__":
    bc = BoxCoxTransformer()
    print('BoxCoxTransformer initialized successfully.')

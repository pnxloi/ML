import numpy as np

# Mô hình bao elip phát hiện ngoại lệ giả định dữ liệu phân bố theo hình elip chuẩn nhiều chiều.
class EllipticEnvelope:
    # Khởi tạo tỷ lệ ngoại lệ contamination.
    def __init__(self, contamination=0.1):
        self.contamination = contamination
        self.mean_ = None
        self.precision_ = None
        self.threshold_ = 0.0

    # Ước lượng tâm phân phối và ma trận độ chính xác (Precision = Cov^(-1)) của khối elip.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Sử dụng ước lượng hiệp phương sai bền vững (hoặc mẫu sạch) để tính mean_ và cov_.
        # 2. Tính ma trận nghịch đảo precision_ = inv(cov_).
        # 3. Tính khoảng cách Mahalanobis bình phương cho các mẫu huấn luyện.
        # 4. Xác định ngưỡng cắt threshold_ tương ứng với phân vị (1 - contamination).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Phát hiện mẫu nằm ngoài bao elip: trả về 1 nếu khoảng cách <= ngưỡng, ngược lại -1.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách Mahalanobis cho từng mẫu trong X.
        # 2. So sánh với self.threshold_ và trả về mảng nhãn {1, -1}.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    ee = EllipticEnvelope()
    print('EllipticEnvelope initialized successfully.')

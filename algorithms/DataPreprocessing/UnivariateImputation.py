import numpy as np

# Điền giá trị bị khuyết trên từng biến độc lập (Mean, Median, Mode).
class UnivariateImputer:
    # Khởi tạo chiến lược điền giá trị khuyết (mean, median, mode).
    def __init__(self, strategy='mean'):
        self.strategy = strategy
        self.statistics_ = {}

    # Tính toán giá trị đại diện (mean/median/mode) cho từng cột từ X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Kiểm tra định dạng X và chuyển đổi sang numpy array nếu cần.
        # 2. Duyệt qua từng cột, loại bỏ giá trị NaN.
        # 3. Tính thống kê tương ứng theo self.strategy và lưu vào self.statistics_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Điền các giá trị thiếu trong X bằng giá trị thống kê đã học.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Tạo bản sao của X để tránh thay đổi dữ liệu gốc.
        # 2. Duyệt qua từng cột, thay thế vị trí np.isnan bằng self.statistics_[col].
        # 3. Trả về ma trận X đã được làm sạch.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Thực hiện fit sau đó transform trên cùng tập dữ liệu X.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Gọi self.fit(X).
        # 2. Trả về kết quả của self.transform(X).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


if __name__ == "__main__":
    imputer = UnivariateImputer(strategy='mean')
    print('UnivariateImputer initialized successfully.')

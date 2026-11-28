import numpy as np

# Loại bỏ các cặp mẫu Tomek Links nằm gần biên phân tách giữa hai lớp.
class TomekLinks:
    # Khởi tạo phương pháp loại bỏ cặp liên kết Tomek Links.
    def __init__(self):
        pass

    # Tìm và loại bỏ các mẫu thuộc Tomek links để làm rõ biên phân lớp.
    def fit_resample(self, X, y):
        # Hướng dẫn:
        # 1. Tính ma trận khoảng cách giữa tất cả các cặp điểm khác nhãn.
        # 2. Xác định các cặp điểm (x_i, x_j) là láng giềng gần nhất của nhau nhưng khác nhãn (Tomek link).
        # 3. Loại bỏ mẫu thuộc lớp đa số (hoặc cả hai mẫu) trong cặp Tomek link.
        # 4. Trả về X_resampled và y_resampled đã làm sạch biên.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_resample tại đây")


if __name__ == "__main__":
    tomek = TomekLinks()
    print('TomekLinks initialized successfully.')

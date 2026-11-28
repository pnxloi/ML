import numpy as np

# Hồi quy phi tham số cục bộ có trọng số (Locally Weighted Scatterplot Smoothing).
class LOWESS:
    # Khởi tạo tỷ lệ mẫu láng giềng cục bộ frac và số vòng lặp tinh chỉnh trọng số iters.
    def __init__(self, frac=0.66, iters=3):
        self.frac = frac
        self.iters = iters

    # Ước lượng đường cong hồi quy mượt mà tại từng điểm quan sát.
    def fit_predict(self, x, y):
        # Hướng dẫn:
        # 1. Sắp xếp dữ liệu theo x.
        # 2. Với mỗi điểm x_i, xác định khoảng cách tới láng giềng xa nhất trong phạm vi frac * n.
        # 3. Tính trọng số Tricube cho từng điểm lân cận.
        # 4. Giải bài toán bình phương tối thiểu có trọng số (WLS) để tìm giá trị dự đoán cục bộ.
        # 5. Lặp lại qua các bước robust iterations để giảm ảnh hưởng của điểm ngoại lệ.
        # 6. Trả về mảng giá trị khớp y_smooth.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    lowess = LOWESS()
    print('LOWESS initialized successfully.')

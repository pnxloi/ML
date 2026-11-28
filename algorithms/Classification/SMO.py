import numpy as np

# Thuật toán SMO giải bài toán đối ngẫu bậc hai (Dual SVM) bằng cách tối ưu hóa từng cặp nhân tử Lagrange.
class SequentialMinimalOptimization:
    # Khởi tạo hệ số phạt vi phạm C, ngưỡng sai số tol và số lượt duyệt không đổi tối đa.
    def __init__(self, C=1.0, tol=1e-3, max_passes=5):
        self.C = C
        self.tol = tol
        self.max_passes = max_passes
        self.alphas = None
        self.b = 0.0

    # Thực hiện vòng lặp SMO tối ưu hóa lần lượt từng cặp alpha_i, alpha_j.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo mảng alphas = zeros(n_samples), b = 0, passes = 0.
        # 2. Vòng lặp chính khi passes < max_passes:
        #    Duyệt qua các cặp (i, j) vi phạm điều kiện KKT.
        #    Tính chặn dưới L và chặn trên H cho alpha_j.
        #    Cập nhật giá trị giải tích của alpha_j và suy ra alpha_i.
        #    Cập nhật ngưỡng bias b.
        # 3. Xác định các Support Vectors và lưu alphas, b.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn dựa trên các vector hỗ trợ và trọng số alpha tương ứng.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính tích vô hướng hoặc hàm nhân Kernel giữa X và các Support Vectors.
        # 2. Nhân với nhãn y và alpha của Support Vectors, cộng bias b.
        # 3. Trả về dấu của kết quả.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    smo = SequentialMinimalOptimization(C=1.0)
    print('SequentialMinimalOptimization initialized successfully.')

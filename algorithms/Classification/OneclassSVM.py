import numpy as np

# Thuật toán One-Class SVM phân tách dữ liệu khỏi gốc tọa độ để phát hiện bất thường.
class OneClassSVM:
    # Khởi tạo tham số kiểm soát tỷ lệ ngoại lệ nu và tham số kernel.
    def __init__(self, kernel='rbf', nu=0.1, gamma=0.1):
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma
        self.support_vectors_ = None
        self.rho_ = 0.0

    # Giải bài toán tối ưu đối ngẫu tìm siêu phẳng phân cách dữ liệu khỏi gốc tọa độ với khoảng cách lớn nhất.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Xây dựng ma trận kernel K giữa các mẫu trong X.
        # 2. Giải bài toán quy hoạch toàn phương với ràng buộc 0 <= alpha_i <= 1 / (nu * n) và sum(alpha_i) = 1.
        # 3. Lưu trữ các support vectors và tính giá trị ngưỡng dịch chuyển rho_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Phát hiện mẫu ngoại lệ: trả về +1 cho mẫu bình thường và -1 cho mẫu bất thường.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách có dấu f(x) = sum(alpha_i * K(x_i, x)) - rho_.
        # 2. Trả về np.sign(f(x)).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    oc_svm = OneClassSVM(nu=0.05)
    print('OneClassSVM initialized successfully.')

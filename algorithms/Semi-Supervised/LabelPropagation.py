import numpy as np

# Thuật toán lan truyền nhãn (Label Propagation) trên đồ thị tương đồng dựa trên ma trận chuyển đổi Markov.
class LabelPropagation:
    # Khởi tạo loại hàm nhân kernel, tham số gamma, số bước lặp và ngưỡng hội tụ.
    def __init__(self, kernel='rbf', gamma=20.0, max_iter=1000, tol=1e-3):
        self.kernel = kernel
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol
        self.label_distributions_ = None

    # Xây dựng ma trận chuyển vị xác suất T và lan truyền phân phối nhãn Y = T * Y, kẹp nhãn gốc cố định.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Xây dựng ma trận tương đồng đồ thị W (RBF hoặc KNN).
        # 2. Chuẩn hóa ma trận xác suất chuyển T_ij = W_ij / sum(W_i).
        # 3. Khởi tạo ma trận phân phối nhãn Y (các mẫu chưa gán nhãn được đánh dấu -1).
        # 4. Lặp qua các bước:
        #    a. Y_new = T @ Y.
        #    b. Kẹp lại các hàng tương ứng với dữ liệu đã gán nhãn về nhãn ban đầu (Clamping).
        #    c. Kiểm tra hội tụ ||Y_new - Y|| < tol.
        # 5. Lưu phân phối nhãn cuối cùng vào label_distributions_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán nhãn bằng lớp có xác suất phân phối lớn nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Lấy argmax trên từng hàng của label_distributions_.
        # 2. Trả về mảng nhãn dự đoán.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    lp = LabelPropagation()
    print('LabelPropagation initialized successfully.')

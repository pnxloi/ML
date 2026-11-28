import numpy as np

# Thuật toán tối ưu hóa Gradient Descent cơ bản trên toàn bộ tập dữ liệu (Batch).
class BatchGradientDescent:
    # Khởi tạo tốc độ học, số bước lặp tối đa và ngưỡng hội tụ sai số.
    def __init__(self, learning_rate=0.01, n_iters=1000, tol=1e-6):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol
        self.loss_history_ = []

    # Tìm bộ tham số cực tiểu hóa hàm mục tiêu bằng phương pháp Gradient Descent.
    def optimize(self, cost_func, grad_func, init_params):
        # Hướng dẫn:
        # 1. Khởi tạo tham số params = init_params.
        # 2. Vòng lặp i từ 0 đến n_iters:
        #    a. Tính gradient = grad_func(params).
        #    b. Cập nhật params = params - self.learning_rate * gradient.
        #    c. Ghi lại cost_func(params) vào loss_history_.
        #    d. Dừng sớm nếu ||gradient|| < self.tol.
        # 3. Trả về bộ tham số tối ưu params.
        raise NotImplementedError("Hãy tự cài đặt hàm optimize tại đây")


if __name__ == "__main__":
    opt = BatchGradientDescent(learning_rate=0.05)
    print('BatchGradientDescent initialized successfully.')

import numpy as np

# Thuật toán tối ưu hóa bậc hai Newton-Raphson sử dụng ma trận đạo hàm bậc hai Hessian.
class NewtonRaphson:
    # Khởi tạo số lần lặp tối đa và sai số hội tụ.
    def __init__(self, max_iters=100, tol=1e-6):
        self.max_iters = max_iters
        self.tol = tol

    # Tìm nghiệm tối ưu bằng công thức cập nhật Newton: theta = theta - H^(-1) * g.
    def optimize(self, grad_func, hessian_func, init_params):
        # Hướng dẫn:
        # 1. Khởi tạo params = init_params.
        # 2. Lặp qua các bước:
        #    a. Tính vector gradient g = grad_func(params).
        #    b. Tính ma trận Hessian H = hessian_func(params).
        #    c. Giải hệ phương trình tuyến tính H * delta = g để tìm bước nhảy delta.
        #    d. Cập nhật params = params - delta.
        #    e. Dừng nếu chuẩn ||delta|| < tol.
        # 3. Trả về params tối ưu.
        raise NotImplementedError("Hãy tự cài đặt hàm optimize tại đây")


if __name__ == "__main__":
    newton = NewtonRaphson()
    print('NewtonRaphson initialized successfully.')

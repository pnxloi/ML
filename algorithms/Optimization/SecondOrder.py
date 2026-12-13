import numpy as np


# Phương pháp Newton-Raphson bậc 2 dùng ma trận Hessian và tìm kiếm bước học Armijo (Backtracking).
class NewtonRaphson:
    # Khởi tạo số vòng lặp tối đa, ngưỡng hội tụ và hệ số damping giữ Hessian xác định dương.
    def __init__(self, max_iters=100, tol=1e-6, damping=1e-6):
        self.max_iters = max_iters
        self.tol = tol
        self.damping = damping
        self.loss_history_ = []

    # Tìm bước học alpha thỏa điều kiện giảm đủ Armijo dọc hướng Newton d.
    def _backtracking_line_search(self, theta, d, g, loss_fn, c1=1e-4, rho=0.5):
        # Hướng dẫn:
        # 1. Bắt đầu từ alpha = 1.0, tính f0 = loss_fn(theta) và slope = np.dot(g, d).
        # 2. Khi loss_fn(theta + alpha * d) > f0 + c1 * alpha * slope: giảm alpha *= rho.
        # 3. Trả về alpha.
        raise NotImplementedError("Hãy tự cài đặt hàm _backtracking_line_search tại đây")

    # Tối ưu hóa hàm mục tiêu bằng hướng Newton giải hệ tuyến tính (H + damping*I) d = -g.
    def minimize(self, theta_init, loss_fn, grad_fn, hess_fn):
        # Hướng dẫn:
        # 1. Lặp tới max_iters: tính g = grad_fn(theta) và H = hess_fn(theta).
        # 2. Kiểm tra điều kiện dừng ||g||_2 < self.tol.
        # 3. Giải hệ (H + self.damping * I) d = -g bằng np.linalg.solve (KHÔNG nghịch đảo H trực tiếp).
        # 4. Tìm alpha bằng backtracking line search, cập nhật theta += alpha * d và trả về theta.
        raise NotImplementedError("Hãy tự cài đặt hàm minimize tại đây")


# Phương pháp Quasi-Newton BFGS cập nhật xấp xỉ nghịch đảo Hessian H_k có bậc 2 (rank-2 update).
class BFGSOptimizer:
    # Khởi tạo số vòng lặp tối đa và ngưỡng hội tụ theo chuẩn gradient.
    def __init__(self, max_iters=200, tol=1e-6):
        self.max_iters = max_iters
        self.tol = tol
        self.loss_history_ = []

    # Tối ưu hóa không cần tính ma trận Hessian tường minh bằng cập nhật nghịch đảo BFGS.
    def minimize(self, theta_init, loss_fn, grad_fn):
        # Hướng dẫn:
        # 1. Khởi tạo H = np.eye(d) và g = grad_fn(theta).
        # 2. Mỗi bước: tính hướng p = -H @ g, tìm bước alpha thỏa điều kiện Wolfe/Armijo.
        # 3. Tính s = theta_new - theta và y = g_new - g; kiểm tra điều kiện độ cong s^T y > 1e-10.
        # 4. Cập nhật H = (I - rho * s y^T) H (I - rho * y s^T) + rho * s s^T với rho = 1 / (y^T s).
        # 5. Dừng khi ||g_new||_2 < self.tol và trả về theta.
        raise NotImplementedError("Hãy tự cài đặt hàm minimize tại đây")


# Phương pháp L-BFGS (Limited-memory BFGS) chỉ lưu m cặp (s_i, y_i) gần nhất với thuật toán Two-Loop Recursion.
class LBFGSOptimizer:
    # Khởi tạo kích thước bộ nhớ lịch sử m, số vòng lặp tối đa và ngưỡng dừng.
    def __init__(self, m=10, max_iters=200, tol=1e-6):
        self.m = m
        self.max_iters = max_iters
        self.tol = tol

    # Tính hướng tìm kiếm -H_k g_k trong O(m*d) mà không tạo ma trận H_k kích thước d x d.
    def _two_loop_recursion(self, g, s_list, y_list):
        # Hướng dẫn:
        # 1. Vòng lặp ngược i = k-1 .. k-m: tính alpha_i = rho_i * (s_i^T q) và q -= alpha_i * y_i.
        # 2. Khởi tạo r = gamma_k * q với gamma_k = (s_{-1}^T y_{-1}) / (y_{-1}^T y_{-1}).
        # 3. Vòng lặp xuôi i = k-m .. k-1: beta = rho_i * (y_i^T r), r += s_i * (alpha_i - beta).
        # 4. Trả về hướng đi xuống -r.
        raise NotImplementedError("Hãy tự cài đặt hàm _two_loop_recursion tại đây")

    # Tối ưu hóa bài toán nhiều chiều bằng L-BFGS với hàng đợi trượt độ dài m.
    def minimize(self, theta_init, loss_fn, grad_fn):
        # Hướng dẫn:
        # 1. Duy trì danh sách s_list, y_list tối đa self.m phần tử gần nhất.
        # 2. Mỗi vòng gọi _two_loop_recursion lấy hướng p, tìm bước alpha bằng line search.
        # 3. Cập nhật theta, lưu cặp (s, y) nếu s^T y > 1e-10 (xóa cặp cũ nhất nếu vượt m).
        # 4. Trả về theta khi ||g||_2 < self.tol.
        raise NotImplementedError("Hãy tự cài đặt hàm minimize tại đây")


if __name__ == "__main__":
    print(NewtonRaphson(), BFGSOptimizer(), LBFGSOptimizer())

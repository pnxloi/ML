import numpy as np


# Tìm bước học alpha thỏa điều kiện giảm đủ Armijo dọc hướng đi xuống d.
def _backtracking_line_search(theta, d, g, loss_fn, c1=1e-4, rho=0.5, max_steps=30):
    alpha = 1.0
    f0 = float(loss_fn(theta))
    slope = float(np.dot(g, d))
    if slope >= 0:
        return 1e-3
    for _ in range(max_steps):
        if float(loss_fn(theta + alpha * d)) <= f0 + c1 * alpha * slope:
            return alpha
        alpha *= rho
    return alpha


# Phương pháp Newton-Raphson bậc 2 giải hệ tuyến tính Hessian có damping và line search Armijo.
class NewtonRaphson:
    # Khởi tạo số vòng lặp tối đa, ngưỡng hội tụ và hệ số damping giữ Hessian xác định dương.
    def __init__(self, max_iters=100, tol=1e-6, damping=1e-6):
        self.max_iters = max_iters
        self.tol = tol
        self.damping = damping
        self.loss_history_ = []

    # Cực tiểu hóa hàm mục tiêu dùng gradient và ma trận Hessian giải tích.
    def minimize(self, theta_init, loss_fn, grad_fn, hess_fn):
        theta = np.array(theta_init, dtype=float, copy=True)
        self.loss_history_ = []
        d = theta.shape[0]
        for _ in range(self.max_iters):
            self.loss_history_.append(float(loss_fn(theta)))
            g = np.asarray(grad_fn(theta), dtype=float)
            if np.linalg.norm(g) < self.tol:
                break
            H = np.asarray(hess_fn(theta), dtype=float)
            direction = np.linalg.solve(H + self.damping * np.eye(d), -g)
            alpha = _backtracking_line_search(theta, direction, g, loss_fn)
            theta = theta + alpha * direction
        return theta


# Phương pháp Quasi-Newton BFGS cập nhật xấp xỉ nghịch đảo Hessian hạng 2 không cần tính Hessian.
class BFGSOptimizer:
    # Khởi tạo số vòng lặp tối đa và ngưỡng dừng theo chuẩn gradient.
    def __init__(self, max_iters=200, tol=1e-6):
        self.max_iters = max_iters
        self.tol = tol
        self.loss_history_ = []

    # Cực tiểu hóa hàm mục tiêu bằng cập nhật nghịch đảo BFGS.
    def minimize(self, theta_init, loss_fn, grad_fn):
        theta = np.array(theta_init, dtype=float, copy=True)
        d = theta.shape[0]
        H = np.eye(d)
        g = np.asarray(grad_fn(theta), dtype=float)
        self.loss_history_ = []
        for _ in range(self.max_iters):
            self.loss_history_.append(float(loss_fn(theta)))
            if np.linalg.norm(g) < self.tol:
                break
            p = -H @ g
            alpha = _backtracking_line_search(theta, p, g, loss_fn)
            theta_next = theta + alpha * p
            g_next = np.asarray(grad_fn(theta_next), dtype=float)
            s = theta_next - theta
            y = g_next - g
            sy = float(np.dot(s, y))
            if sy > 1e-10:
                rho = 1.0 / sy
                I = np.eye(d)
                V = I - rho * np.outer(s, y)
                H = V @ H @ V.T + rho * np.outer(s, s)
            theta, g = theta_next, g_next
        return theta


# Phương pháp L-BFGS dùng bộ nhớ trượt m cặp (s, y) và đệ quy hai vòng O(m*d).
class LBFGSOptimizer:
    # Khởi tạo kích thước lịch sử m, số vòng lặp tối đa và ngưỡng hội tụ.
    def __init__(self, m=10, max_iters=200, tol=1e-6):
        self.m = m
        self.max_iters = max_iters
        self.tol = tol
        self.loss_history_ = []

    # Tính hướng tìm kiếm -H_k g_k trong O(m*d) bằng Two-Loop Recursion.
    @staticmethod
    def _two_loop_recursion(g, s_list, y_list):
        q = g.copy()
        alphas = []
        rhos = []
        for s, y in zip(reversed(s_list), reversed(y_list)):
            rho = 1.0 / float(np.dot(y, s))
            a = rho * float(np.dot(s, q))
            q = q - a * y
            alphas.append(a)
            rhos.append(rho)
        if s_list:
            gamma = float(np.dot(s_list[-1], y_list[-1])) / (float(np.dot(y_list[-1], y_list[-1])) + 1e-12)
        else:
            gamma = 1.0
        r = gamma * q
        for s, y, a, rho in zip(s_list, y_list, reversed(alphas), reversed(rhos)):
            b = rho * float(np.dot(y, r))
            r = r + s * (a - b)
        return -r

    # Cực tiểu hóa hàm mục tiêu nhiều chiều bằng L-BFGS.
    def minimize(self, theta_init, loss_fn, grad_fn):
        theta = np.array(theta_init, dtype=float, copy=True)
        g = np.asarray(grad_fn(theta), dtype=float)
        s_list, y_list = [], []
        self.loss_history_ = []
        for _ in range(self.max_iters):
            self.loss_history_.append(float(loss_fn(theta)))
            if np.linalg.norm(g) < self.tol:
                break
            p = self._two_loop_recursion(g, s_list, y_list)
            alpha = _backtracking_line_search(theta, p, g, loss_fn)
            theta_next = theta + alpha * p
            g_next = np.asarray(grad_fn(theta_next), dtype=float)
            s, y = theta_next - theta, g_next - g
            if float(np.dot(s, y)) > 1e-10:
                s_list.append(s)
                y_list.append(y)
                if len(s_list) > self.m:
                    s_list.pop(0)
                    y_list.pop(0)
            theta, g = theta_next, g_next
        return theta


if __name__ == "__main__":
    f = lambda x: float((x[0] - 1.0) ** 2 + 10.0 * (x[1] + 2.0) ** 2)
    g = lambda x: np.array([2.0 * (x[0] - 1.0), 20.0 * (x[1] + 2.0)])
    H = lambda x: np.array([[2.0, 0.0], [0.0, 20.0]])
    print("Newton:", np.round(NewtonRaphson().minimize([5.0, 5.0], f, g, H), 5))
    print("BFGS:", np.round(BFGSOptimizer().minimize([5.0, 5.0], f, g), 5))
    print("L-BFGS:", np.round(LBFGSOptimizer().minimize([5.0, 5.0], f, g), 5))

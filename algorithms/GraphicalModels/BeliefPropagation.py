import numpy as np


# Đồ thị nhân tử hai phía (Factor Graph) kết nối nút biến và nút hàm nhân tử phi_a(x_a).
class FactorGraph:
    # Khởi tạo tập nút biến (kèm số trạng thái) và tập nút nhân tử (kèm bảng giá trị không âm).
    def __init__(self):
        self.variables_ = {}
        self.factors_ = {}
        self.var_to_factors_ = {}
        self.factor_to_vars_ = {}

    # Đăng ký nút biến và số trạng thái rời rạc của biến đó.
    def add_variable(self, var_name, cardinality):
        # Hướng dẫn:
        # 1. Lưu kích thước miền giá trị vào self.variables_[var_name] và khởi tạo danh sách kề rỗng.
        raise NotImplementedError("Hãy tự cài đặt hàm add_variable tại đây")

    # Đăng ký nút nhân tử kết nối với danh sách biến và mảng tiềm năng potential.
    def add_factor(self, factor_name, scope_vars, potential):
        # Hướng dẫn:
        # 1. Kiểm tra shape của potential khớp với cardinality của các biến trong scope_vars.
        # 2. Lưu bảng potential và cập nhật hai ánh xạ kề self.factor_to_vars_, self.var_to_factors_.
        raise NotImplementedError("Hãy tự cài đặt hàm add_factor tại đây")


# Thuật toán truyền thông điệp Sum-Product Belief Propagation (chính xác trên cây, xấp xỉ Loopy BP trên đồ thị có chu trình).
class BeliefPropagation:
    # Khởi tạo đồ thị nhân tử, số vòng lặp tối đa, hệ số giảm chấn damping và ngưỡng hội tụ.
    def __init__(self, factor_graph, max_iters=50, damping=0.5, tol=1e-6):
        self.fg = factor_graph
        self.max_iters = max_iters
        self.damping = damping
        self.tol = tol
        self.msg_v2f_ = {}
        self.msg_f2v_ = {}

    # Tính thông điệp từ biến i tới nhân tử a: tích mọi thông điệp từ nhân tử láng giềng b != a tới i.
    def _update_var_to_factor(self, var, factor):
        # Hướng dẫn:
        # 1. Nhân từng phần tử tất cả thông điệp self.msg_f2v_[(b, var)] với b != factor.
        # 2. Chuẩn hóa vector thông điệp tổng bằng 1 (hoặc làm trong log-space tránh underflow).
        raise NotImplementedError("Hãy tự cài đặt hàm _update_var_to_factor tại đây")

    # Tính thông điệp từ nhân tử a tới biến i: cộng biên trên toàn bộ biến láng giềng j != i.
    def _update_factor_to_var(self, factor, var):
        # Hướng dẫn:
        # 1. Lấy bảng potential phi_a và nhân phát sóng (broadcast) với các thông điệp msg_v2f[(j, factor)] (j != var).
        # 2. Cộng (sum-product) hoặc lấy max (max-product) trên tất cả các trục khác trục của var, sau đó chuẩn hóa.
        raise NotImplementedError("Hãy tự cài đặt hàm _update_factor_to_var tại đây")

    # Chạy truyền thông điệp tới khi hội tụ và tính phân phối biên (beliefs) cho mọi biến.
    def run(self):
        # Hướng dẫn:
        # 1. Khởi tạo tất cả thông điệp dạng phân phối đều (uniform).
        # 2. Lặp tối đa self.max_iters: cập nhật msg_v2f và msg_f2v kèm damping (1-d)*new + d*old cho Loopy BP.
        # 3. Khi thay đổi cực đại < self.tol, tính belief b_i(x_i) tỷ lệ với tích mọi msg_f2v[(a, i)] và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm run tại đây")


if __name__ == "__main__":
    fg = FactorGraph()
    print(fg, BeliefPropagation(fg))

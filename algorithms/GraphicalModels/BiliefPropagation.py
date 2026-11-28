import numpy as np

# Thuật toán truyền thông điệp Sum-Product (Belief Propagation) tính xác suất biên trên đồ thị xác suất.
class BeliefPropagation:
    # Khởi tạo danh sách các nhân tử (factors) trên đồ thị.
    def __init__(self, factors=None):
        self.factors = factors or []
        self.messages = {}

    # Truyền thông điệp qua lại giữa các nút biến và nút nhân tử.
    def propagate(self, max_iters=50, tol=1e-5):
        # Hướng dẫn:
        # 1. Khởi tạo tất cả thông điệp bằng 1 (hoặc phân phối đều).
        # 2. Cập nhật thông điệp từ nút biến sang nút nhân tử: mu_x->f(x) = prod_{g in ne(x) \ f} mu_g->x(x).
        # 3. Cập nhật thông điệp từ nút nhân tử sang nút biến: mu_f->x(x) = sum_{y in ne(f) \ x} f(x, y) * prod mu_y->f(y).
        # 4. Lặp lại cho đến khi thông điệp hội tụ dưới ngưỡng tol.
        raise NotImplementedError("Hãy tự cài đặt hàm propagate tại đây")

    # Tính phân phối xác suất biên cho biến chỉ định sau khi lan truyền niềm tin.
    def marginal(self, variable):
        # Hướng dẫn:
        # 1. Nhân tất cả các thông điệp truyền đến nút variable từ các nhân tử lân cận.
        # 2. Chuẩn hóa để tổng xác suất bằng 1.
        # 3. Trả về xác suất biên.
        raise NotImplementedError("Hãy tự cài đặt hàm marginal tại đây")


if __name__ == "__main__":
    bp = BeliefPropagation()
    print('BeliefPropagation initialized successfully.')

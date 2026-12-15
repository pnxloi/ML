import numpy as np


# Đồ thị nhân tử hai phía (Factor Graph) kết nối biến rời rạc và hàm nhân tử không âm.
class FactorGraph:
    # Khởi tạo tập biến, tập nhân tử và ánh xạ kề hai chiều.
    def __init__(self):
        self.variables_ = {}
        self.factors_ = {}
        self.var_to_factors_ = {}
        self.factor_to_vars_ = {}

    # Đăng ký biến rời rạc với số trạng thái cardinality.
    def add_variable(self, name, cardinality):
        self.variables_[name] = int(cardinality)
        self.var_to_factors_.setdefault(name, [])
        return self

    # Đăng ký nhân tử cùng danh sách biến phụ thuộc và bảng giá trị potential.
    def add_factor(self, name, scope_vars, potential):
        arr = np.asarray(potential, dtype=float)
        self.factors_[name] = arr
        self.factor_to_vars_[name] = list(scope_vars)
        for v in scope_vars:
            self.var_to_factors_[v].append(name)
        return self


# Thuật toán truyền thông điệp Sum-Product Belief Propagation (hỗ trợ damping cho Loopy BP).
class BeliefPropagation:
    # Khởi tạo đồ thị nhân tử, số vòng lặp tối đa, hệ số giảm chấn damping và ngưỡng hội tụ.
    def __init__(self, factor_graph, max_iters=50, damping=0.5, tol=1e-6):
        self.fg = factor_graph
        self.max_iters = max_iters
        self.damping = damping
        self.tol = tol

    # Chạy truyền thông điệp lặp tới khi hội tụ và trả về phân phối biên (beliefs) của từng biến.
    def run(self):
        msg_v2f = {}
        msg_f2v = {}
        for v, card in self.fg.variables_.items():
            for f in self.fg.var_to_factors_[v]:
                msg_v2f[(v, f)] = np.ones(card) / card
                msg_f2v[(f, v)] = np.ones(card) / card

        for _ in range(self.max_iters):
            max_diff = 0.0
            for v in self.fg.variables_:
                for f in self.fg.var_to_factors_[v]:
                    prod = np.ones(self.fg.variables_[v])
                    for other_f in self.fg.var_to_factors_[v]:
                        if other_f != f:
                            prod *= msg_f2v[(other_f, v)]
                    prod /= np.sum(prod) + 1e-15
                    new_m = (1.0 - self.damping) * prod + self.damping * msg_v2f[(v, f)]
                    max_diff = max(max_diff, float(np.max(np.abs(new_m - msg_v2f[(v, f)]))))
                    msg_v2f[(v, f)] = new_m

            for f, scope in self.fg.factor_to_vars_.items():
                pot = self.fg.factors_[f]
                for target_idx, target_v in enumerate(scope):
                    tensor = pot.copy()
                    for idx, other_v in enumerate(scope):
                        if idx == target_idx:
                            continue
                        shape = [1] * len(scope)
                        shape[idx] = self.fg.variables_[other_v]
                        tensor = tensor * msg_v2f[(other_v, f)].reshape(shape)
                    sum_axes = tuple(i for i in range(len(scope)) if i != target_idx)
                    marg = np.sum(tensor, axis=sum_axes) if sum_axes else tensor
                    marg /= np.sum(marg) + 1e-15
                    new_m = (1.0 - self.damping) * marg + self.damping * msg_f2v[(f, target_v)]
                    max_diff = max(max_diff, float(np.max(np.abs(new_m - msg_f2v[(f, target_v)]))))
                    msg_f2v[(f, target_v)] = new_m
            if max_diff < self.tol:
                break

        beliefs = {}
        for v, card in self.fg.variables_.items():
            b = np.ones(card)
            for f in self.fg.var_to_factors_[v]:
                b *= msg_f2v[(f, v)]
            beliefs[v] = b / (np.sum(b) + 1e-15)
        return beliefs


if __name__ == "__main__":
    fg = FactorGraph().add_variable("A", 2).add_variable("B", 2)
    fg.add_factor("fA", ["A"], [0.8, 0.2]).add_factor("fAB", ["A", "B"], [[0.9, 0.1], [0.2, 0.8]])
    beliefs = BeliefPropagation(fg).run()
    print("BP beliefs:", {k: np.round(v, 4).tolist() for k, v in beliefs.items()})

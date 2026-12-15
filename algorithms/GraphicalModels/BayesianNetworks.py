import numpy as np


# Mạng Bayes rời rạc biểu diễn đồ thị DAG với bảng CPT và suy luận chính xác bằng Variable Elimination.
class BayesianNetwork:
    # Khởi tạo cấu trúc đồ thị cha-con, kích thước trạng thái và từ điển bảng CPT.
    def __init__(self):
        self.parents_ = {}
        self.children_ = {}
        self.cpts_ = {}
        self.cards_ = {}

    # Thêm nút biến ngẫu nhiên cùng danh sách nút cha và mảng CPT P(node | parents).
    def add_node(self, node, parents=None, cpt=None):
        parents = list(parents) if parents else []
        arr = np.asarray(cpt, dtype=float)
        self.parents_[node] = parents
        self.children_.setdefault(node, [])
        for p in parents:
            self.children_.setdefault(p, []).append(node)
        self.cpts_[node] = arr
        self.cards_[node] = arr.shape[-1]
        return self

    # Nhân hai bảng factor (scope1, tbl1) và (scope2, tbl2) theo tên biến chung.
    @staticmethod
    def _multiply_factors(scope1, tbl1, scope2, tbl2):
        new_scope = list(scope1) + [v for v in scope2 if v not in scope1]
        pos = {v: i for i, v in enumerate(new_scope)}
        shape1 = [tbl1.shape[scope1.index(v)] if v in scope1 else 1 for v in new_scope]
        shape2 = [tbl2.shape[scope2.index(v)] if v in scope2 else 1 for v in new_scope]
        t1 = np.transpose(tbl1, [scope1.index(v) for v in new_scope if v in scope1]).reshape(shape1) if scope1 else tbl1
        t2 = np.transpose(tbl2, [scope2.index(v) for v in new_scope if v in scope2]).reshape(shape2) if scope2 else tbl2
        return new_scope, t1 * t2

    # Cộng biên (marginalize) để khử biến var ra khỏi một factor.
    @staticmethod
    def _sum_out(scope, tbl, var):
        axis = scope.index(var)
        new_scope = [v for v in scope if v != var]
        return new_scope, np.sum(tbl, axis=axis)

    # Suy luận chính xác phân phối hậu nghiệm P(query_vars | evidence) bằng Variable Elimination.
    def query(self, query_vars, evidence=None, elimination_order=None):
        evidence = evidence or {}
        query_vars = [query_vars] if isinstance(query_vars, str) else list(query_vars)
        factors = []
        for node, cpt in self.cpts_.items():
            scope = self.parents_[node] + [node]
            tbl = cpt
            for var, val in evidence.items():
                if var in scope:
                    ax = scope.index(var)
                    tbl = np.take(tbl, val, axis=ax)
                    scope = [v for v in scope if v != var]
            factors.append((scope, tbl))

        hidden = [v for v in (elimination_order or list(self.cpts_.keys())) if v not in query_vars and v not in evidence]
        for var in hidden:
            related = [f for f in factors if var in f[0]]
            others = [f for f in factors if var not in f[0]]
            if not related:
                continue
            sc, tb = related[0]
            for s2, t2 in related[1:]:
                sc, tb = self._multiply_factors(sc, tb, s2, t2)
            sc, tb = self._sum_out(sc, tb, var)
            factors = others + [(sc, tb)]

        sc, tb = factors[0]
        for s2, t2 in factors[1:]:
            sc, tb = self._multiply_factors(sc, tb, s2, t2)
        if sc != query_vars:
            tb = np.transpose(tb, [sc.index(v) for v in query_vars])
        return tb / (np.sum(tb) + 1e-15)


if __name__ == "__main__":
    bn = BayesianNetwork()
    bn.add_node("Rain", [], [0.8, 0.2])
    bn.add_node("Wet", ["Rain"], [[0.9, 0.1], [0.2, 0.8]])
    print("P(Rain | Wet=1):", np.round(bn.query("Rain", {"Wet": 1}), 4))

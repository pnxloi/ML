import math
import numpy as np


# Độ quan trọng đặc trưng hoán vị (PFI) đo mức giảm hiệu năng khi xáo trộn độc lập từng cột.
class PermutationFeatureImportance:
    # Khởi tạo mô hình đã khớp, hàm chấm điểm metric(y_true, y_pred), số lần lặp và seed.
    def __init__(self, model, metric, n_repeats=10, random_state=None):
        self.model = model
        self.metric = metric
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.importances_mean_ = None
        self.importances_std_ = None

    # Tính độ giảm điểm trung bình và độ lệch chuẩn cho từng đặc trưng trên tập validation (X, y).
    def compute(self, X, y):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        base_score = float(self.metric(y, self.model.predict(X)))
        d = X.shape[1]
        drops = np.zeros((d, self.n_repeats), dtype=float)
        for j in range(d):
            for r in range(self.n_repeats):
                X_perm = X.copy()
                X_perm[:, j] = rng.permutation(X_perm[:, j])
                drops[j, r] = base_score - float(self.metric(y, self.model.predict(X_perm)))
        self.importances_mean_ = np.mean(drops, axis=1)
        self.importances_std_ = np.std(drops, axis=1)
        return self.importances_mean_, self.importances_std_


# Bộ giải thích cục bộ bất khả tri mô hình LIME bằng hồi quy Ridge có trọng số lân cận.
class LIMEExplainer:
    # Khởi tạo hàm dự đoán predict_fn, độ rộng hạt nhân, số mẫu nhiễu, hệ số Ridge và seed.
    def __init__(self, predict_fn, kernel_width=0.75, n_samples=300, ridge_alpha=1.0, random_state=None):
        self.predict_fn = predict_fn
        self.kernel_width = kernel_width
        self.n_samples = n_samples
        self.ridge_alpha = ridge_alpha
        self.random_state = random_state

    # Sinh lân cận Gaussian quanh x và khớp mô hình đại diện tuyến tính có trọng số địa phương.
    def explain_instance(self, x, feature_std=None):
        x = np.asarray(x, dtype=float).ravel()
        d = x.shape[0]
        rng = np.random.default_rng(self.random_state)
        scale = np.ones(d) if feature_std is None else np.asarray(feature_std, dtype=float)
        Z = x + rng.normal(0.0, scale, size=(self.n_samples, d))
        y_bb = np.asarray(self.predict_fn(Z), dtype=float).ravel()
        dists_sq = np.sum(((Z - x) / (scale + 1e-12)) ** 2, axis=1)
        w = np.exp(-dists_sq / (self.kernel_width ** 2))
        X_b = np.hstack([np.ones((self.n_samples, 1)), Z - x])
        Xw = X_b * w[:, None]
        reg = self.ridge_alpha * np.eye(d + 1)
        reg[0, 0] = 0.0
        theta = np.linalg.solve(Xw.T @ X_b + reg, Xw.T @ y_bb)
        return float(theta[0]), theta[1:]


# Bộ giải thích KernelSHAP ước lượng giá trị Shapley thỏa mãn ràng buộc Efficiency bằng WLS có trọng số nhân Shapley.
class KernelSHAP:
    # Khởi tạo hàm dự đoán, tập dữ liệu nền background_X, số liên minh mẫu và seed.
    def __init__(self, predict_fn, background_X, n_coalitions=120, random_state=None):
        self.predict_fn = predict_fn
        self.background_X = np.asarray(background_X, dtype=float)
        self.n_coalitions = n_coalitions
        self.random_state = random_state

    # Tính trọng số nhân Shapley pi(z) = (M - 1) / (C(M, s) * s * (M - s)).
    @staticmethod
    def _shapley_weight(M, s):
        return (M - 1.0) / (math.comb(M, s) * s * (M - s))

    # Ước lượng đóng góp Shapley (phi_0, phi) thỏa mãn phi_0 + sum(phi) ≈ f(x).
    def explain_instance(self, x):
        x = np.asarray(x, dtype=float).ravel()
        M = x.shape[0]
        rng = np.random.default_rng(self.random_state)
        phi_0 = float(np.mean(self.predict_fn(self.background_X)))
        fx = float(np.asarray(self.predict_fn(x[None, :])).ravel()[0])

        Z_list, y_list, w_list = [], [], []
        for _ in range(self.n_coalitions):
            s = int(rng.integers(1, M))
            z = np.zeros(M, dtype=float)
            z[rng.choice(M, size=s, replace=False)] = 1.0
            synth = np.where(z[None, :] == 1.0, x[None, :], self.background_X)
            Z_list.append(z)
            y_list.append(float(np.mean(self.predict_fn(synth))) - phi_0)
            w_list.append(self._shapley_weight(M, s))

        Z = np.array(Z_list)
        y_val = np.array(y_list)
        w = np.array(w_list)
        # Thêm điểm ràng buộc Efficiency (liên minh toàn bộ z = 1) với trọng số lớn.
        Z_aug = np.vstack([Z, np.ones((1, M))])
        y_aug = np.append(y_val, fx - phi_0)
        w_aug = np.append(w, 1e6)
        Zw = Z_aug * w_aug[:, None]
        phi = np.linalg.solve(Zw.T @ Z_aug + 1e-6 * np.eye(M), Zw.T @ y_aug)
        return phi_0, phi


if __name__ == "__main__":
    from algorithms.Linear.LinearRegression import LinearRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1]
    lr = LinearRegression().fit(X, y)
    pfi, _ = PermutationFeatureImportance(lr, lambda yt, yp: -float(np.mean((yt - yp) ** 2)), 5, 0).compute(X, y)
    _, lime_w = LIMEExplainer(lr.predict, random_state=0).explain_instance(X[0])
    phi0, shap_v = KernelSHAP(lr.predict, X[:15], n_coalitions=80, random_state=0).explain_instance(X[0])
    print("PFI:", np.round(pfi, 2), "LIME:", np.round(lime_w, 2), "SHAP sum check:", round(phi0 + float(np.sum(shap_v)) - float(lr.predict(X[:1])[0]), 4))

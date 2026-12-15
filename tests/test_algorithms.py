import ast
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
THEORY_DIR = ROOT / "theory"
ALGO_DIR = ROOT / "algorithms"


# Kiểm tra đồng bộ 1-1 tên file giữa theory/ và algorithms/ trên toàn bộ 17 danh mục.
def test_exact_sync_with_theory():
    t_dirs = sorted([d.name for d in THEORY_DIR.iterdir() if d.is_dir()])
    a_dirs = sorted([d.name for d in ALGO_DIR.iterdir() if d.is_dir() and d.name != "__pycache__"])
    assert t_dirs == a_dirs, f"Thư mục không khớp: {t_dirs} vs {a_dirs}"

    total = 0
    for cat in t_dirs:
        t_names = sorted([p.stem for p in (THEORY_DIR / cat).glob("*.ipynb")])
        a_names = sorted([p.stem for p in (ALGO_DIR / cat).glob("*.py")])
        assert t_names == a_names, f"File không khớp trong {cat}: {t_names} vs {a_names}"
        total += len(a_names)
    assert total == 68, f"Kỳ vọng 68 module thuật toán, nhận được {total}"


# Kiểm tra cú pháp AST và không còn khung skeleton chưa cài đặt trong algorithms/.
def test_no_unimplemented_skeletons():
    for py_file in sorted(ALGO_DIR.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_file))
        assert "Hãy tự cài đặt" not in src, f"Còn khung chưa code tại {py_file}"


# Kiểm tra hành vi toán học cốt lõi của đại diện các nhóm thuật toán chính.
def test_core_algorithms_behavior():
    from algorithms.Linear.LinearRegression import LinearRegression, PolynomialRegression
    from algorithms.Linear.RegularizedRegression import RidgeRegression, LassoRegression, ElasticNet
    from algorithms.Linear.BayesianRegression import BayesianLinearRegression
    from algorithms.Linear.GeneralizedLinearModels import PoissonRegression, GammaRegression
    from algorithms.Classification.LogisticRegression import LogisticRegression
    from algorithms.Classification.SVM import SupportVectorMachine, SequentialMinimalOptimization
    from algorithms.DecisionTreeEnsemble.ModernGBDT import XGBoost, LightGBM, CatBoost
    from algorithms.GraphicalModels.BayesianNetworks import BayesianNetwork
    from algorithms.GraphicalModels.GaussianProcess import GaussianProcessRegressor
    from algorithms.Clustering.CentroidMedoidClustering import KMeans
    from algorithms.Clustering.GMM import GaussianMixtureModel
    from algorithms.DimensionalReductionAndManifold.PCA_and_SVD import PCA
    from algorithms.Deeplearning.FeedforwardAndBackprop import ActivationLayer, DenseLayer, MultilayerPerceptron
    from algorithms.ReinforcementLearning.DynamicProgrammingRL import PolicyIteration, ValueIteration
    from algorithms.ModelEvaluation.ModelInterpretability import KernelSHAP

    rng = np.random.default_rng(42)

    # Linear & Regularized & Bayesian & GLM
    X = rng.normal(size=(80, 3))
    y = 2.0 + 3.0 * X[:, 0] - 1.5 * X[:, 1] + 0.05 * rng.normal(size=80)
    assert np.mean((LinearRegression().fit(X, y).predict(X) - y) ** 2) < 0.02
    assert np.mean((PolynomialRegression(2).fit(X[:, :1], X[:, 0] ** 2).predict(X[:, :1]) - X[:, 0] ** 2) ** 2) < 1e-6
    for cls in (RidgeRegression, LassoRegression, ElasticNet):
        w = cls(alpha=0.5).fit(X, y).weights_
        assert abs(w[0] - 3.0) < 0.3 and abs(w[2]) < 0.2
    blr = BayesianLinearRegression(alpha=0.1, beta=100.0).fit(X, y)
    mean, std = blr.predict(X[:5], return_std=True)
    assert np.all(std > 0) and np.mean((mean - y[:5]) ** 2) < 0.05
    Xp = rng.uniform(0, 1, size=(60, 2))
    assert np.all(PoissonRegression(0.05, 500).fit(Xp, rng.poisson(2.0, 60)).predict(Xp) > 0)
    assert np.all(GammaRegression(0.05, 500).fit(Xp, rng.gamma(4.0, 1.0, 60)).predict(Xp) > 0)

    # Classification
    Xc = np.vstack([rng.normal(-2.5, 0.5, (25, 2)), rng.normal(2.5, 0.5, (25, 2))])
    yc = np.array([0] * 25 + [1] * 25)
    assert np.mean(LogisticRegression(lr=0.2).fit(Xc, yc).predict(Xc) == yc) == 1.0
    assert np.mean(SupportVectorMachine().fit(Xc, yc).predict(Xc) == yc) == 1.0
    assert np.mean(SequentialMinimalOptimization(C=1.0, random_state=0).fit(Xc, yc).predict(Xc) == yc) == 1.0

    # Modern GBDT
    Xg = rng.uniform(-2, 2, size=(50, 2))
    yg = np.sin(Xg[:, 0]) + 0.5 * Xg[:, 1]
    for cls in (XGBoost, LightGBM, CatBoost):
        assert np.mean((cls(n_estimators=20).fit(Xg, yg).predict(Xg) - yg) ** 2) < 0.15

    # PGM
    bn = BayesianNetwork().add_node("R", [], [0.8, 0.2]).add_node("W", ["R"], [[0.9, 0.1], [0.2, 0.8]])
    assert np.allclose(bn.query("R", {"W": 1}), [1.0 / 3.0, 2.0 / 3.0], atol=1e-6)
    gpr = GaussianProcessRegressor(length_scale=1.0, noise_var=1e-3).fit(Xg[:20, :1], np.sin(Xg[:20, 0]))
    assert np.mean((gpr.predict(Xg[:20, :1]) - np.sin(Xg[:20, 0])) ** 2) < 1e-3

    # Clustering & PCA
    assert np.unique(KMeans(2, random_state=0).fit_predict(Xc)).size == 2
    assert np.unique(GaussianMixtureModel(2, random_state=0).fit_predict(Xc)).size == 2
    Z = PCA(2).fit_transform(X)
    assert Z.shape == (80, 2)

    # Deep Learning (XOR)
    X_xor = rng.normal(size=(80, 2))
    y_xor = ((X_xor[:, 0] * X_xor[:, 1]) > 0).astype(int)
    mlp = MultilayerPerceptron([DenseLayer(2, 16, random_state=0), ActivationLayer("relu"), DenseLayer(16, 2, random_state=1)], lr=0.2)
    for _ in range(200):
        mlp.train_step(X_xor, y_xor)
    assert np.mean(mlp.predict(X_xor) == y_xor) > 0.9

    # RL (VI == PI)
    P = np.array([[[0.2, 0.8], [0.7, 0.3]], [[0.6, 0.4], [0.1, 0.9]]])
    R = np.array([[[0.0, 1.0], [0.5, 0.0]], [[0.0, 2.0], [1.0, 3.0]]])
    v1, p1 = ValueIteration(0.9).solve(P, R)
    v2, p2 = PolicyIteration(0.9).solve(P, R)
    assert np.allclose(v1, v2, atol=1e-5) and np.array_equal(p1, p2)

    # XAI (SHAP Efficiency axiom)
    lr = LinearRegression().fit(X, y)
    phi0, phi = KernelSHAP(lr.predict, X[:15], n_coalitions=80, random_state=0).explain_instance(X[0])
    assert abs(phi0 + float(np.sum(phi)) - float(lr.predict(X[:1])[0])) < 1e-3


# Chạy kiểm tra thực thi độc lập (__main__) toàn bộ 68 file thuật toán không phát sinh lỗi hay cảnh báo.
def test_all_68_scripts_run_cleanly():
    py_files = sorted([p for p in ALGO_DIR.rglob("*.py") if p.parent != ALGO_DIR])
    assert len(py_files) == 68
    for p in py_files:
        res = subprocess.run([sys.executable, "-W", "error", str(p)], capture_output=True, text=True)
        assert res.returncode == 0, f"Lỗi khi chạy {p}:\n{res.stderr}"


if __name__ == "__main__":
    test_exact_sync_with_theory()
    test_no_unimplemented_skeletons()
    test_core_algorithms_behavior()
    test_all_68_scripts_run_cleanly()
    print("ALL TESTS PASSED: 68/68 algorithms synced, verified, and running cleanly!")

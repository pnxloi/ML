# Machine Learning from Scratch: Theory, Mathematical Foundations & NumPy Implementations

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/Core-NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Companion-scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Topics](https://img.shields.io/badge/Curriculum-68%20Core%20Topics-2ea44f?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-68%2F68%20Verified-2ea44f?style=flat-square)

Một kho lưu trữ hệ thống hóa **lý thuyết toán học chuyên sâu** và **cài đặt thuật toán Học máy từ đầu (*from scratch*) bằng `NumPy`**, bao phủ **68 chủ đề cốt lõi** thuộc 17 nhóm phương pháp — từ Tiền xử lý, Tối ưu hóa, Mô hình Tuyến tính, Phân loại, Cây quyết định & Ensemble, Mô hình Đồ thị Xác suất, Phân cụm, Học Đa tạp, Mạng Nơ-ron Sâu, Học Tăng cường cho tới Lý thuyết Học Tính toán (*Computational Learning Theory*).

---

## Tổng quan Kiến trúc

Dự án được thiết kế xoay quanh ba trụ cột đồng bộ **1–1**:

| Trụ cột | Thư mục / Tệp | Mô tả |
|---|---|---|
| **Lý thuyết & Dẫn xuất Toán học** | [`theory/`](./theory) | 68 notebook `.ipynb` chuẩn hóa theo khung **6 mục**, chú trọng ổn định số học và bản chất toán học (Frequentist vs. Bayesian, Đối ngẫu lồi & KKT, RKHS, Lý thuyết Đồ thị Phổ, Lý thuyết Thông tin/ELBO, PAC & VC-Dimension). |
| **Cài đặt Thuật toán (NumPy)** | [`algorithms/`](./algorithms) | 68 module `.py` khớp tên 1–1 với `theory/`, tuân thủ nguyên tắc **KISS & SOLID**, sử dụng bộ giao diện tối giản tại [`base.py`](./algorithms/base.py) và các toán tử ổn định số học tại [`utils.py`](./algorithms/utils.py). |
| **Kiểm thử & Đối chiếu Thực nghiệm** | [`tests/test_algorithms.py`](./tests/test_algorithms.py), [`sklearn_practice.ipynb`](./sklearn_practice.ipynb) | Bộ kiểm thử tự động xác minh toàn bộ 68 module (đồng bộ 1–1, cú pháp, hành vi hội tụ/tiên đề toán học, chạy không cảnh báo) cùng 46 bài thực hành trực quan hóa với `scikit-learn`. |

### Chuẩn hóa Nội dung Lý thuyết (Khung 6 Mục)

Mỗi notebook trong `theory/` được biên soạn nhất quán theo 6 phần nhằm cân bằng giữa trực giác hình học, độ chặt chẽ toán học và khả năng triển khai thực tế:

1. **Ý tưởng Cốt lõi & Giả định** — Động cơ mô hình hóa, giả định thống kê và điều kiện biên.
2. **Thiết lập Bài toán & Hàm Mục tiêu** — Định nghĩa không gian giả thuyết, hàm mất mát và điều chuẩn.
3. **Cơ chế Học & Tối ưu hóa** — Dẫn xuất nghiệm đóng, gradient, đối ngẫu hoặc quy tắc cập nhật lặp.
4. **Thuật toán, Độ phức tạp & Ổn định Số học** — Mã giả, độ phức tạp thời gian/bộ nhớ và kỹ thuật chống tràn/triệt tiêu số học (Cholesky, Log-Sum-Exp, Scaling Factors, Gradient Clipping).
5. **Siêu tham số, Đánh đổi & Phạm vi Áp dụng** — Đánh đổi Bias–Variance, nhược điểm thực tế và tiêu chí lựa chọn mô hình.
6. **Toán học Đằng sau & Góc nhìn Chuyên sâu** — Liên kết với các nền tảng lý thuyết (tương đương MLE/MAP, bất đẳng thức tập trung, lý thuyết phổ, hình học đa tạp, tiên đề Shapley).

### Nguyên tắc Thiết kế Mã nguồn (KISS & SOLID)

- **Giao diện thống nhất (LSP & ISP):** Các thành phần cốt lõi trong [`algorithms/base.py`](./algorithms/base.py) được tách thành các giao diện nhỏ, độc lập (`BaseEstimator`, `TransformerMixin`, `PredictorMixin`, `ClusterMixin`, `BaseOptimizer`, `BaseKernel`, `BaseLayer`), cho phép thay thế linh hoạt giữa các mô hình trong `StackingEnsemble`, `NestedCrossValidation`, `RecursiveFeatureElimination` hay `SelfTrainingClassifier`.
- **Mở rộng không sửa mã cũ (OCP & DIP):** Các mô hình nhân (`KernelRidgeRegression`, `KernelPCA`, `SequentialMinimalOptimization`) và kiến trúc mạng sâu (`MultilayerPerceptron`, `ConvolutionalNeuralNetwork`) nhận trực tiếp đối tượng `BaseKernel` hoặc chuỗi `BaseLayer` từ bên ngoài.
- **Tối giản & Ổn định số học (KISS & DRY):** Gom các phép toán nền tảng (`sigmoid`, `softmax`, `log_sum_exp`, `pairwise_sq_dists`, `add_bias`, `one_hot`) vào [`algorithms/utils.py`](./algorithms/utils.py), giữ mã nguồn từng thuật toán ngắn gọn, bám sát công thức toán học.

---

## Cấu trúc Thư mục

```text
ml-theory-and-algorithms/
├── theory/                                # 68 notebook lý thuyết chuẩn 6 mục (17 danh mục)
├── algorithms/                            # 68 module cài đặt từ đầu bằng NumPy (đồng bộ 1–1 với theory/)
│   ├── base.py                            # Giao diện cốt lõi: BaseEstimator, BaseOptimizer, BaseKernel, BaseLayer
│   ├── utils.py                           # Các hàm toán học ổn định số học dùng chung
│   ├── DataPreprocessing/                 # Missing Value Imputation, Imbalanced Learning
│   ├── FeatureEngineering/                # Scaling & Transformation, Feature Creation, Feature Selection
│   ├── Optimization/                      # Basic GD, GD Variants, Second-Order, Coordinate & Proximal
│   ├── Linear/                            # Linear/Poly, Ridge/Lasso/ElasticNet, Bayesian Linear, GLM
│   ├── Classification/                    # Logistic, Perceptron, Naive Bayes, LDA/QDA, Kernels, SVM/SMO, SVR/OC-SVM
│   ├── InstanceBased/                     # KNN, KD-Tree/Ball Tree, Nadaraya–Watson & LOWESS
│   ├── DecisionTreeEnsemble/              # ID3/C4.5/CART, Random Forest, AdaBoost, GBDT, Modern GBDT, Stacking
│   ├── GraphicalModels/                   # HMM, Bayesian Networks, Belief Propagation, Gaussian Process
│   ├── Clustering/                        # K-Means/PAM, Hierarchical, DBSCAN/OPTICS, Mean Shift, Spectral, GMM
│   ├── AssociationAndFrequentPattern/     # Apriori, FP-Growth & Association Rule Mining
│   ├── AnomalyDetection/                  # Isolation Forest, LOF, FAST-MCD & Elliptic Envelope
│   ├── DimensionalReductionAndManifold/   # PCA/SVD, Kernel PCA, Isomap/LLE, t-SNE, UMAP, NMF
│   ├── Deeplearning/                      # MLP, Norm/Dropout, CNN, RNN, Autoencoders, RBM, GAN, Metaheuristics
│   ├── ReinforcementLearning/             # MDP, Dynamic Programming, Q-Learning/SARSA, DQN/Double DQN
│   ├── Semi-Supervised/                   # Self-Training/Pseudo-Labeling, Label Propagation/Spreading
│   ├── ModelEvaluation/                   # Validation, Grid/Random/Bayesian Opt, Calibration, PFI/LIME/SHAP
│   └── MLTheory/                          # PAC Sample Complexity, VC-Dimension & Rademacher Complexity
├── tests/
│   └── test_algorithms.py                 # Kiểm thử đồng bộ 1–1, hành vi toán học và thực thi 68/68 module
├── sklearn_practice.ipynb                 # 46 bài thực hành API scikit-learn kèm trực quan hóa Matplotlib
├── requirements.txt                       # Danh sách thư viện phụ trợ
└── README.md                              # Tài liệu tổng quan, mục lục 68 chủ đề và tài liệu tham khảo
```

---

## Cài đặt & Sử dụng

### 1. Thiết lập môi trường

```bash
git clone https://github.com/pnxloi/ML.git
cd ML
python -m venv .venv
pip install -r requirements.txt
```

### 2. Chạy kiểm thử toàn bộ 68 module

```bash
python tests/test_algorithms.py
```

### 3. Ví dụ sử dụng nhanh

```python
import numpy as np
from algorithms.base import RBFKernel
from algorithms.Classification.KernelMethods import KernelRidgeRegression
from algorithms.ModelEvaluation.ModelValidation import StratifiedKFoldCV

X = np.linspace(-3, 3, 50)[:, None]
y = np.sin(X[:, 0])

model = KernelRidgeRegression(alpha=0.01, kernel=RBFKernel(gamma=0.5)).fit(X, y)
preds = model.predict(X)
```

Để đối chiếu với cài đặt chuẩn công nghiệp và xem biểu đồ trực quan hóa trên các *toy datasets*, mở trực tiếp [`sklearn_practice.ipynb`](./sklearn_practice.ipynb).

---

## Mục lục 68 Chủ đề Cốt lõi

| # | Chủ đề | Nội dung & Nền tảng Toán học | Lý thuyết | Cài đặt |
|---:|---|---|:---:|:---:|
| **I** | **Data Preprocessing** | | | |
| 1 | Missing Value Imputation | Mean/Median/Mode, KNN Imputer, MICE; MCAR/MAR/MNAR & Rubin's Rules | [Theory](./theory/DataPreprocessing/MissingValueImputation.ipynb) | [Code](./algorithms/DataPreprocessing/MissingValueImputation.py) |
| 2 | Imbalanced Learning | SMOTE, ADASYN, Tomek Links, ENN; Prior Shift & Bayes Optimal Threshold | [Theory](./theory/DataPreprocessing/ImbalancedLearning.ipynb) | [Code](./algorithms/DataPreprocessing/ImbalancedLearning.py) |
| **II** | **Feature Engineering** | | | |
| 3 | Scaling & Transformation | Standard/MinMax/Robust Scaler; Box–Cox, Yeo–Johnson, Quantile Transform | [Theory](./theory/FeatureEngineering/ScalingAndTransformation.ipynb) | [Code](./algorithms/FeatureEngineering/ScalingAndTransformation.py) |
| 4 | Feature Creation | Discretization/Binning, Polynomial Features, Interaction Terms; Basis Expansion | [Theory](./theory/FeatureEngineering/FeatureCreation.ipynb) | [Code](./algorithms/FeatureEngineering/FeatureCreation.py) |
| 5 | Feature Selection | Filter (Variance, ANOVA $F$, MI), Wrapper (RFE, SFS, SBS), Embedded | [Theory](./theory/FeatureEngineering/FeatureSelection.ipynb) | [Code](./algorithms/FeatureEngineering/FeatureSelection.py) |
| **III** | **Mathematical Optimization** | | | |
| 6 | Basic Gradient Descent | Batch GD, SGD, Mini-Batch; $L$-Smoothness, Descent Lemma, Robbins–Monro | [Theory](./theory/Optimization/BasicGradientDescent.ipynb) | [Code](./algorithms/Optimization/BasicGradientDescent.py) |
| 7 | Gradient Descent Variants | Polyak Momentum, NAG, AdaGrad, RMSprop, Adam, AdamW; ODE & Preconditioning | [Theory](./theory/Optimization/GradientDescentVariants.ipynb) | [Code](./algorithms/Optimization/GradientDescentVariants.py) |
| 8 | Second-Order Optimization | Newton–Raphson, Hessian, BFGS, L-BFGS; Affine Invariance & Natural Gradient | [Theory](./theory/Optimization/SecondOrder.ipynb) | [Code](./algorithms/Optimization/SecondOrder.py) |
| 9 | Coordinate & Proximal Methods | Coordinate Descent, Soft-Thresholding, ISTA/FISTA & Tseng Convergence | [Theory](./theory/Optimization/CoordinateBased.ipynb) | [Code](./algorithms/Optimization/CoordinateBased.py) |
| **IV** | **Linear Models** | | | |
| 10 | Linear & Polynomial Regression | OLS, Normal Equation, Polynomial Basis; Projection Matrix $H$ & Gauss–Markov | [Theory](./theory/Linear/LinearRegression.ipynb) | [Code](./algorithms/Linear/LinearRegression.py) |
| 11 | Regularized Regression | Ridge ($L_2$), Lasso ($L_1$), Elastic Net; Constrained/KKT $\leftrightarrow$ MAP & SVD | [Theory](./theory/Linear/RegularizedRegression.ipynb) | [Code](./algorithms/Linear/RegularizedRegression.py) |
| 12 | Bayesian Linear Regression | Conjugate Gaussian Prior, Posterior, Predictive Uncertainty & Evidence | [Theory](./theory/Linear/BayesianRegression.ipynb) | [Code](./algorithms/Linear/BayesianRegression.py) |
| 13 | Generalized Linear Models | Exponential Dispersion Family, Link Function, IRLS, Poisson & Gamma Regression | [Theory](./theory/Linear/GeneralizedLinearModels.ipynb) | [Code](./algorithms/Linear/GeneralizedLinearModels.py) |
| **V** | **Classification** | | | |
| 14 | Logistic Regression | Sigmoid, Softmax, Cross-Entropy, MLE, MaxEnt Duality & Complete Separation | [Theory](./theory/Classification/LogisticRegression.ipynb) | [Code](./algorithms/Classification/LogisticRegression.py) |
| 15 | Perceptron | Linear Decision Boundary, Classic & Averaged Perceptron, Novikoff Theorem | [Theory](./theory/Classification/Perceptron.ipynb) | [Code](./algorithms/Classification/Perceptron.py) |
| 16 | Naive Bayes | Gaussian/Multinomial/Bernoulli NB; MLE vs. MAP (Dirichlet/Beta Smoothing) | [Theory](./theory/Classification/NaiveBayes.ipynb) | [Code](./algorithms/Classification/NaiveBayes.py) |
| 17 | Linear Discriminant Analysis | Binary & Multi-class LDA, $S_W$/$S_B$, Rayleigh Quotient, Generative Bayes & QDA | [Theory](./theory/Classification/LDA.ipynb) | [Code](./algorithms/Classification/LDA.py) |
| 18 | Kernel Methods | Linear, Poly, RBF Kernel, Kernel Ridge; RKHS, Mercer & Representer Theorem | [Theory](./theory/Classification/KernelMethods.ipynb) | [Code](./algorithms/Classification/KernelMethods.py) |
| 19 | Support Vector Machine (SVM) | Hard/Soft Margin, Hinge Loss, Primal/Dual, Slater/KKT & SMO Optimization | [Theory](./theory/Classification/SVM.ipynb) | [Code](./algorithms/Classification/SVM.py) |
| 20 | SVM Extensions (SVR & OC-SVM) | $\epsilon$-Insensitive Loss, $\epsilon$-Tube, $\nu$-SVM & SVDD Equivalence | [Theory](./theory/Classification/SVMExtensions.ipynb) | [Code](./algorithms/Classification/SVMExtensions.py) |
| **VI** | **Instance-Based Learning** | | | |
| 21 | K-Nearest Neighbors (KNN) | Minkowski Distance, Weighted Voting; Cover–Hart, Distance Concentration & Voronoi | [Theory](./theory/InstanceBased/KNN.ipynb) | [Code](./algorithms/InstanceBased/KNN.py) |
| 22 | Spatial Indexing | KD-Tree, Ball Tree, Triangle-Inequality Pruning vs. Brute-Force $O(N)$ | [Theory](./theory/InstanceBased/SpatialIndexing.ipynb) | [Code](./algorithms/InstanceBased/SpatialIndexing.py) |
| 23 | Non-Parametric Regression | Nadaraya–Watson Kernel Regression, LOWESS/LOESS; KDE, AMISE & Boundary Bias | [Theory](./theory/InstanceBased/NonParametric.ipynb) | [Code](./algorithms/InstanceBased/NonParametric.py) |
| **VII** | **Decision Trees & Ensemble Learning** | | | |
| 24 | Decision Trees (ID3, C4.5, CART) | Entropy, Information Gain, Gain Ratio, Gini, MSE & Cost-Complexity Pruning | [Theory](./theory/DecisionTreeEnsemble/DecisionTrees.ipynb) | [Code](./algorithms/DecisionTreeEnsemble/DecisionTrees.py) |
| 25 | Random Forest | Bagging, Bootstrap, Feature Subsampling, OOB & Breiman Variance Formula | [Theory](./theory/DecisionTreeEnsemble/RandomForest.ipynb) | [Code](./algorithms/DecisionTreeEnsemble/RandomForest.py) |
| 26 | AdaBoost | Decision Stumps, Sample Reweighting; FSAM (Exponential Loss) & Margin Theory | [Theory](./theory/DecisionTreeEnsemble/AdaBoost.ipynb) | [Code](./algorithms/DecisionTreeEnsemble/AdaBoost.py) |
| 27 | Gradient Boosting | Pseudo-Residuals, Functional Gradient Descent, Newton Leaf & Shrinkage | [Theory](./theory/DecisionTreeEnsemble/GradientBoosting.ipynb) | [Code](./algorithms/DecisionTreeEnsemble/GradientBoosting.py) |
| 28 | Modern GBDT | XGBoost (2nd-Order Gain), LightGBM (GOSS/Histogram/Leaf-wise), CatBoost (Oblivious) | [Theory](./theory/DecisionTreeEnsemble/ModernGBDT.ipynb) | [Code](./algorithms/DecisionTreeEnsemble/ModernGBDT.py) |
| 29 | Stacking | Out-of-Fold Meta-Features, Meta-Learner & Super Learner Oracle Theorem | [Theory](./theory/DecisionTreeEnsemble/Stacking.ipynb) | [Code](./algorithms/DecisionTreeEnsemble/Stacking.py) |
| **VIII** | **Probabilistic Graphical Models** | | | |
| 30 | Hidden Markov Models (HMM) | Scaled Forward–Backward, Log-Viterbi, Baum–Welch (EM) & Semirings | [Theory](./theory/GraphicalModels/HiddenMarkovModels.ipynb) | [Code](./algorithms/GraphicalModels/HiddenMarkovModels.py) |
| 31 | Bayesian Networks | DAG Factorization, Variable Elimination, d-Separation & Markov Blanket | [Theory](./theory/GraphicalModels/BayesianNetworks.ipynb) | [Code](./algorithms/GraphicalModels/BayesianNetworks.py) |
| 32 | Belief Propagation | Factor Graphs, Sum-Product Algorithm, Loopy BP & Bethe Free Energy | [Theory](./theory/GraphicalModels/BeliefPropagation.ipynb) | [Code](./algorithms/GraphicalModels/BeliefPropagation.py) |
| 33 | Gaussian Process | GPR (Cholesky), GPC (Laplace); Weight vs. Function Space & Type-II ML | [Theory](./theory/GraphicalModels/GaussianProcess.ipynb) | [Code](./algorithms/GraphicalModels/GaussianProcess.py) |
| **IX** | **Clustering** | | | |
| 34 | Centroid & Medoid Clustering | K-Means (Lloyd, K-Means++), K-Medoids (PAM); Hard-EM Limit & Voronoi | [Theory](./theory/Clustering/CentroidMedoidClustering.ipynb) | [Code](./algorithms/Clustering/CentroidMedoidClustering.py) |
| 35 | Hierarchical Clustering | Agglomerative, Single/Complete/Average/Ward, Lance–Williams & Ultrametric | [Theory](./theory/Clustering/HierarchicalClustering.ipynb) | [Code](./algorithms/Clustering/HierarchicalClustering.py) |
| 36 | Density Clustering | DBSCAN & OPTICS: Core/Border/Noise, Reachability Plot & Density Level-Sets | [Theory](./theory/Clustering/DensityClustering.ipynb) | [Code](./algorithms/Clustering/DensityClustering.py) |
| 37 | Mean Shift | Kernel Density Estimation, Mean-Shift Vector & Mode-Seeking Gradient Ascent | [Theory](./theory/Clustering/MeanShift.ipynb) | [Code](./algorithms/Clustering/MeanShift.py) |
| 38 | Spectral Clustering | Affinity Matrix, Graph Laplacians, RatioCut/NCut & Spectral Graph Theory | [Theory](./theory/Clustering/SpectralClustering.ipynb) | [Code](./algorithms/Clustering/SpectralClustering.py) |
| 39 | Gaussian Mixture Model (GMM) | Soft Assignment, EM Algorithm (ELBO & KL), Cholesky Log-PDF & BIC | [Theory](./theory/Clustering/GMM.ipynb) | [Code](./algorithms/Clustering/GMM.py) |
| **X** | **Association & Frequent Pattern Mining** | | | |
| 40 | Frequent Pattern Mining | Apriori, FP-Growth, Support/Confidence/Lift; Lattice Theory & Downward Closure | [Theory](./theory/AssociationAndFrequentPattern/FrequentPatternMining.ipynb) | [Code](./algorithms/AssociationAndFrequentPattern/FrequentPatternMining.py) |
| **XI** | **Anomaly Detection** | | | |
| 41 | Isolation Forest | Random Partitioning, Path Length, BST Isomorphism & Swamping/Masking | [Theory](./theory/AnomalyDetection/IsolationForest.ipynb) | [Code](./algorithms/AnomalyDetection/IsolationForest.py) |
| 42 | Local Outlier Factor (LOF) | $k$-Distance, Reachability Distance, Local Reachability Density & LOF Score | [Theory](./theory/AnomalyDetection/LOF.ipynb) | [Code](./algorithms/AnomalyDetection/LOF.py) |
| 43 | Robust Covariance Anomaly | FAST-MCD, C-Step Lemma, Elliptic Envelope, Mahalanobis $\chi_d^2$ & Breakdown Point | [Theory](./theory/AnomalyDetection/RobustCovarianceAnomaly.ipynb) | [Code](./algorithms/AnomalyDetection/RobustCovarianceAnomaly.py) |
| **XII** | **Dimensionality Reduction & Manifold Learning** | | | |
| 44 | PCA & SVD | SVD Eigendecomposition, $A = U\Sigma V^\top$, Eckart–Young–Mirsky & PPCA | [Theory](./theory/DimensionalReductionAndManifold/PCA_and_SVD.ipynb) | [Code](./algorithms/DimensionalReductionAndManifold/PCA_and_SVD.py) |
| 45 | Kernel PCA | Double Centering of Gram Matrix, RKHS Covariance & Out-of-Sample Projection | [Theory](./theory/DimensionalReductionAndManifold/KernelPCA.ipynb) | [Code](./algorithms/DimensionalReductionAndManifold/KernelPCA.py) |
| 46 | Classical Manifold Learning | Isomap (Geodesic + MDS), LLE (Local Linear Weights) & Manifold Hypothesis | [Theory](./theory/DimensionalReductionAndManifold/ClassicalManifoldLearning.ipynb) | [Code](./algorithms/DimensionalReductionAndManifold/ClassicalManifoldLearning.py) |
| 47 | t-SNE | Perplexity Binary Search, Crowding Problem, Student-$t$ & Asymmetric KL | [Theory](./theory/DimensionalReductionAndManifold/t-SNE.ipynb) | [Code](./algorithms/DimensionalReductionAndManifold/t-SNE.py) |
| 48 | UMAP | Local Riemannian Metric, Fuzzy Simplicial Set & Negative Sampling | [Theory](./theory/DimensionalReductionAndManifold/UMAP.ipynb) | [Code](./algorithms/DimensionalReductionAndManifold/UMAP.py) |
| 49 | Non-Negative Matrix Factorization | Parts-Based Representation, Multiplicative Updates (MM) & KL–Poisson Equivalence | [Theory](./theory/DimensionalReductionAndManifold/NMF.ipynb) | [Code](./algorithms/DimensionalReductionAndManifold/NMF.py) |
| **XIII** | **Deep Learning** | | | |
| 50 | Feedforward & Backpropagation | MLP, Dense & Activation Layers, Reverse-Mode AD, Xavier/He & UAT | [Theory](./theory/Deeplearning/FeedforwardAndBackprop.ipynb) | [Code](./algorithms/Deeplearning/FeedforwardAndBackprop.py) |
| 51 | Regularization & Normalization | Inverted Dropout, Batch Normalization & Layer Normalization | [Theory](./theory/Deeplearning/RegularizationAndNormLayers.ipynb) | [Code](./algorithms/Deeplearning/RegularizationAndNormLayers.py) |
| 52 | CNN Layers & Architecture | Conv2D, Max/Avg Pooling, Padding, UpSampling, Flatten/Reshape & Equivariance | [Theory](./theory/Deeplearning/CNNLayersAndArchitecture.ipynb) | [Code](./algorithms/Deeplearning/CNNLayersAndArchitecture.py) |
| 53 | Recurrent Neural Networks (RNN) | RNN Cell, Hidden State, BPTT, Gradient Clipping & Spectral Jacobian | [Theory](./theory/Deeplearning/RecurrentNeuralNetworks.ipynb) | [Code](./algorithms/Deeplearning/RecurrentNeuralNetworks.py) |
| 54 | Autoencoders | Undercomplete & Denoising Autoencoder, Baldi–Hornik (PCA) & Bridge to VAE | [Theory](./theory/Deeplearning/Autoencoders.ipynb) | [Code](./algorithms/Deeplearning/Autoencoders.py) |
| 55 | Restricted Boltzmann Machine | Free Energy, Bipartite Block Gibbs Sampling & Contrastive Divergence (CD-$k$) | [Theory](./theory/Deeplearning/RestrictedBoltzmannMachine.ipynb) | [Code](./algorithms/Deeplearning/RestrictedBoltzmannMachine.py) |
| 56 | Generative Adversarial Networks | Minimax Game, Non-Saturating Loss, Nash Equilibrium & JSD/WGAN Bridge | [Theory](./theory/Deeplearning/GenerativeAdversarialNetworks.ipynb) | [Code](./algorithms/Deeplearning/GenerativeAdversarialNetworks.py) |
| 57 | Evolutionary & Swarm Optimization | Genetic Algorithm, Neuroevolution, PSO Stability & No Free Lunch | [Theory](./theory/Deeplearning/EvolutionaryAndSwarmOptimization.ipynb) | [Code](./algorithms/Deeplearning/EvolutionaryAndSwarmOptimization.py) |
| **XIV** | **Reinforcement Learning** | | | |
| 58 | MDP Foundations | Finite MDP $(S, A, P, R, \gamma)$, Bellman Equations & Neumann Series | [Theory](./theory/ReinforcementLearning/MDPFoundations.ipynb) | [Code](./algorithms/ReinforcementLearning/MDPFoundations.py) |
| 59 | Dynamic Programming RL | Value Iteration, Policy Iteration; Banach Contraction & Policy Improvement | [Theory](./theory/ReinforcementLearning/DynamicProgrammingRL.ipynb) | [Code](./algorithms/ReinforcementLearning/DynamicProgrammingRL.py) |
| 60 | Temporal Difference Learning | Tabular Q-Learning (Off-Policy) vs. SARSA (On-Policy), Robbins–Monro | [Theory](./theory/ReinforcementLearning/TemporalDifferenceLearning.ipynb) | [Code](./algorithms/ReinforcementLearning/TemporalDifferenceLearning.py) |
| 61 | Deep Q-Network (DQN) | Experience Replay, Target Network, Double DQN & The Deadly Triad | [Theory](./theory/ReinforcementLearning/DeepQNetwork.ipynb) | [Code](./algorithms/ReinforcementLearning/DeepQNetwork.py) |
| **XV** | **Semi-Supervised Learning** | | | |
| 62 | Self-Training & Pseudo-Labeling | Confidence Thresholding, Ramp-Up Schedule, Entropy Minimization & Bias | [Theory](./theory/Semi-Supervised/SelfTrainingAndPseudoLabeling.ipynb) | [Code](./algorithms/Semi-Supervised/SelfTrainingAndPseudoLabeling.py) |
| 63 | Graph-Based Semi-Supervised | Label Propagation (Harmonic Functions) & Label Spreading (Graph Tikhonov) | [Theory](./theory/Semi-Supervised/GraphBasedSemiSupervised.ipynb) | [Code](./algorithms/Semi-Supervised/GraphBasedSemiSupervised.py) |
| **XVI** | **Model Evaluation, Selection & Interpretability** | | | |
| 64 | Model Validation | K-Fold, Stratified/Group K-Fold, TimeSeriesSplit & Nested Cross-Validation | [Theory](./theory/ModelEvaluation/ModelValidation.ipynb) | [Code](./algorithms/ModelEvaluation/ModelValidation.py) |
| 65 | Hyperparameter & Bayesian Opt | Grid vs. Random Search, GP Surrogate, Expected Improvement & GP-UCB | [Theory](./theory/ModelEvaluation/HyperparameterAndBayesianOpt.ipynb) | [Code](./algorithms/ModelEvaluation/HyperparameterAndBayesianOpt.py) |
| 66 | Probability Calibration | Platt Scaling, Isotonic Regression (PAVA), Proper Scoring Rules & Brier Score | [Theory](./theory/ModelEvaluation/ProbabilityCalibration.ipynb) | [Code](./algorithms/ModelEvaluation/ProbabilityCalibration.py) |
| 67 | Model Interpretability (XAI) | Permutation Feature Importance, LIME, KernelSHAP (Shapley Axioms) | [Theory](./theory/ModelEvaluation/ModelInterpretability.ipynb) | [Code](./algorithms/ModelEvaluation/ModelInterpretability.py) |
| **XVII** | **Computational Learning Theory** | | | |
| 68 | PAC Learning Framework | Concentration Inequalities, Sample Complexity, VC-Dimension & Rademacher | [Theory](./theory/MLTheory/PACLearningFramework.ipynb) | [Code](./algorithms/MLTheory/PACLearningFramework.py) |

---

## Tài liệu Tham khảo (References)

- Albon, C. (2018). *Machine learning with Python cookbook: Practical solutions from preprocessing to deep learning*. O'Reilly Media.
- Bishop, C. M. (2006). *Pattern recognition and machine learning*. Springer.
- Bonaccorso, G. (2018). *Machine learning algorithms: Popular algorithms for data science and machine learning* (2nd ed.). Packt Publishing.
- Bonaccorso, G. (2020). *Mastering machine learning algorithms: Expert techniques for implementing popular machine learning algorithms, fine-tuning your models, and understanding how they work* (2nd ed.). Packt Publishing.
- Géron, A. (2019). *Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow: Concepts, tools, and techniques to build intelligent systems* (2nd ed.). O'Reilly Media.
- Hartshorn, S. (2016). *Machine learning with random forests and decision trees: A visual guide for beginners*. Independently published.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer.
- James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An introduction to statistical learning: With applications in Python*. Springer.
- Mitchell, T. M. (1997). *Machine learning*. McGraw-Hill.
- Müller, A. C., & Guido, S. (2017). *Introduction to machine learning with Python: A guide for data scientists*. O'Reilly Media.
- Schapire, R. E., & Freund, Y. (2012). *Boosting: Foundations and algorithms*. The MIT Press.
- Schölkopf, B., & Smola, A. J. (2002). *Learning with kernels: Support vector machines, regularization, optimization, and beyond*. The MIT Press.
- Shalev-Shwartz, S., & Ben-David, S. (2014). *Understanding machine learning: From theory to algorithms*. Cambridge University Press.
- Sra, S., Nowozin, S., & Wright, S. J. (Eds.). (2012). *Optimization for machine learning*. The MIT Press.
- Vũ, H. T. (2019). *Machine Learning cơ bản*. https://machinelearningcoban.com
- Younes, L. (2025). *Introduction to machine learning* [Lecture notes]. Department of Applied Mathematics and Statistics, Johns Hopkins University.
- Zhou, Z.-H. (2012). *Ensemble methods: Foundations and algorithms*. Chapman & Hall/CRC.

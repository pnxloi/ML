# Machine Learning from Scratch: Theory & Implementations

Kho lưu trữ cá nhân ghi lại quá trình tự học, dẫn xuất toán học, chứng minh lý thuyết và tự cài đặt từ đầu các thuật toán Học máy.

> **Nhật ký học tập:** Xem chi tiết ghi chép hằng ngày và các vướng mắc tại [LOG.md](./LOG.md).

---

## 🎯 Mục tiêu dự án

- **Hiểu bản chất toán học:** Dẫn xuất tường minh từng công thức từ đại số tuyến tính, giải tích ma trận, xác suất thống kê (Frequentist & Bayesian), tối ưu hóa lồi và lý thuyết học tính toán (*Computational Learning Theory – CoLT*).
- **Cài đặt từ đầu (*from scratch*):** Triển khai mô hình chỉ với `NumPy`, không sử dụng các hàm `fit()` hoặc `predict()` có sẵn của các thư viện bậc cao.
- **Kiểm định và trực quan hóa:** Đối chiếu kết quả với `scikit-learn` (xem thêm [sklearn_practice.ipynb](./sklearn_practice.ipynb)), đồng thời trực quan hóa hàm mất mát và biên quyết định bằng `Matplotlib`.

---

## 📂 Cấu trúc Repository

```text
├── theory/                             # 68 notebook lý thuyết chuẩn 6 mục (gồm Mục 6: Toán học Đằng sau)
│   ├── DataPreprocessing/              # Điền khuyết dữ liệu, xử lý mất cân bằng lớp
│   ├── FeatureEngineering/             # Chuẩn hóa, biến đổi phân phối, tạo & chọn đặc trưng
│   ├── Optimization/                   # GD, Momentum/Adam/AdamW, Newton/L-BFGS, Coordinate Descent
│   ├── Linear/                         # OLS/Polynomial, Ridge/Lasso/ElasticNet, Bayesian, GLM
│   ├── Classification/                 # Logistic, Perceptron, Naive Bayes, LDA, Kernels, SVM/SVR/OC-SVM
│   ├── InstanceBased/                  # KNN, KD-Tree/Ball Tree, Non-parametric Regression
│   ├── DecisionTreeEnsemble/           # ID3/C4.5/CART, Random Forest, AdaBoost, GBDT, Modern GBDT, Stacking
│   ├── GraphicalModels/                # HMM, Bayesian Networks, Belief Propagation, Gaussian Process
│   ├── Clustering/                     # K-Means/PAM, Hierarchical, DBSCAN/OPTICS, Mean Shift, Spectral, GMM
│   ├── AssociationAndFrequentPattern/  # Apriori & FP-Growth
│   ├── AnomalyDetection/               # Isolation Forest, LOF, MCD & Elliptic Envelope
│   ├── DimensionalReductionAndManifold/# PCA/SVD, Kernel PCA, Isomap/LLE, t-SNE, UMAP, NMF
│   ├── Deeplearning/                   # MLP/Backprop, Norm/Dropout, CNN, RNN, AE, RBM, GAN, Metaheuristics
│   ├── ReinforcementLearning/          # MDP, Dynamic Programming, TD (Q-Learning/SARSA), DQN
│   ├── Semi-Supervised/                # Pseudo-labeling, Graph-based (Label Propagation/Spreading)
│   ├── ModelEvaluation/                # Validation, HPO/Bayesian Opt, Calibration, SHAP/LIME/PFI
│   └── MLTheory/                       # PAC Learning, VC-Dimension, Rademacher Complexity
│
├── algorithms/                         # 68 module cài đặt từ đầu bằng NumPy (KISS & SOLID, kèm base.py & utils.py)
├── tests/                              # Bộ kiểm thử tự động kiểm chứng 68/68 module thuật toán (test_algorithms.py)
├── sklearn_practice.ipynb              # Notebook thực hành gọi API scikit-learn với toy datasets
├── LOG.md                              # Nhật ký học tập và tiến độ chi tiết theo ngày
├── README.md                           # Tổng quan dự án và bảng tiến độ 68 chủ đề
└── requirements.txt                    # Danh sách thư viện phụ trợ
```

---

# 📊 Tiến độ tổng thể Machine Learning

## 1. Chú thích trạng thái

- ⏳ Đang thực hiện
- 🔄 Đang review
- ✅ Hoàn thành
- ❌ Chưa thực hiện
- — Không áp dụng

**Các cột tiến độ:**
- **Lý thuyết:** Notebook `.ipynb` chuẩn **6 mục** (1. Ý tưởng & Giả định $\to$ 2. Thiết lập & Hàm mục tiêu $\to$ 3. Cơ chế học & Tối ưu $\to$ 4. Thuật toán & Ổn định số học $\to$ 5. Siêu tham số & Đánh đổi $\to$ 6. **Toán học Đằng sau & Góc nhìn Chuyên sâu**).
- **Cài đặt:** Tự triển khai thuật toán từ đầu trong thư mục `algorithms/`.
- **Trực quan hóa:** Xây dựng demo quan sát quá trình học, kết quả và đặc điểm của thuật toán.
- **Trạng thái:** Tiến độ tổng thể của từng chủ đề.

## 2. Bảng tiến độ tổng thể (68 Chủ đề Cốt lõi)

| STT | Chủ đề | Thuật toán / Nội dung chi tiết | Lý thuyết | Cài đặt | Trực quan hóa | Trạng thái |
|---:|---|---|:---:|:---:|:---:|---|
| **I** | **TIỀN XỬ LÝ DỮ LIỆU (DATA PREPROCESSING)** | | | | | |
| 1 | Missing Value Imputation | Mean/Median/Mode, KNN Imputer, MICE; MCAR/MAR/MNAR & Rubin's Rules | [✅](./theory/DataPreprocessing/MissingValueImputation.ipynb) | [✅](./algorithms/DataPreprocessing/MissingValueImputation.py) | — | ✅ |
| 2 | Imbalanced Learning | SMOTE, Borderline-SMOTE, ADASYN, Tomek Links, ENN; Prior Shift & Bayes | [✅](./theory/DataPreprocessing/ImbalancedLearning.ipynb) | [✅](./algorithms/DataPreprocessing/ImbalancedLearning.py) | — | ✅ |
| **II** | **KỸ THUẬT ĐẶC TRƯNG (FEATURE ENGINEERING)** | | | | | |
| 3 | Scaling & Transformation | Min-Max, Standard, Robust Scaler; Box-Cox, Yeo-Johnson, Quantile Transform | [✅](./theory/FeatureEngineering/ScalingAndTransformation.ipynb) | [✅](./algorithms/FeatureEngineering/ScalingAndTransformation.py) | — | ✅ |
| 4 | Feature Creation | Binning/Discretization, Polynomial Features, Interaction Terms; Basis Expansion | [✅](./theory/FeatureEngineering/FeatureCreation.ipynb) | [✅](./algorithms/FeatureEngineering/FeatureCreation.py) | — | ✅ |
| 5 | Feature Selection | Filter (Variance, ANOVA, $\chi^2$, MI), Wrapper (RFE, SFS, SBS), Embedded | [✅](./theory/FeatureEngineering/FeatureSelection.ipynb) | [✅](./algorithms/FeatureEngineering/FeatureSelection.py) | — | ✅ |
| **III** | **TOÁN HỌC VÀ TỐI ƯU HÓA (OPTIMIZATION)** | | | | | |
| 6 | Gradient Descent cơ bản | Batch GD, SGD, Mini-batch; $L$-smoothness, Descent Lemma, Robbins–Monro | [✅](./theory/Optimization/BasicGradientDescent.ipynb) | [✅](./algorithms/Optimization/BasicGradientDescent.py) | ⏳ | ⏳ Đang thực hiện |
| 7 | Gradient Descent Variants | Polyak Momentum, NAG, AdaGrad, RMSprop, Adam, AdamW; ODE & Preconditioning | [✅](./theory/Optimization/GradientDescentVariants.ipynb) | [✅](./algorithms/Optimization/GradientDescentVariants.py) | ⏳ | ⏳ Đang thực hiện |
| 8 | Second-order Optimization | Newton–Raphson, Hessian, BFGS, L-BFGS; Affine Invariance & Natural Gradient | [✅](./theory/Optimization/SecondOrder.ipynb) | [✅](./algorithms/Optimization/SecondOrder.py) | ⏳ | ⏳ |
| 9 | Coordinate-based Optimization | Coordinate Descent, Subgradient, Soft-Thresholding, Proximal Operator & Tseng | [✅](./theory/Optimization/CoordinateBased.ipynb) | [✅](./algorithms/Optimization/CoordinateBased.py) | ⏳ | ⏳ |
| **IV** | **SUPERVISED LEARNING — MÔ HÌNH TUYẾN TÍNH (LINEAR MODELS)** | | | | | |
| 10 | Linear & Polynomial Regression | OLS, Normal Equation, Polynomial Basis; Projection Matrix $H$ & Gauss–Markov | [✅](./theory/Linear/LinearRegression.ipynb) | [✅](./algorithms/Linear/LinearRegression.py) | ✅ | 🔄 Đang review |
| 11 | Regularized Linear Models | Ridge ($L_2$), Lasso ($L_1$), Elastic Net; Constrained/KKT $\leftrightarrow$ MAP & SVD | [✅](./theory/Linear/RegularizedRegression.ipynb) | [✅](./algorithms/Linear/RegularizedRegression.py) | ❌ | ⏳ Đang thực hiện |
| 12 | Bayesian Linear Regression | Conjugate Gaussian Prior, Posterior, Predictive Uncertainty & Evidence (Type-II ML) | [✅](./theory/Linear/BayesianRegression.ipynb) | [✅](./algorithms/Linear/BayesianRegression.py) | ❌ | ⏳ Đang thực hiện |
| 13 | Generalized Linear Models (GLM) | Exponential Dispersion Family, Link Function, IRLS, Poisson & Gamma Regression | [✅](./theory/Linear/GeneralizedLinearModels.ipynb) | [✅](./algorithms/Linear/GeneralizedLinearModels.py) | ❌ | ⏳ Đang thực hiện |
| **V** | **SUPERVISED LEARNING — PHÂN LOẠI (CLASSIFICATION)** | | | | | |
| 14 | Logistic Regression | Sigmoid, Log-odds, BCE, MLE, MaxEnt Duality & Complete Separation | [✅](./theory/Classification/LogisticRegression.ipynb) | [✅](./algorithms/Classification/LogisticRegression.py) | ❌ | 🗓️ Dự kiến |
| 15 | Perceptron | Linear Decision Boundary, Perceptron Learning Rule & Novikoff Convergence | [✅](./theory/Classification/Perceptron.ipynb) | [✅](./algorithms/Classification/Perceptron.py) | ❌ | ❌ Chưa thực hiện |
| 16 | Naive Bayes | Gaussian/Multinomial/Bernoulli NB; MLE vs. MAP (Dirichlet/Beta Smoothing) | [✅](./theory/Classification/NaiveBayes.ipynb) | [✅](./algorithms/Classification/NaiveBayes.py) | ❌ | ❌ Chưa thực hiện |
| 17 | Linear Discriminant Analysis (LDA) | Binary & Multi-class LDA, $S_W$/$S_B$, Rayleigh Quotient, Generative Bayes & QDA | [✅](./theory/Classification/LDA.ipynb) | [✅](./algorithms/Classification/LDA.py) | ❌ | ❌ Chưa thực hiện |
| 18 | Kernel Methods | Linear, Poly, RBF Kernel, Kernel Ridge; RKHS, Mercer & Representer Theorem | [✅](./theory/Classification/KernelMethods.ipynb) | [✅](./algorithms/Classification/KernelMethods.py) | ❌ | ❌ Chưa thực hiện |
| 19 | Support Vector Machine (SVM & SMO) | Hard/Soft Margin, Hinge Loss, Primal/Dual, Slater/KKT & SMO Optimization | [✅](./theory/Classification/SVM.ipynb) | [✅](./algorithms/Classification/SVM.py) | ❌ | 🗓️ Dự kiến |
| 20 | SVM Extensions (SVR & One-Class SVM) | $\epsilon$-insensitive Loss, $\epsilon$-tube, $\nu$-SVM & SVDD Equivalence | [✅](./theory/Classification/SVMExtensions.ipynb) | [✅](./algorithms/Classification/SVMExtensions.py) | ❌ | ❌ Chưa thực hiện |
| **VI** | **INSTANCE-BASED LEARNING** | | | | | |
| 21 | K-Nearest Neighbors (KNN) | Khoảng cách, bầu chọn K; Định lý Cover–Hart, Distance Concentration & Voronoi | [✅](./theory/InstanceBased/KNN.ipynb) | [✅](./algorithms/InstanceBased/KNN.py) | ❌ | ❌ Chưa thực hiện |
| 22 | Spatial Indexing | KD-Tree, Ball Tree, tỉa nhánh bất đẳng thức tam giác vs brute-force $O(N)$ | [✅](./theory/InstanceBased/SpatialIndexing.ipynb) | [✅](./algorithms/InstanceBased/SpatialIndexing.py) | ❌ | ❌ Chưa thực hiện |
| 23 | Non-parametric Regression | Nadaraya–Watson Kernel Regression, LOWESS/LOESS; KDE, AMISE & Boundary Bias | [✅](./theory/InstanceBased/NonParametric.ipynb) | [✅](./algorithms/InstanceBased/NonParametric.py) | ❌ | ❌ Chưa thực hiện |
| **VII** | **DECISION TREE VÀ ENSEMBLE LEARNING** | | | | | |
| 24 | Decision Trees (ID3, C4.5, CART) | Entropy, Information Gain, Gain Ratio, Gini, MSE, Cost-Complexity Pruning | [✅](./theory/DecisionTreeEnsemble/DecisionTrees.ipynb) | [✅](./algorithms/DecisionTreeEnsemble/DecisionTrees.py) | ❌ | ❌ Chưa thực hiện |
| 25 | Random Forest | Bagging, Bootstrap, Feature Subsampling, OOB & Breiman Variance Formula | [✅](./theory/DecisionTreeEnsemble/RandomForest.ipynb) | [✅](./algorithms/DecisionTreeEnsemble/RandomForest.py) | ❌ | ❌ Chưa thực hiện |
| 26 | AdaBoost | Weak Learners, trọng số mẫu; FSAM (Exponential Loss) & Margin Theory | [✅](./theory/DecisionTreeEnsemble/AdaBoost.ipynb) | [✅](./algorithms/DecisionTreeEnsemble/AdaBoost.py) | ❌ | ❌ Chưa thực hiện |
| 27 | Gradient Boosting | Pseudo-residual Fitting, Functional Gradient Descent & Shrinkage | [✅](./theory/DecisionTreeEnsemble/GradientBoosting.ipynb) | [✅](./algorithms/DecisionTreeEnsemble/GradientBoosting.py) | ❌ | ❌ Chưa thực hiện |
| 28 | Modern GBDT (XGBoost, LightGBM, CatBoost) | Second-order Split Gain, GOSS/EFB/Histogram, Ordered Boosting & Oblivious Trees | [✅](./theory/DecisionTreeEnsemble/ModernGBDT.ipynb) | [✅](./algorithms/DecisionTreeEnsemble/ModernGBDT.py) | ❌ | ❌ Chưa thực hiện |
| 29 | Stacking | Out-of-Fold Predictions, Meta-learner & Super Learner Oracle Theorem | [✅](./theory/DecisionTreeEnsemble/Stacking.ipynb) | [✅](./algorithms/DecisionTreeEnsemble/Stacking.py) | ❌ | ❌ Chưa thực hiện |
| **VIII** | **PROBABILISTIC GRAPHICAL MODELS** | | | | | |
| 30 | Hidden Markov Models (HMM) | Forward–Backward, Viterbi, Baum–Welch (EM); Semirings $(+,\times)$ vs $(\max,+)$ | [✅](./theory/GraphicalModels/HiddenMarkovModels.ipynb) | [✅](./algorithms/GraphicalModels/HiddenMarkovModels.py) | ❌ | ❌ Chưa thực hiện |
| 31 | Bayesian Networks | DAG Factorization, Conditional Independence, d-Separation & Markov Blanket | [✅](./theory/GraphicalModels/BayesianNetworks.ipynb) | [✅](./algorithms/GraphicalModels/BayesianNetworks.py) | ❌ | ❌ Chưa thực hiện |
| 32 | Belief Propagation | Factor Graphs, Sum-Product Algorithm, Loopy BP & Bethe Free Energy | [✅](./theory/GraphicalModels/BeliefPropagation.ipynb) | [✅](./algorithms/GraphicalModels/BeliefPropagation.py) | ❌ | ❌ Chưa thực hiện |
| 33 | Gaussian Process | GPR, GPC, Kernel Covariance; Weight vs Function Space & Type-II ML | [✅](./theory/GraphicalModels/GaussianProcess.ipynb) | [✅](./algorithms/GraphicalModels/GaussianProcess.py) | ❌ | ❌ Chưa thực hiện |
| **IX** | **UNSUPERVISED LEARNING — PHÂN CỤM (CLUSTERING)** | | | | | |
| 34 | Centroid & Medoid Clustering | K-Means (Lloyd, K-Means++), PAM (K-Medoids); Hard-EM Limit & Voronoi | [✅](./theory/Clustering/CentroidMedoidClustering.ipynb) | [✅](./algorithms/Clustering/CentroidMedoidClustering.py) | ❌ | ❌ Chưa thực hiện |
| 35 | Hierarchical Clustering | Agglomerative, Single/Complete/Average/Ward, Dendrogram, Lance–Williams & Ultrametric | [✅](./theory/Clustering/HierarchicalClustering.ipynb) | [✅](./algorithms/Clustering/HierarchicalClustering.py) | ❌ | ❌ Chưa thực hiện |
| 36 | Density Clustering (DBSCAN & OPTICS) | Core/Border/Noise, Reachability Distance/Plot & Density Level-Sets | [✅](./theory/Clustering/DensityClustering.ipynb) | [✅](./algorithms/Clustering/DensityClustering.py) | ❌ | ❌ Chưa thực hiện |
| 37 | Mean Shift | Kernel Density Estimation, Mean-Shift Vector & Mode-Seeking Gradient Ascent | [✅](./theory/Clustering/MeanShift.ipynb) | [✅](./algorithms/Clustering/MeanShift.py) | ❌ | ❌ Chưa thực hiện |
| 38 | Spectral Clustering | Affinity Matrix, Graph Laplacians, RatioCut/NCut & Spectral Graph Theory | [✅](./theory/Clustering/SpectralClustering.ipynb) | [✅](./algorithms/Clustering/SpectralClustering.py) | ❌ | ❌ Chưa thực hiện |
| 39 | Gaussian Mixture Model (GMM) | Soft Assignment, EM Algorithm (ELBO & KL), Singularity Collapse & BIC | [✅](./theory/Clustering/GMM.ipynb) | [✅](./algorithms/Clustering/GMM.py) | ❌ | ❌ Chưa thực hiện |
| **X** | **UNSUPERVISED LEARNING — LUẬT KẾT HỢP VÀ KHAI PHÁ MẪU** | | | | | |
| 40 | Frequent Pattern Mining | Apriori, FP-Growth, Support/Confidence/Lift; Lattice Theory & Downward Closure | [✅](./theory/AssociationAndFrequentPattern/FrequentPatternMining.ipynb) | [✅](./algorithms/AssociationAndFrequentPattern/FrequentPatternMining.py) | ❌ | ❌ Chưa thực hiện |
| **XI** | **PHÁT HIỆN BẤT THƯỜNG (ANOMALY DETECTION)** | | | | | |
| 41 | Isolation Forest | Random Partitioning, Path Length, BST Isomorphism & Swamping/Masking | [✅](./theory/AnomalyDetection/IsolationForest.ipynb) | [✅](./algorithms/AnomalyDetection/IsolationForest.py) | ❌ | ❌ Chưa thực hiện |
| 42 | Local Outlier Factor (LOF) | $k$-distance, Reachability Distance, Local Reachability Density & LOF Score | [✅](./theory/AnomalyDetection/LOF.ipynb) | [✅](./algorithms/AnomalyDetection/LOF.py) | ❌ | ❌ Chưa thực hiện |
| 43 | Robust Covariance (MCD & Elliptic Envelope) | FAST-MCD, C-step Lemma, Mahalanobis $\chi_d^2$ & Breakdown Point | [✅](./theory/AnomalyDetection/RobustCovarianceAnomaly.ipynb) | [✅](./algorithms/AnomalyDetection/RobustCovarianceAnomaly.py) | ❌ | ❌ Chưa thực hiện |
| **XII** | **GIẢM CHIỀU VÀ HỌC ĐA TẠP (DIMENSIONALITY REDUCTION)** | | | | | |
| 44 | PCA & SVD | Covariance Eigendecomposition, $A=U\Sigma V^\top$, Eckart–Young–Mirsky & PPCA | [✅](./theory/DimensionalReductionAndManifold/PCA_and_SVD.ipynb) | [✅](./algorithms/DimensionalReductionAndManifold/PCA_and_SVD.py) | ❌ | ❌ Chưa thực hiện |
| 45 | Kernel PCA | Kernel Matrix Double Centering, RKHS Covariance & Pre-image Problem | [✅](./theory/DimensionalReductionAndManifold/KernelPCA.ipynb) | [✅](./algorithms/DimensionalReductionAndManifold/KernelPCA.py) | ❌ | ❌ Chưa thực hiện |
| 46 | Classical Manifold Learning (Isomap & LLE) | Geodesic Distance, Classical MDS, Local Linear Weights & Manifold Hypothesis | [✅](./theory/DimensionalReductionAndManifold/ClassicalManifoldLearning.ipynb) | [✅](./algorithms/DimensionalReductionAndManifold/ClassicalManifoldLearning.py) | ❌ | ❌ Chưa thực hiện |
| 47 | t-SNE | Affinities, Perplexity, Crowding Problem, Student-$t$ & Asymmetric KL | [✅](./theory/DimensionalReductionAndManifold/t-SNE.ipynb) | [✅](./algorithms/DimensionalReductionAndManifold/t-SNE.py) | ❌ | ❌ Chưa thực hiện |
| 48 | UMAP | Local Riemannian Metric, Fuzzy Simplicial Set & Fuzzy Cross-Entropy | [✅](./theory/DimensionalReductionAndManifold/UMAP.ipynb) | [✅](./algorithms/DimensionalReductionAndManifold/UMAP.py) | ❌ | ❌ Chưa thực hiện |
| 49 | Non-negative Matrix Factorization (NMF) | Parts-based Representation, Multiplicative Updates (MM) & KL-Poisson Equivalence | [✅](./theory/DimensionalReductionAndManifold/NMF.ipynb) | [✅](./algorithms/DimensionalReductionAndManifold/NMF.py) | ❌ | ❌ Chưa thực hiện |
| **XIII** | **DEEP LEARNING** | | | | | |
| 50 | Feedforward Networks & Backpropagation | MLP, Dense & Activation Layers, Reverse-mode AD, Xavier/He & UAT | [✅](./theory/Deeplearning/FeedforwardAndBackprop.ipynb) | [✅](./algorithms/Deeplearning/FeedforwardAndBackprop.py) | ❌ | ❌ Chưa thực hiện |
| 51 | Regularization & Normalization Layers | Dropout (Ensemble & MC-Bayes), Batch Normalization (Lipschitz & Scale Invariance) | [✅](./theory/Deeplearning/RegularizationAndNormLayers.ipynb) | [✅](./algorithms/Deeplearning/RegularizationAndNormLayers.py) | ❌ | ❌ Chưa thực hiện |
| 52 | CNN Layers & Architecture | Conv2D, Max/Avg Pooling, Padding, UpSampling, Flatten/Reshape; Toeplitz & Equivariance | [✅](./theory/Deeplearning/CNNLayersAndArchitecture.ipynb) | [✅](./algorithms/Deeplearning/CNNLayersAndArchitecture.py) | ❌ | ❌ Chưa thực hiện |
| 53 | Recurrent Neural Networks (RNN) | RNN Cell, Hidden State, BPTT, Spectral Jacobian & Vanishing/Exploding Gradients | [✅](./theory/Deeplearning/RecurrentNeuralNetworks.ipynb) | [✅](./algorithms/Deeplearning/RecurrentNeuralNetworks.py) | ❌ | ❌ Chưa thực hiện |
| 54 | Autoencoders | Encoder–Decoder, Reconstruction Loss, Baldi–Hornik (PCA) & Bridge to VAE | [✅](./theory/Deeplearning/Autoencoders.ipynb) | [✅](./algorithms/Deeplearning/Autoencoders.py) | ❌ | ❌ Chưa thực hiện |
| 55 | Restricted Boltzmann Machine (RBM) | Energy Function, Bipartite Block Gibbs Sampling & Contrastive Divergence | [✅](./theory/Deeplearning/RestrictedBoltzmannMachine.ipynb) | [✅](./algorithms/Deeplearning/RestrictedBoltzmannMachine.py) | ❌ | ❌ Chưa thực hiện |
| 56 | Generative Adversarial Networks (GAN) | Minimax Game, Nash Equilibrium, Jensen–Shannon Divergence & WGAN Bridge | [✅](./theory/Deeplearning/GenerativeAdversarialNetworks.ipynb) | [✅](./algorithms/Deeplearning/GenerativeAdversarialNetworks.py) | ❌ | ❌ Chưa thực hiện |
| 57 | Evolutionary & Swarm Optimization | Genetic Algorithm (Schema), Neuroevolution, PSO Stability & No Free Lunch | [✅](./theory/Deeplearning/EvolutionaryAndSwarmOptimization.ipynb) | [✅](./algorithms/Deeplearning/EvolutionaryAndSwarmOptimization.py) | ❌ | ❌ Chưa thực hiện |
| **XIV** | **REINFORCEMENT LEARNING** | | | | | |
| 58 | MDP Foundations | Agent, Environment, Return, Bellman Equations & Neumann Series | [✅](./theory/ReinforcementLearning/MDPFoundations.ipynb) | [✅](./algorithms/ReinforcementLearning/MDPFoundations.py) | ❌ | ❌ Chưa thực hiện |
| 59 | Dynamic Programming RL | Value Iteration, Policy Iteration; Banach Contraction & Policy Improvement | [✅](./theory/ReinforcementLearning/DynamicProgrammingRL.ipynb) | [✅](./algorithms/ReinforcementLearning/DynamicProgrammingRL.py) | ❌ | ❌ Chưa thực hiện |
| 60 | Temporal Difference Learning | Tabular Q-Learning (Off-policy) vs SARSA (On-policy), Robbins–Monro & Maximization Bias | [✅](./theory/ReinforcementLearning/TemporalDifferenceLearning.ipynb) | [✅](./algorithms/ReinforcementLearning/TemporalDifferenceLearning.py) | ❌ | ❌ Chưa thực hiện |
| 61 | Deep Q-Network (DQN) | Experience Replay, Target Network, TD Loss & The Deadly Triad | [✅](./theory/ReinforcementLearning/DeepQNetwork.ipynb) | [✅](./algorithms/ReinforcementLearning/DeepQNetwork.py) | ❌ | ❌ Chưa thực hiện |
| **XV** | **SEMI-SUPERVISED LEARNING** | | | | | |
| 62 | Self-Training & Pseudo-labeling | Confidence Thresholding, Entropy Minimization & Confirmation Bias | [✅](./theory/Semi-Supervised/SelfTrainingAndPseudoLabeling.ipynb) | [✅](./algorithms/Semi-Supervised/SelfTrainingAndPseudoLabeling.py) | ❌ | ❌ Chưa thực hiện |
| 63 | Graph-based Semi-Supervised | Label Propagation (Harmonic Functions) & Label Spreading (Graph Tikhonov) | [✅](./theory/Semi-Supervised/GraphBasedSemiSupervised.ipynb) | [✅](./algorithms/Semi-Supervised/GraphBasedSemiSupervised.py) | ❌ | ❌ Chưa thực hiện |
| **XVI** | **MODEL EVALUATION, SELECTION VÀ INTERPRETABILITY** | | | | | |
| 64 | Model Validation | Stratified/Group K-Fold, TimeSeriesSplit, Nested CV & Bengio–Grandvalet | [✅](./theory/ModelEvaluation/ModelValidation.ipynb) | [✅](./algorithms/ModelEvaluation/ModelValidation.py) | ❌ | ❌ Chưa thực hiện |
| 65 | Hyperparameter & Bayesian Optimization | Grid vs Random Search (Effective Dim), GP Surrogate, EI & GP-UCB Regret | [✅](./theory/ModelEvaluation/HyperparameterAndBayesianOpt.ipynb) | [✅](./algorithms/ModelEvaluation/HyperparameterAndBayesianOpt.py) | ❌ | ❌ Chưa thực hiện |
| 66 | Probability Calibration | Platt Scaling, Isotonic Regression (PAVA), Proper Scoring Rules & Brier Decomposition | [✅](./theory/ModelEvaluation/ProbabilityCalibration.ipynb) | [✅](./algorithms/ModelEvaluation/ProbabilityCalibration.py) | ❌ | ❌ Chưa thực hiện |
| 67 | Model Interpretability (XAI) | Permutation Importance, LIME, SHAP (Shapley Axioms) & Off-manifold Trap | [✅](./theory/ModelEvaluation/ModelInterpretability.ipynb) | [✅](./algorithms/ModelEvaluation/ModelInterpretability.py) | ❌ | ❌ Chưa thực hiện |
| **XVII** | **LÝ THUYẾT HỌC MÁY (COMPUTATIONAL LEARNING THEORY)** | | | | | |
| 68 | PAC Learning Framework | Concentration Inequalities, Sample Complexity, VC-Dim, Rademacher & NFL | [✅](./theory/MLTheory/PACLearningFramework.ipynb) | [✅](./algorithms/MLTheory/PACLearningFramework.py) | — | 🗓️ Dự kiến |

---

## 3. Quy tắc cập nhật tiến độ

- Mỗi hàng được đánh giá độc lập theo ba hạng mục: lý thuyết, cài đặt và trực quan hóa.
- Chỉ đánh dấu `✅ Hoàn thành` khi đã hoàn tất nội dung tương ứng; đọc hoặc tham khảo mã nguồn không được tính là tự triển khai.
- Với thuật toán không cần trực quan hóa riêng, có thể đánh dấu `—` nếu đã xác định rõ việc trực quan hóa không áp dụng.
- Trạng thái tổng thể được cập nhật dựa trên tiến độ thực tế của từng hàng, không tự động chuyển thành hoàn thành khi một hạng mục đã hoàn tất.
- Thư mục `theory/` được biên tập thành 68 chủ đề liền mạch theo nhóm nền tảng toán học; thư mục `algorithms/` giữ cấu trúc module tách riêng theo từng thuật toán để thuận tiện tự cài đặt và kiểm thử.

---

## 🛠️ Hướng dẫn cài đặt (Setup)

### 1. Khởi tạo môi trường ảo

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Cài đặt thư viện

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📚 Tài liệu tham khảo chính

1. Michael J. Kearns & Umesh V. Vazirani, *An Introduction to Computational Learning Theory*, MIT Press.
2. Shai Shalev-Shwartz & Shai Ben-David, *Understanding Machine Learning: From Theory to Algorithms*, Cambridge University Press.
3. Stephen Boyd & Lieven Vandenberghe, *Convex Optimization*, Cambridge University Press.
4. Christopher M. Bishop, *Pattern Recognition and Machine Learning*, Springer.
5. Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction & Advanced Topics*, MIT Press.
6. Trevor Hastie, Robert Tibshirani & Jerome Friedman, *The Elements of Statistical Learning*, Springer.

import numpy as np


# Thuật toán Di truyền (Genetic Algorithm) tối ưu hộp đen bằng chọn lọc Tournament, lai ghép, đột biến và Elitism.
class GeneticAlgorithm:
    # Khởi tạo kích thước quần thể, số chiều gene, xác suất lai/đột biến, số cá thể ưu tú và số thế hệ.
    def __init__(self, pop_size=40, n_genes=4, crossover_rate=0.8, mutation_rate=0.15, mutation_sigma=0.2, elitism=2, generations=80, random_state=None):
        self.pop_size = pop_size
        self.n_genes = n_genes
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elitism = elitism
        self.generations = generations
        self.random_state = random_state
        self.best_individual_ = None
        self.best_fitness_ = -np.inf

    # Cực đại hóa hàm thích nghi fitness_fn(x) trong miền bounds = (low, high).
    def optimize(self, fitness_fn, bounds=(-5.0, 5.0)):
        rng = np.random.default_rng(self.random_state)
        lo, hi = bounds
        pop = rng.uniform(lo, hi, size=(self.pop_size, self.n_genes))

        for _ in range(self.generations):
            fitness = np.array([float(fitness_fn(ind)) for ind in pop])
            order = np.argsort(fitness)[::-1]
            if fitness[order[0]] > self.best_fitness_:
                self.best_fitness_ = float(fitness[order[0]])
                self.best_individual_ = pop[order[0]].copy()

            next_pop = [pop[i].copy() for i in order[: self.elitism]]
            while len(next_pop) < self.pop_size:
                p1 = pop[max(rng.integers(0, self.pop_size, size=3), key=lambda i: fitness[i])]
                p2 = pop[max(rng.integers(0, self.pop_size, size=3), key=lambda i: fitness[i])]
                if rng.random() < self.crossover_rate:
                    alpha = rng.random(self.n_genes)
                    child = alpha * p1 + (1.0 - alpha) * p2
                else:
                    child = p1.copy()
                mut_mask = rng.random(self.n_genes) < self.mutation_rate
                child[mut_mask] += rng.normal(0.0, self.mutation_sigma, size=int(np.sum(mut_mask)))
                next_pop.append(np.clip(child, lo, hi))
            pop = np.array(next_pop)
        return self.best_individual_, self.best_fitness_


# Tiến hóa Trọng số Mạng Nơ-ron (Neuroevolution) tối ưu không cần đạo hàm thông qua GeneticAlgorithm.
class Neuroevolution:
    # Khởi tạo kiến trúc mạng layer_sizes, kích thước quần thể, độ lệch đột biến và số thế hệ.
    def __init__(self, layer_sizes, pop_size=30, mutation_sigma=0.2, generations=50, random_state=None):
        self.layer_sizes = list(layer_sizes)
        self.n_params = sum(a * b + b for a, b in zip(self.layer_sizes[:-1], self.layer_sizes[1:]))
        self.ga = GeneticAlgorithm(pop_size=pop_size, n_genes=self.n_params, mutation_sigma=mutation_sigma, generations=generations, random_state=random_state)
        self.best_weights_ = None

    # Giải nén vector nhiễm sắc thể 1D thành danh sách cặp (W_l, b_l).
    def unflatten_weights(self, genome):
        weights, pos = [], 0
        for a, b in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            W = genome[pos : pos + a * b].reshape(a, b)
            pos += a * b
            bias = genome[pos : pos + b]
            pos += b
            weights.append((W, bias))
        return weights

    # Tiến hóa bộ trọng số mạng nơ-ron tối đa hóa hàm đánh giá evaluate_network_fn(weights).
    def evolve(self, evaluate_network_fn, bounds=(-2.0, 2.0)):
        best_genome, best_score = self.ga.optimize(lambda g: evaluate_network_fn(self.unflatten_weights(g)), bounds=bounds)
        self.best_weights_ = self.unflatten_weights(best_genome)
        return self.best_weights_, best_score


# Tối ưu Bầy đàn (PSO) cập nhật vận tốc theo quán tính, kinh nghiệm cá nhân và kinh nghiệm toàn cục.
class ParticleSwarmOptimizer:
    # Khởi tạo số hạt, số chiều, trọng số quán tính w, hệ số c1, c2, số vòng lặp và seed.
    def __init__(self, n_particles=30, n_dims=4, w=0.729, c1=1.494, c2=1.494, max_iters=100, random_state=None):
        self.n_particles = n_particles
        self.n_dims = n_dims
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iters = max_iters
        self.random_state = random_state
        self.gbest_pos_ = None
        self.gbest_val_ = np.inf

    # Cực tiểu hóa hàm mục tiêu objective_fn(x) trong miền bounds = (low, high).
    def minimize(self, objective_fn, bounds=(-5.0, 5.0)):
        rng = np.random.default_rng(self.random_state)
        lo, hi = bounds
        X = rng.uniform(lo, hi, size=(self.n_particles, self.n_dims))
        V = np.zeros_like(X)
        pbest = X.copy()
        pbest_val = np.array([float(objective_fn(x)) for x in X])
        best_i = int(np.argmin(pbest_val))
        self.gbest_pos_ = pbest[best_i].copy()
        self.gbest_val_ = float(pbest_val[best_i])

        for _ in range(self.max_iters):
            r1 = rng.random(X.shape)
            r2 = rng.random(X.shape)
            V = self.w * V + self.c1 * r1 * (pbest - X) + self.c2 * r2 * (self.gbest_pos_ - X)
            X = np.clip(X + V, lo, hi)
            vals = np.array([float(objective_fn(x)) for x in X])
            improved = vals < pbest_val
            pbest[improved] = X[improved]
            pbest_val[improved] = vals[improved]
            best_i = int(np.argmin(pbest_val))
            if pbest_val[best_i] < self.gbest_val_:
                self.gbest_val_ = float(pbest_val[best_i])
                self.gbest_pos_ = pbest[best_i].copy()
        return self.gbest_pos_, self.gbest_val_


if __name__ == "__main__":
    ga_x, ga_f = GeneticAlgorithm(n_genes=3, generations=60, random_state=0).optimize(lambda x: -float(np.sum((x - 1.0) ** 2)))
    pso_x, pso_f = ParticleSwarmOptimizer(n_dims=3, max_iters=80, random_state=0).minimize(lambda x: float(np.sum((x + 2.0) ** 2)))
    print("GA best:", np.round(ga_x, 3), "PSO best:", np.round(pso_x, 3))

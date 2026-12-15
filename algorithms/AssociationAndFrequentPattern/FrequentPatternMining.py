from collections import defaultdict
from itertools import combinations
import math


# Thuật toán Apriori khai phá tập phổ biến theo tầng dựa trên nguyên lý Downward Closure.
class Apriori:
    # Khởi tạo ngưỡng hỗ trợ tối thiểu min_support trong (0, 1].
    def __init__(self, min_support=0.2):
        self.min_support = min_support
        self.frequent_itemsets_ = {}

    # Sinh tập ứng viên bậc k từ tập phổ biến bậc k-1 kèm bước tỉa tập con không phổ biến.
    @staticmethod
    def _generate_candidates(prev_sets, k):
        prev_list = list(prev_sets)
        candidates = set()
        for i in range(len(prev_list)):
            for j in range(i + 1, len(prev_list)):
                union = prev_list[i] | prev_list[j]
                if len(union) == k and all(frozenset(sub) in prev_sets for sub in combinations(union, k - 1)):
                    candidates.add(union)
        return candidates

    # Khai phá toàn bộ tập phổ biến từ danh sách giao dịch.
    def fit(self, transactions):
        txs = [frozenset(t) for t in transactions]
        n = len(txs)
        min_count = math.ceil(self.min_support * n)
        counts = defaultdict(int)
        for tx in txs:
            for item in tx:
                counts[frozenset([item])] += 1

        current = {s: c / n for s, c in counts.items() if c >= min_count}
        self.frequent_itemsets_ = dict(current)
        k = 2
        while current:
            cands = self._generate_candidates(set(current.keys()), k)
            next_level = {}
            for cand in cands:
                cnt = sum(1 for tx in txs if cand.issubset(tx))
                if cnt >= min_count:
                    next_level[cand] = cnt / n
            self.frequent_itemsets_.update(next_level)
            current = next_level
            k += 1
        return self


# Nút nội bộ trên cây tiền tố FP-Tree lưu tên mục, tần suất và liên kết sang nút cùng tên.
class _FPNode:
    # Khởi tạo nút FP-Tree với tên mục, số đếm và nút cha.
    def __init__(self, item, count, parent):
        self.item = item
        self.count = count
        self.parent = parent
        self.children = {}
        self.link = None


# Thuật toán FP-Growth nén giao dịch vào cây tiền tố FP-Tree và khai phá đệ quy không cần sinh ứng viên.
class FPGrowth:
    # Khởi tạo ngưỡng hỗ trợ tối thiểu min_support.
    def __init__(self, min_support=0.2):
        self.min_support = min_support
        self.frequent_itemsets_ = {}

    # Xây dựng cây FP-Tree và Header Table từ danh sách cặp (giao_dịch, trọng_số).
    @staticmethod
    def _build_tree(weighted_txs, min_count):
        counts = defaultdict(int)
        for tx, w in weighted_txs:
            for item in tx:
                counts[item] += w
        freq = {it: c for it, c in counts.items() if c >= min_count}
        if not freq:
            return None, {}
        header = {it: [c, None] for it, c in freq.items()}
        root = _FPNode(None, 0, None)
        for tx, w in weighted_txs:
            ordered = sorted([it for it in tx if it in freq], key=lambda x: (-freq[x], str(x)))
            node = root
            for it in ordered:
                if it in node.children:
                    node.children[it].count += w
                else:
                    child = _FPNode(it, w, node)
                    node.children[it] = child
                    if header[it][1] is None:
                        header[it][1] = child
                    else:
                        cur = header[it][1]
                        while cur.link is not None:
                            cur = cur.link
                        cur.link = child
                node = node.children[it]
        return root, header

    # Khai phá đệ quy Conditional FP-Tree theo thứ tự tần suất tăng dần trong Header Table.
    def _mine(self, header, min_count, prefix, out):
        for item, (cnt, node) in sorted(header.items(), key=lambda kv: kv[1][0]):
            new_prefix = prefix | frozenset([item])
            out[new_prefix] = cnt
            cond_txs = []
            cur = node
            while cur is not None:
                path = []
                p = cur.parent
                while p is not None and p.item is not None:
                    path.append(p.item)
                    p = p.parent
                if path:
                    cond_txs.append((path, cur.count))
                cur = cur.link
            _, cond_header = self._build_tree(cond_txs, min_count)
            if cond_header:
                self._mine(cond_header, min_count, new_prefix, out)

    # Khai phá toàn bộ tập phổ biến từ danh sách giao dịch bằng FP-Growth.
    def fit(self, transactions):
        n = len(transactions)
        min_count = math.ceil(self.min_support * n)
        _, header = self._build_tree([(list(set(t)), 1) for t in transactions], min_count)
        raw_counts = {}
        if header:
            self._mine(header, min_count, frozenset(), raw_counts)
        self.frequent_itemsets_ = {k: v / n for k, v in raw_counts.items()}
        return self


# Bộ sinh luật kết hợp (A -> B) từ tập phổ biến kèm các chỉ số Support, Confidence và Lift.
class AssociationRuleGenerator:
    # Khởi tạo ngưỡng tin cậy tối thiểu và ngưỡng Lift tối thiểu.
    def __init__(self, min_confidence=0.6, min_lift=1.0):
        self.min_confidence = min_confidence
        self.min_lift = min_lift

    # Trích xuất danh sách luật kết hợp thỏa ngưỡng từ từ điển tập phổ biến.
    def generate(self, frequent_itemsets):
        rules = []
        for itemset, sup_ab in frequent_itemsets.items():
            if len(itemset) < 2:
                continue
            for r in range(1, len(itemset)):
                for ant in combinations(itemset, r):
                    ant_set = frozenset(ant)
                    cons_set = itemset - ant_set
                    conf = sup_ab / frequent_itemsets[ant_set]
                    lift = conf / frequent_itemsets[cons_set]
                    if conf >= self.min_confidence and lift >= self.min_lift:
                        rules.append({
                            "antecedent": ant_set,
                            "consequent": cons_set,
                            "support": sup_ab,
                            "confidence": conf,
                            "lift": lift,
                        })
        return sorted(rules, key=lambda r: (r["lift"], r["confidence"]), reverse=True)


if __name__ == "__main__":
    txs = [["milk", "bread", "butter"], ["milk", "bread"], ["milk", "eggs"], ["bread", "butter"], ["milk", "bread", "butter", "eggs"]]
    ap = Apriori(0.4).fit(txs)
    fp = FPGrowth(0.4).fit(txs)
    print("Apriori == FPGrowth:", ap.frequent_itemsets_ == fp.frequent_itemsets_, "rules:", len(AssociationRuleGenerator(0.6).generate(fp.frequent_itemsets_)))

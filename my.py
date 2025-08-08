# apriori_core.py
from collections import defaultdict, Counter
import matplotlib.pyplot as plt

# helper to get initial item frequencies

def init_candidates(data, total_tx, min_sup):
    count = defaultdict(int)
    for row in data:
        for val in row:
            count[val] += 1

    c1 = []
    c1_sup = {}
    for k in sorted(count):
        sup = count[k] / total_tx
        if sup >= min_sup:
            c1.append(frozenset([k]))
            c1_sup[frozenset([k])] = count[k]

    return c1, c1_sup, count

# generate cands from prev Lk

def next_candidates(prev, k):
    out = []
    for i in range(len(prev)):
        for j in range(i+1, len(prev)):
            one = list(prev[i])
            two = list(prev[j])
            one.sort()
            two.sort()
            if one[:k-2] == two[:k-2]:
                comb = frozenset(prev[i] | prev[j])
                out.append(comb)
    return sorted(set(out))

# keep candidates that meet minsup

def prune(data_set, cands, total_tx, min_sup):
    sup_count = defaultdict(int)
    for row in data_set:
        for c in cands:
            if c.issubset(row):
                sup_count[c] += 1

    Lk = []
    Lk_sup = {}
    for cand in sorted(sup_count):
        sup = sup_count[cand] / total_tx
        if sup >= min_sup:
            Lk.append(cand)
            Lk_sup[cand] = sup_count[cand]

    return Lk, Lk_sup

# plot figures

def plot_itemset_levels(levels):
    counts = [len(lvl) for lvl in levels]
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(counts) + 1), counts, marker='o')
    plt.title('Number of Frequent Itemsets per Level')
    plt.xlabel('Itemset Size (k)')
    plt.ylabel('Number of Frequent Itemsets')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('freq_itemsets_per_level.png')
    plt.close()

    most_common = Counter({i+1: count for i, count in enumerate(counts)}).most_common(1)
    if most_common:
        level, count = most_common[0]
        print(f"Most frequent itemsets are of size {level} with {count} itemsets.")

def plot_top_items(count_dict, top_n=20):
    top_items = Counter(count_dict).most_common(top_n)
    items = [item for item, _ in top_items]
    freqs = [freq for _, freq in top_items]
    plt.figure(figsize=(10, 6))
    plt.bar(items, freqs, color='skyblue')
    plt.title(f'Top {top_n} Most Frequent Items')
    plt.xlabel('Items')
    plt.ylabel('Frequency')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('most_frequent_items.png')
    plt.close()

# main apriori function

def apriori(data, min_sup):
    cleaned = list(map(set, data))
    total_tx = float(len(cleaned))

    L1, all_sups, count_dict = init_candidates(data, total_tx, min_sup)
    all_L = [L1]
    k = 2

    while True:
        print(f"iter {k-1}, {len(all_L[-1])} candidates")
        ck = next_candidates(all_L[-1], k)
        if not ck:
            break
        Lk, supK = prune(cleaned, ck, total_tx, min_sup)
        if not Lk:
            break
        all_L.append(Lk)
        all_sups.update(supK)
        k += 1

    L_out = [sorted([tuple(sorted(i)) for i in level]) for level in all_L]
    sup_out = {tuple(sorted(k)): v for k, v in all_sups.items()}

    print(f"done after {k-2} iters")
    plot_itemset_levels(all_L)
    plot_top_items(count_dict)
    return L_out, sup_out
import math
import numpy as np
from collections import defaultdict
import os
import shutil
import csv
import hypergraph
import hrw

def calc_NRMSE(true_value: float, est_lst: list):

    return math.sqrt(np.average([math.pow((float(est_lst[i])/true_value)-1, 2) for i in range(0, len(est_lst))]))

def calc_L1_dist(true_dist: dict, est_dist: dict):
    l1_dist = 0
    for k in true_dist:
        l1_dist += math.fabs(true_dist[k] - est_dist.get(k, 0))

    return l1_dist

def calc_NRMSE_for_dist(true_dist: dict, est_lst: list):

    return math.sqrt(np.average([math.pow(calc_L1_dist(true_dist, est_lst[i]), 2) for i in range(0, len(est_lst))]))

def calc_l1_distance(true_dist, sampling_lst):
    sample_dist = defaultdict(float)
    for x in sampling_lst:
        v, m = x[0], x[2]
        sample_dist[(v, m)] += 1

    for (v, m) in sample_dist:
        sample_dist[(v, m)] = float(sample_dist[(v, m)]) / len(sampling_lst)

    return sum([math.fabs(true_dist[(v, m)] - sample_dist.get((v, m), 0)) for (v, m) in true_dist])

# Evaluation of number of queries
def sim_1(hypergraph_name: str, min_r:int, max_r: int, num_runs: int):

    num_queries_to_nodes = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    num_queries_to_hyperedges = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    H = hypergraph.read_hypergraph(hypergraph_name)

    for i in range(num_runs):

        sampling_lst, queried_node, queried_hyperedge = hrw.projected_random_walk(H, max_r)

        for r in range(min_r, max_r + 1, 10):

            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'PRW')
            num_queries_to_nodes['PRW'][r].append(n_q_v)
            num_queries_to_hyperedges['PRW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.Carletti_random_walk(H, max_r)

        for r in range(min_r, max_r + 1, 10):

            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'CRW')
            num_queries_to_nodes['CRW'][r].append(n_q_v)
            num_queries_to_hyperedges['CRW'][r].append(n_q_e)

        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])
        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'HORW')
            num_queries_to_nodes['HORW'][r].append(n_q_v)
            num_queries_to_hyperedges['HORW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'NBHORW')
            num_queries_to_nodes['NBHORW'][r].append(n_q_v)
            num_queries_to_hyperedges['NBHORW'][r].append(n_q_e)

    for rw in ["PRW", "CRW", "HORW", 'NBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_nodes_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_nodes[rw][r]))]) + "\n")

    for rw in ["PRW", "CRW", "HORW", 'NBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_hyperedges[rw][r]))]) + "\n")

    return

def _calc_num_queries_strict(sampling_lst: list, hrw_: str):
    queried_nodes = set()
    queried_hyperedges = set()

    if hrw_ in {'PRW', 'CRW'}:
        for x in sampling_lst:
            queried_nodes.add(x[0])
            for m in x[1]:
                queried_hyperedges.add(m)
    elif hrw_ in {'HORW', 'NBHORW'}:
        for x in sampling_lst:
            queried_nodes.add(x[0])
            queried_hyperedges.add(x[2])
    else:
        raise ValueError("ERROR: given random walk is not supported.")

    return len(queried_nodes), len(queried_hyperedges)

# Strict evaluation of number of queries (unique queried nodes/hyperedges)
def sim_1_strict(hypergraph_name: str, min_r:int, max_r: int, num_runs: int):

    num_queries_to_nodes = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    num_queries_to_hyperedges = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    H = hypergraph.read_hypergraph(hypergraph_name)

    for i in range(num_runs):

        sampling_lst, queried_node, queried_hyperedge = hrw.projected_random_walk(H, max_r)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'PRW')
            num_queries_to_nodes['PRW'][r].append(n_q_v)
            num_queries_to_hyperedges['PRW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.Carletti_random_walk(H, max_r)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'CRW')
            num_queries_to_nodes['CRW'][r].append(n_q_v)
            num_queries_to_hyperedges['CRW'][r].append(n_q_e)

        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])
        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'HORW')
            num_queries_to_nodes['HORW'][r].append(n_q_v)
            num_queries_to_hyperedges['HORW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'NBHORW')
            num_queries_to_nodes['NBHORW'][r].append(n_q_v)
            num_queries_to_hyperedges['NBHORW'][r].append(n_q_e)

    for rw in ["PRW", "CRW", "HORW", 'NBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_nodes_" + rw + "_strict.txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_nodes[rw][r]))]) + "\n")

    for rw in ["PRW", "CRW", "HORW", 'NBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_" + rw + "_strict.txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_hyperedges[rw][r]))]) + "\n")

    return

# Evaluation of average node degree estimator
def sim_2(hypergraph_name: str, min_r:int, max_r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)

    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_val = np.average([len(H.elist[v]) for v in H.V])

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_node_degree_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_node_degree_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

    with open("./results/" + hypergraph_name + "_average_node_degree_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_average_node_degree_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of node degree distribution estimator
def sim_3(hypergraph_name: str, min_r: int, max_r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)

    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_dist = H.node_degree_distribution(func='prob')

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.node_degree_dist_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.node_degree_dist_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

    with open("./results/" + hypergraph_name + "_node_degree_dist_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_node_degree_dist_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of average hyperedge size estimator
def sim_4(hypergraph_name: str, min_r:int, max_r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_val = np.average([len(H.E[m]) for m in range(0, H.M)])

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_hyperedge_size_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_hyperedge_size_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

    with open("./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of hyperedge size distribution estimator
def sim_5(hypergraph_name: str, min_r: int, max_r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_dist = H.hyperedge_size_distribution(func='prob')

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of node degree distribution estimator by node degree
def sim_6(hypergraph_name: str, r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)

    true_dist = H.node_degree_distribution(func='prob')
    node_degree_set = set(list(true_dist.keys()))
    est_lst = {k: [] for k in node_degree_set}
    est_lst_ = {k: [] for k in node_degree_set}

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.node_degree_dist_estimator(sampling_lst[:r])
        for k in node_degree_set:
            est_lst[k].append(x.get(k, 0.0))

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.node_degree_dist_estimator(sampling_lst[:r])
        for k in node_degree_set:
            est_lst_[k].append(x.get(k, 0.0))

    with open("./results/" + hypergraph_name + "_node_degree_dist_by_k_nrmse_horw.txt", mode='w') as f:
        for k in node_degree_set:
            nrmse = calc_NRMSE(true_dist[k], est_lst[k])
            f.write(",".join([str(k), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_node_degree_dist_by_k_nrmse_nbhorw.txt", mode='w') as f:
        for k in node_degree_set:
            nrmse = calc_NRMSE(true_dist[k], est_lst_[k])
            f.write(",".join([str(k), str(nrmse)]) + "\n")

    return

# Evaluation of hyperedge size distribution estimator by hyperedge size
def sim_7(hypergraph_name: str, r: int, num_runs: int):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)

    true_dist = H.hyperedge_size_distribution(func='prob')
    hyperedge_size_set = set(list(true_dist.keys()))
    est_lst = {s: [] for s in hyperedge_size_set}
    est_lst_ = {s: [] for s in hyperedge_size_set}

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
        for s in hyperedge_size_set:
            est_lst[s].append(x.get(s, 0.0))

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
        for s in hyperedge_size_set:
            est_lst_[s].append(x.get(s, 0.0))

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_by_s_nrmse_horw.txt", mode='w') as f:
        for s in hyperedge_size_set:
            nrmse = calc_NRMSE(true_dist[s], est_lst[s])
            f.write(",".join([str(s), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_by_s_nrmse_nbhorw.txt", mode='w') as f:
        for s in hyperedge_size_set:
            nrmse = calc_NRMSE(true_dist[s], est_lst_[s])
            f.write(",".join([str(s), str(nrmse)]) + "\n")

    return

# Evaluation of sample repeated ratio
def sim_8(hypergraph_name: str, min_r:int, max_r: int, num_runs: int, repeat_l: int = 2):
    # repeat_l=2 is more informative for node revisits in the current walk implementation.

    node_sample_repeated_ratio = {
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    hyperedge_sample_repeated_ratio = {
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    H = hypergraph.read_hypergraph(hypergraph_name)

    for i in range(num_runs):

        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            r_v, r_e = hrw.sample_repeated_ratio(sampling_lst[:r], 'HORW', l=repeat_l)
            node_sample_repeated_ratio['HORW'][r].append(r_v)
            hyperedge_sample_repeated_ratio['HORW'][r].append(r_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            r_v, r_e = hrw.sample_repeated_ratio(sampling_lst[:r], 'NBHORW', l=repeat_l)
            node_sample_repeated_ratio['NBHORW'][r].append(r_v)
            hyperedge_sample_repeated_ratio['NBHORW'][r].append(r_e)

    for rw in ["HORW", 'NBHORW']:
        with open("./results/" + hypergraph_name + "_node_sample_repeated_ratio_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(node_sample_repeated_ratio[rw][r]))]) + "\n")

    for rw in ["HORW", 'NBHORW']:
        with open("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(hyperedge_sample_repeated_ratio[rw][r]))]) + "\n")

    return

def _acc_at_k(pred_topk: list, true_topk: list, k: int):
    if k <= 0:
        return 0.0
    return float(len(set(pred_topk) & set(true_topk))) / k

def _f1_at_k(pred_topk: list, true_topk: list):
    pred_set = set(pred_topk)
    true_set = set(true_topk)
    if len(pred_set) == 0 and len(true_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(true_set) == 0:
        return 0.0
    tp = float(len(pred_set & true_set))
    precision = tp / len(pred_set)
    recall = tp / len(true_set)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)

def _read_series(path: str):
    with open(path, mode='r') as f:
        d = {}
        for line in f.readlines():
            x, y = line.strip().split(",")
            d[int(x)] = float(y)
    return d

def _read_ci_series(path: str):
    with open(path, mode='r') as f:
        d = {}
        for line in f.readlines():
            x, lo, hi = line.strip().split(",")
            d[int(x)] = (float(lo), float(hi))
    return d

def _min_max_normalize(values: dict):
    if len(values) == 0:
        return {}
    xs = list(values.values())
    mn, mx = min(xs), max(xs)
    if mx - mn == 0:
        return {k: 0.0 for k in values}
    return {k: (values[k] - mn) / (mx - mn) for k in values}

def _joint_min_max_normalize(values_a: dict, values_b: dict):
    keys = sorted(list(set(values_a.keys()) & set(values_b.keys())))
    if len(keys) == 0:
        return {}, {}

    all_vals = [values_a[k] for k in keys] + [values_b[k] for k in keys]
    mn, mx = min(all_vals), max(all_vals)
    if mx - mn == 0:
        return ({k: 0.0 for k in keys}, {k: 0.0 for k in keys})

    a_norm = {k: (values_a[k] - mn) / (mx - mn) for k in keys}
    b_norm = {k: (values_b[k] - mn) / (mx - mn) for k in keys}
    return a_norm, b_norm

def _ci_bounds(xs: list, alpha: float = 0.05):
    if len(xs) == 0:
        return 0.0, 0.0
    lo = float(np.percentile(xs, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(xs, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi

def sim_9_vital_node_identification(hypergraph_name: str,
                                    min_r: int,
                                    max_r: int,
                                    num_runs: int,
                                    k: int = 100,
                                    importance_mode: str = 'degree',
                                    edge_weight: str = 'inverse_size'):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    true_topk = H.topk_ground_truth(k, mode=importance_mode, edge_weight=edge_weight)

    acc = {
        'horw': {r: [] for r in range(min_r, max_r + 1, 10)},
        'nbhorw': {r: [] for r in range(min_r, max_r + 1, 10)},
    }
    f1 = {
        'horw': {r: [] for r in range(min_r, max_r + 1, 10)},
        'nbhorw': {r: [] for r in range(min_r, max_r + 1, 10)},
    }
    coverage = {
        'horw': {r: [] for r in range(min_r, max_r + 1, 10)},
        'nbhorw': {r: [] for r in range(min_r, max_r + 1, 10)},
    }
    topk_samples = {
        'horw': {r: [] for r in range(min_r, max_r + 1, 10)},
        'nbhorw': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst_h, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        sampling_lst_n, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            score_h = hrw.sampled_node_importance(sampling_lst_h[:r], mode=importance_mode, edge_weight=edge_weight)
            score_n = hrw.sampled_node_importance(sampling_lst_n[:r], mode=importance_mode, edge_weight=edge_weight)
            topk_h = hrw.topk_nodes(score_h, k)
            topk_n = hrw.topk_nodes(score_n, k)

            acc['horw'][r].append(_acc_at_k(topk_h, true_topk, k))
            acc['nbhorw'][r].append(_acc_at_k(topk_n, true_topk, k))
            f1['horw'][r].append(_f1_at_k(topk_h, true_topk))
            f1['nbhorw'][r].append(_f1_at_k(topk_n, true_topk))

            node_cov_h, edge_cov_h = hrw.coverage_ratio(sampling_lst_h[:r], H)
            node_cov_n, edge_cov_n = hrw.coverage_ratio(sampling_lst_n[:r], H)
            coverage['horw'][r].append(0.5 * (node_cov_h + edge_cov_h))
            coverage['nbhorw'][r].append(0.5 * (node_cov_n + edge_cov_n))

            topk_samples['horw'][r].append(topk_h)
            topk_samples['nbhorw'][r].append(topk_n)

    instability = {
        'horw': {r: hrw.topk_jaccard_stability(topk_samples['horw'][r]) for r in range(min_r, max_r + 1, 10)},
        'nbhorw': {r: hrw.topk_jaccard_stability(topk_samples['nbhorw'][r]) for r in range(min_r, max_r + 1, 10)},
    }

    metric_ci = {
        'topk_acc': acc,
        'topk_f1': f1,
        'coverage': coverage,
    }

    for rw in ['horw', 'nbhorw']:
        with open("./results/" + hypergraph_name + "_topk_acc_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(acc[rw][r]))]) + "\n")
        with open("./results/" + hypergraph_name + "_topk_f1_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(f1[rw][r]))]) + "\n")
        with open("./results/" + hypergraph_name + "_instability_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(instability[rw][r])]) + "\n")
        with open("./results/" + hypergraph_name + "_coverage_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(coverage[rw][r]))]) + "\n")
        for metric_name, metric_data in metric_ci.items():
            with open("./results/" + hypergraph_name + "_" + metric_name + "_" + rw + "_ci.txt", mode='w') as f:
                for r in range(min_r, max_r + 1, 10):
                    lo, hi = _ci_bounds(metric_data[rw][r])
                    f.write(",".join([str(r), str(lo), str(hi)]) + "\n")

    return

def sim_10_composite_phi(hypergraph_name: str,
                         min_r: int,
                         max_r: int,
                         alpha: float = 1.0,
                         beta: float = 1.0,
                         gamma: float = 1.0,
                         nrmse_metric: str = 'node_degree_dist'):
    nrmse_path = {
        'node_degree_dist': (
            "./results/" + hypergraph_name + "_node_degree_dist_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_node_degree_dist_nrmse_nbhorw.txt"
        ),
        'hyperedge_size_dist': (
            "./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_nbhorw.txt"
        ),
        'average_node_degree': (
            "./results/" + hypergraph_name + "_average_node_degree_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_average_node_degree_nrmse_nbhorw.txt"
        ),
        'average_hyperedge_size': (
            "./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_nbhorw.txt"
        ),
    }

    if nrmse_metric not in nrmse_path:
        raise ValueError("ERROR: given nrmse_metric is not supported.")

    acc_h = _read_series("./results/" + hypergraph_name + "_topk_acc_horw.txt")
    acc_n = _read_series("./results/" + hypergraph_name + "_topk_acc_nbhorw.txt")
    instab_h = _read_series("./results/" + hypergraph_name + "_instability_horw.txt")
    instab_n = _read_series("./results/" + hypergraph_name + "_instability_nbhorw.txt")
    nrmse_h = _read_series(nrmse_path[nrmse_metric][0])
    nrmse_n = _read_series(nrmse_path[nrmse_metric][1])

    rs = [r for r in range(min_r, max_r + 1, 10) if r in acc_h and r in acc_n and r in instab_h and r in instab_n and r in nrmse_h and r in nrmse_n]
    if len(rs) == 0:
        raise ValueError("ERROR: no overlapping r values found. Run sim_9 first and ensure NRMSE files exist.")

    # Joint normalization across HORW and NBHORW makes phi_h and phi_nb directly comparable.
    acc_h_n, acc_n_n = _joint_min_max_normalize({r: acc_h[r] for r in rs}, {r: acc_n[r] for r in rs})
    nrmse_h_n, nrmse_n_n = _joint_min_max_normalize({r: nrmse_h[r] for r in rs}, {r: nrmse_n[r] for r in rs})
    instab_h_n, instab_n_n = _joint_min_max_normalize({r: instab_h[r] for r in rs}, {r: instab_n[r] for r in rs})

    phi_h = {r: alpha * acc_h_n[r] - beta * nrmse_h_n[r] - gamma * instab_h_n[r] for r in rs}
    phi_n = {r: alpha * acc_n_n[r] - beta * nrmse_n_n[r] - gamma * instab_n_n[r] for r in rs}

    with open("./results/" + hypergraph_name + "_phi_horw.txt", mode='w') as f:
        for r in rs:
            f.write(",".join([str(r), str(phi_h[r])]) + "\n")

    with open("./results/" + hypergraph_name + "_phi_nbhorw.txt", mode='w') as f:
        for r in rs:
            f.write(",".join([str(r), str(phi_n[r])]) + "\n")

    return

def _ensure_nrmse_metric(hypergraph_name: str, min_r: int, max_r: int, num_runs: int, nrmse_metric: str):
    if nrmse_metric == 'node_degree_dist':
        sim_3(hypergraph_name, min_r, max_r, num_runs)
    elif nrmse_metric == 'hyperedge_size_dist':
        sim_5(hypergraph_name, min_r, max_r, num_runs)
    elif nrmse_metric == 'average_node_degree':
        sim_2(hypergraph_name, min_r, max_r, num_runs)
    elif nrmse_metric == 'average_hyperedge_size':
        sim_4(hypergraph_name, min_r, max_r, num_runs)
    else:
        raise ValueError("ERROR: given nrmse_metric is not supported.")
    return

def run_mainline_pipeline(hypergraph_name: str,
                          min_r: int,
                          max_r: int,
                          num_runs: int,
                          k: int = 100,
                          importance_mode: str = 'degree',
                          edge_weight: str = 'inverse_size',
                          alpha: float = 1.0,
                          beta: float = 1.0,
                          gamma: float = 1.0,
                          nrmse_metric: str = 'node_degree_dist',
                          repeat_l: int = 2):
    # Mainline pipeline for the core paper story:
    # nominal query cost, strict unique-exposure cost, repeat ratio,
    # vital-node metrics, and composite phi.
    sim_1(hypergraph_name, min_r, max_r, num_runs)
    sim_1_strict(hypergraph_name, min_r, max_r, num_runs)
    sim_8(hypergraph_name, min_r, max_r, num_runs, repeat_l=repeat_l)
    sim_9_vital_node_identification(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=k,
        importance_mode=importance_mode,
        edge_weight=edge_weight
    )
    _ensure_nrmse_metric(hypergraph_name, min_r, max_r, num_runs, nrmse_metric)
    sim_10_composite_phi(
        hypergraph_name,
        min_r,
        max_r,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        nrmse_metric=nrmse_metric
    )
    return

def export_mainline_summary(hypergraph_name: str, min_r: int, max_r: int):
    rs = list(range(min_r, max_r + 1, 10))

    acc_h = _read_series("./results/" + hypergraph_name + "_topk_acc_horw.txt")
    acc_n = _read_series("./results/" + hypergraph_name + "_topk_acc_nbhorw.txt")
    acc_h_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_acc_horw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_acc_horw_ci.txt") else {}
    acc_n_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_acc_nbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_acc_nbhorw_ci.txt") else {}
    f1_h = _read_series("./results/" + hypergraph_name + "_topk_f1_horw.txt")
    f1_n = _read_series("./results/" + hypergraph_name + "_topk_f1_nbhorw.txt")
    f1_h_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_f1_horw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_f1_horw_ci.txt") else {}
    f1_n_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_f1_nbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_f1_nbhorw_ci.txt") else {}
    instab_h = _read_series("./results/" + hypergraph_name + "_instability_horw.txt")
    instab_n = _read_series("./results/" + hypergraph_name + "_instability_nbhorw.txt")
    cov_h = _read_series("./results/" + hypergraph_name + "_coverage_horw.txt")
    cov_n = _read_series("./results/" + hypergraph_name + "_coverage_nbhorw.txt")
    cov_h_ci = _read_ci_series("./results/" + hypergraph_name + "_coverage_horw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_coverage_horw_ci.txt") else {}
    cov_n_ci = _read_ci_series("./results/" + hypergraph_name + "_coverage_nbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_coverage_nbhorw_ci.txt") else {}
    phi_h = _read_series("./results/" + hypergraph_name + "_phi_horw.txt")
    phi_n = _read_series("./results/" + hypergraph_name + "_phi_nbhorw.txt")
    qn_h_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_HORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_nodes_HORW.txt") else {}
    qn_n_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_NBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_nodes_NBHORW.txt") else {}
    qe_h_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_HORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_HORW.txt") else {}
    qe_n_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_NBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_NBHORW.txt") else {}
    qn_h = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_HORW_strict.txt")
    qn_n = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_NBHORW_strict.txt")
    qe_h = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_HORW_strict.txt")
    qe_n = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_NBHORW_strict.txt")
    repn_h = _read_series("./results/" + hypergraph_name + "_node_sample_repeated_ratio_HORW.txt")
    repn_n = _read_series("./results/" + hypergraph_name + "_node_sample_repeated_ratio_NBHORW.txt")
    repe_h = _read_series("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_HORW.txt")
    repe_n = _read_series("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_NBHORW.txt")

    out_path = "./results/" + hypergraph_name + "_mainline_summary.csv"
    header = ",".join([
        "r",
        "acc_horw", "acc_nbhorw",
        "acc_horw_ci_low", "acc_horw_ci_high",
        "acc_nbhorw_ci_low", "acc_nbhorw_ci_high",
        "f1_horw", "f1_nbhorw",
        "f1_horw_ci_low", "f1_horw_ci_high",
        "f1_nbhorw_ci_low", "f1_nbhorw_ci_high",
        "instability_horw", "instability_nbhorw",
        "coverage_horw", "coverage_nbhorw",
        "coverage_horw_ci_low", "coverage_horw_ci_high",
        "coverage_nbhorw_ci_low", "coverage_nbhorw_ci_high",
        "phi_horw", "phi_nbhorw",
        "query_nodes_horw_nominal", "query_nodes_nbhorw_nominal",
        "query_hyperedges_horw_nominal", "query_hyperedges_nbhorw_nominal",
        "query_nodes_horw_strict", "query_nodes_nbhorw_strict",
        "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict",
        "node_repeat_horw", "node_repeat_nbhorw",
        "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw"
    ])

    with open(out_path, mode='w') as f:
        f.write(header + "\n")
        for r in rs:
            row = [
                r,
                acc_h.get(r, ""), acc_n.get(r, ""),
                acc_h_ci.get(r, ("", ""))[0], acc_h_ci.get(r, ("", ""))[1],
                acc_n_ci.get(r, ("", ""))[0], acc_n_ci.get(r, ("", ""))[1],
                f1_h.get(r, ""), f1_n.get(r, ""),
                f1_h_ci.get(r, ("", ""))[0], f1_h_ci.get(r, ("", ""))[1],
                f1_n_ci.get(r, ("", ""))[0], f1_n_ci.get(r, ("", ""))[1],
                instab_h.get(r, ""), instab_n.get(r, ""),
                cov_h.get(r, ""), cov_n.get(r, ""),
                cov_h_ci.get(r, ("", ""))[0], cov_h_ci.get(r, ("", ""))[1],
                cov_n_ci.get(r, ("", ""))[0], cov_n_ci.get(r, ("", ""))[1],
                phi_h.get(r, ""), phi_n.get(r, ""),
                qn_h_nom.get(r, ""), qn_n_nom.get(r, ""),
                qe_h_nom.get(r, ""), qe_n_nom.get(r, ""),
                qn_h.get(r, ""), qn_n.get(r, ""),
                qe_h.get(r, ""), qe_n.get(r, ""),
                repn_h.get(r, ""), repn_n.get(r, ""),
                repe_h.get(r, ""), repe_n.get(r, ""),
            ]
            f.write(",".join([str(x) for x in row]) + "\n")

    return

def _safe_tag(s: str):
    return str(s).replace(".", "p").replace("-", "m").replace(" ", "_")

def _snapshot_outputs(hypergraph_name: str, tag: str):
    base = "./results/"
    tag = _safe_tag(tag)
    files = [
        f"{hypergraph_name}_topk_acc_horw.txt",
        f"{hypergraph_name}_topk_acc_nbhorw.txt",
        f"{hypergraph_name}_topk_acc_horw_ci.txt",
        f"{hypergraph_name}_topk_acc_nbhorw_ci.txt",
        f"{hypergraph_name}_topk_f1_horw.txt",
        f"{hypergraph_name}_topk_f1_nbhorw.txt",
        f"{hypergraph_name}_topk_f1_horw_ci.txt",
        f"{hypergraph_name}_topk_f1_nbhorw_ci.txt",
        f"{hypergraph_name}_instability_horw.txt",
        f"{hypergraph_name}_instability_nbhorw.txt",
        f"{hypergraph_name}_coverage_horw.txt",
        f"{hypergraph_name}_coverage_nbhorw.txt",
        f"{hypergraph_name}_coverage_horw_ci.txt",
        f"{hypergraph_name}_coverage_nbhorw_ci.txt",
        f"{hypergraph_name}_phi_horw.txt",
        f"{hypergraph_name}_phi_nbhorw.txt",
        f"{hypergraph_name}_mainline_summary.csv",
    ]
    for fn in files:
        src = base + fn
        if os.path.isfile(src):
            dst = base + fn.replace(".txt", f"_{tag}.txt").replace(".csv", f"_{tag}.csv")
            shutil.copyfile(src, dst)

def _read_mainline_summary_csv(path: str):
    rows = []
    with open(path, mode='r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {}
            for k, v in row.items():
                if v == "":
                    parsed[k] = None
                elif k == "r":
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows

def _mean(xs: list):
    if len(xs) == 0:
        return 0.0
    return float(np.average(xs))

def export_dataset_structure(hypergraph_name: str):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    profile = H.structural_profile()
    if len(profile) == 0:
        raise ValueError("ERROR: structural profile is empty.")

    csv_path = "./results/" + hypergraph_name + "_structure_profile.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in profile.items():
            writer.writerow([k, v])

    txt_path = "./results/" + hypergraph_name + "_structure_profile.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Structural profile for {hypergraph_name}\n")
        for k, v in profile.items():
            f.write(f"- {k}: {v}\n")
    return

def _metric_diff(row: dict, horw_col: str, nb_col: str, higher_is_better: bool = True):
    horw_v = row.get(horw_col)
    nb_v = row.get(nb_col)
    if horw_v is None or nb_v is None:
        return 0.0
    return (nb_v - horw_v) if higher_is_better else (horw_v - nb_v)

def _overall_advantage_stats(rows: list, horw_col: str, nb_col: str, higher_is_better: bool = True):
    diffs = [_metric_diff(row, horw_col, nb_col, higher_is_better=higher_is_better) for row in rows]
    wins = sum(1 for x in diffs if x > 0)
    ties = sum(1 for x in diffs if x == 0)
    losses = sum(1 for x in diffs if x < 0)
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_advantage": _mean(diffs),
        "max_advantage": max(diffs) if diffs else 0.0,
        "min_advantage": min(diffs) if diffs else 0.0,
    }

def _moving_average(values: list, window: int):
    if window <= 1 or len(values) == 0:
        return list(values)
    out = []
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out.append(_mean(values[lo:hi]))
    return out

def _find_regime_segments(rs: list, diffs: list, smooth_window: int = 5, eps: float = 1e-6):
    if len(rs) == 0:
        return []

    smoothed = _moving_average(diffs, smooth_window)
    states = []
    for x in smoothed:
        if x > eps:
            states.append("NBHORW_better")
        elif x < -eps:
            states.append("HORW_better")
        else:
            states.append("balanced")

    segments = []
    start = 0
    for i in range(1, len(rs)):
        if states[i] != states[i - 1]:
            segments.append({
                "start_r": rs[start],
                "end_r": rs[i - 1],
                "state": states[start],
                "idx_start": start,
                "idx_end": i - 1,
            })
            start = i

    segments.append({
        "start_r": rs[start],
        "end_r": rs[-1],
        "state": states[start],
        "idx_start": start,
        "idx_end": len(rs) - 1,
    })
    return segments

def _segment_rows(rows: list, start_idx: int, end_idx: int):
    return rows[start_idx:end_idx + 1]

def _driver_scores(rows: list):
    metric_specs = [
        ("accuracy", "acc_horw", "acc_nbhorw", True),
        ("f1", "f1_horw", "f1_nbhorw", True),
        ("coverage", "coverage_horw", "coverage_nbhorw", True),
        ("instability", "instability_horw", "instability_nbhorw", False),
        ("node_repeat", "node_repeat_horw", "node_repeat_nbhorw", False),
        ("hyperedge_repeat", "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw", False),
        ("query_nodes_strict", "query_nodes_horw_strict", "query_nodes_nbhorw_strict", False),
        ("query_hyperedges_strict", "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict", False),
    ]

    scores = []
    for label, horw_col, nb_col, higher_is_better in metric_specs:
        diffs = [_metric_diff(row, horw_col, nb_col, higher_is_better=higher_is_better) for row in rows]
        magnitude_base = _mean([
            abs((row.get(horw_col) or 0.0)) + abs((row.get(nb_col) or 0.0))
            for row in rows
        ]) / 2.0
        scale = magnitude_base if magnitude_base > 1e-12 else 1.0
        score = _mean(diffs) / scale
        scores.append((label, score))

    scores.sort(key=lambda x: abs(x[1]), reverse=True)
    return scores

def _top_driver_text(rows: list, top_n: int = 3):
    label_map = {
        "accuracy": "accuracy",
        "f1": "F1",
        "coverage": "coverage",
        "instability": "stability",
        "node_repeat": "node deduplication",
        "hyperedge_repeat": "hyperedge deduplication",
        "query_nodes_strict": "node strict query cost",
        "query_hyperedges_strict": "hyperedge strict query cost",
    }

    pos = []
    neg = []
    for label, score in _driver_scores(rows):
        if score > 0:
            pos.append(label_map[label])
        elif score < 0:
            neg.append(label_map[label])

    pos = pos[:top_n]
    neg = neg[:top_n]
    return pos, neg

def analyze_mainline_patterns(hypergraph_name: str, min_r: int, max_r: int):
    summary_path = "./results/" + hypergraph_name + "_mainline_summary.csv"
    rows = [row for row in _read_mainline_summary_csv(summary_path) if min_r <= row["r"] <= max_r]
    if len(rows) == 0:
        raise ValueError("ERROR: no rows found in mainline summary for the given budget range.")

    metric_specs = [
        ("acc", "acc_horw", "acc_nbhorw", True),
        ("f1", "f1_horw", "f1_nbhorw", True),
        ("instability", "instability_horw", "instability_nbhorw", False),
        ("coverage", "coverage_horw", "coverage_nbhorw", True),
        ("phi", "phi_horw", "phi_nbhorw", True),
        ("query_nodes_strict", "query_nodes_horw_strict", "query_nodes_nbhorw_strict", False),
        ("query_hyperedges_strict", "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict", False),
        ("node_repeat", "node_repeat_horw", "node_repeat_nbhorw", False),
        ("hyperedge_repeat", "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw", False),
    ]

    csv_path = "./results/" + hypergraph_name + "_pattern_analysis.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "wins_nbhorw", "ties", "wins_horw", "mean_nb_advantage", "max_nb_advantage", "min_nb_advantage"])
        for name, horw_col, nb_col, higher_is_better in metric_specs:
            stats = _overall_advantage_stats(rows, horw_col, nb_col, higher_is_better=higher_is_better)
            writer.writerow([
                name,
                stats["wins"],
                stats["ties"],
                stats["losses"],
                stats["mean_advantage"],
                stats["max_advantage"],
                stats["min_advantage"],
            ])

    txt_path = "./results/" + hypergraph_name + "_pattern_analysis.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Pattern analysis for {hypergraph_name} (r in [{min_r}, {max_r}])\n")
        f.write("Metric, win-counts, and mean NBHORW advantage over HORW are listed below.\n")
        f.write("Note: nominal query cost follows the original query-count definition; strict query cost measures unique exposure cost.\n\n")
        for name, horw_col, nb_col, higher_is_better in metric_specs:
            stats = _overall_advantage_stats(rows, horw_col, nb_col, higher_is_better=higher_is_better)
            f.write(
                f"- {name}: NBHORW wins {stats['wins']}/{len(rows)} points, "
                f"ties {stats['ties']}, HORW wins {stats['losses']}; "
                f"mean advantage = {stats['mean_advantage']:.6f}\n"
            )

    return

def analyze_budget_regimes(hypergraph_name: str,
                           min_r: int,
                           max_r: int,
                           primary_metric: str = "phi",
                           smooth_window: int = 5,
                           eps: float = 1e-6):
    summary_path = "./results/" + hypergraph_name + "_mainline_summary.csv"
    rows = [row for row in _read_mainline_summary_csv(summary_path) if min_r <= row["r"] <= max_r]
    if len(rows) == 0:
        raise ValueError("ERROR: no rows found in mainline summary for the given budget range.")

    metric_map = {
        "phi": ("phi_horw", "phi_nbhorw", True),
        "acc": ("acc_horw", "acc_nbhorw", True),
        "f1": ("f1_horw", "f1_nbhorw", True),
        "coverage": ("coverage_horw", "coverage_nbhorw", True),
        "instability": ("instability_horw", "instability_nbhorw", False),
    }
    if primary_metric not in metric_map:
        raise ValueError("ERROR: unsupported primary_metric.")

    horw_col, nb_col, higher_is_better = metric_map[primary_metric]
    rs = [row["r"] for row in rows]
    diffs = [_metric_diff(row, horw_col, nb_col, higher_is_better=higher_is_better) for row in rows]
    segments = _find_regime_segments(rs, diffs, smooth_window=smooth_window, eps=eps)

    csv_path = "./results/" + hypergraph_name + "_budget_regimes.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "primary_metric", "regime_id", "start_r", "end_r", "state",
            "mean_phi_adv", "mean_acc_adv", "mean_coverage_adv",
            "mean_instability_adv", "mean_query_edge_adv", "mean_repeat_edge_adv",
            "positive_drivers", "negative_drivers"
        ])
        for idx, seg in enumerate(segments, start=1):
            seg_rows = _segment_rows(rows, seg["idx_start"], seg["idx_end"])
            pos, neg = _top_driver_text(seg_rows)
            writer.writerow([
                primary_metric,
                idx,
                seg["start_r"],
                seg["end_r"],
                seg["state"],
                _overall_advantage_stats(seg_rows, "phi_horw", "phi_nbhorw", True)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "acc_horw", "acc_nbhorw", True)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "coverage_horw", "coverage_nbhorw", True)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "instability_horw", "instability_nbhorw", False)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict", False)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw", False)["mean_advantage"],
                "|".join(pos),
                "|".join(neg),
            ])

    txt_path = "./results/" + hypergraph_name + "_budget_mechanism.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Budget-regime mechanism analysis for {hypergraph_name}\n")
        f.write(f"Primary metric: {primary_metric}; smooth_window={smooth_window}; eps={eps}\n\n")
        if len(segments) == 1:
            f.write("A single dominant regime is detected across the full budget range.\n\n")
        for idx, seg in enumerate(segments, start=1):
            seg_rows = _segment_rows(rows, seg["idx_start"], seg["idx_end"])
            pos, neg = _top_driver_text(seg_rows)
            f.write(
                f"Regime {idx}: r={seg['start_r']} to {seg['end_r']} -> {seg['state']}\n"
            )
            f.write(
                f"  Mean NB advantage: phi={_overall_advantage_stats(seg_rows, 'phi_horw', 'phi_nbhorw', True)['mean_advantage']:.6f}, "
                f"acc={_overall_advantage_stats(seg_rows, 'acc_horw', 'acc_nbhorw', True)['mean_advantage']:.6f}, "
                f"coverage={_overall_advantage_stats(seg_rows, 'coverage_horw', 'coverage_nbhorw', True)['mean_advantage']:.6f}\n"
            )
            f.write(
                f"  Mean NB savings/improvements: instability={_overall_advantage_stats(seg_rows, 'instability_horw', 'instability_nbhorw', False)['mean_advantage']:.6f}, "
                f"hyperedge_repeat={_overall_advantage_stats(seg_rows, 'hyperedge_repeat_horw', 'hyperedge_repeat_nbhorw', False)['mean_advantage']:.6f}\n"
            )
            f.write(
                f"  Main positive drivers for NBHORW: {', '.join(pos) if pos else 'none'}\n"
            )
            f.write(
                f"  Main negative drivers for NBHORW: {', '.join(neg) if neg else 'none'}\n\n"
            )

    return

def run_explanatory_analysis(hypergraph_name: str,
                             min_r: int,
                             max_r: int,
                             primary_metric: str = "phi",
                             smooth_window: int = 5,
                             eps: float = 1e-6):
    export_dataset_structure(hypergraph_name)
    analyze_mainline_patterns(hypergraph_name, min_r, max_r)
    analyze_budget_regimes(
        hypergraph_name,
        min_r,
        max_r,
        primary_metric=primary_metric,
        smooth_window=smooth_window,
        eps=eps,
    )
    return

def analyze_importance_consistency(hypergraph_name: str,
                                   k: int,
                                   importance_settings: list,
                                   min_r: int,
                                   max_r: int):
    rows_out = []
    txt_path = "./results/" + hypergraph_name + f"_importance_consistency_k{k}.txt"
    csv_path = "./results/" + hypergraph_name + f"_importance_consistency_k{k}.csv"

    for mode, edge_weight in importance_settings:
        tag = _safe_tag(f"imp_{mode}_{edge_weight}_k{k}")
        path = "./results/" + hypergraph_name + "_mainline_summary_" + tag + ".csv"
        if not os.path.isfile(path):
            continue
        rows = [row for row in _read_mainline_summary_csv(path) if min_r <= row["r"] <= max_r]
        if len(rows) == 0:
            continue
        acc_stats = _overall_advantage_stats(rows, "acc_horw", "acc_nbhorw", True)
        f1_stats = _overall_advantage_stats(rows, "f1_horw", "f1_nbhorw", True)
        phi_stats = _overall_advantage_stats(rows, "phi_horw", "phi_nbhorw", True)
        rows_out.append({
            "mode": mode,
            "edge_weight": edge_weight,
            "acc_wins_nb": acc_stats["wins"],
            "f1_wins_nb": f1_stats["wins"],
            "phi_wins_nb": phi_stats["wins"],
            "mean_acc_adv": acc_stats["mean_advantage"],
            "mean_f1_adv": f1_stats["mean_advantage"],
            "mean_phi_adv": phi_stats["mean_advantage"],
        })

    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "edge_weight", "acc_wins_nb", "f1_wins_nb", "phi_wins_nb", "mean_acc_adv", "mean_f1_adv", "mean_phi_adv"])
        for row in rows_out:
            writer.writerow([
                row["mode"], row["edge_weight"], row["acc_wins_nb"], row["f1_wins_nb"],
                row["phi_wins_nb"], row["mean_acc_adv"], row["mean_f1_adv"], row["mean_phi_adv"]
            ])

    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Importance-consistency analysis for {hypergraph_name}, k={k}\n")
        f.write("This report checks whether the relative advantage of NBHORW is robust across node-importance definitions.\n\n")
        for row in rows_out:
            f.write(
                f"- mode={row['mode']}, edge_weight={row['edge_weight']}: "
                f"NB wins acc on {row['acc_wins_nb']} points, "
                f"F1 on {row['f1_wins_nb']} points, "
                f"phi on {row['phi_wins_nb']} points; "
                f"mean acc adv={row['mean_acc_adv']:.6f}, "
                f"mean phi adv={row['mean_phi_adv']:.6f}\n"
            )
    return

def ensure_mainline_prerequisites(hypergraph_name: str, min_r: int, max_r: int, num_runs: int, repeat_l: int = 2):
    sim_1(hypergraph_name, min_r, max_r, num_runs)
    sim_1_strict(hypergraph_name, min_r, max_r, num_runs)
    sim_8(hypergraph_name, min_r, max_r, num_runs, repeat_l=repeat_l)
    sim_3(hypergraph_name, min_r, max_r, num_runs)
    return

def run_k_sensitivity(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    num_runs: int,
    k_values: list,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    nrmse_metric: str = "node_degree_dist",
    importance_mode: str = "degree",
    edge_weight: str = "inverse_size",
):
    for k in k_values:
        sim_9_vital_node_identification(
            hypergraph_name,
            min_r,
            max_r,
            num_runs,
            k=k,
            importance_mode=importance_mode,
            edge_weight=edge_weight,
        )
        sim_10_composite_phi(
            hypergraph_name,
            min_r,
            max_r,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nrmse_metric=nrmse_metric,
        )
        export_mainline_summary(hypergraph_name, min_r, max_r)
        _snapshot_outputs(hypergraph_name, f"k{k}")
    return

def run_importance_ablation(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    num_runs: int,
    k: int,
    importance_settings: list,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    nrmse_metric: str = "node_degree_dist",
):
    # importance_settings example:
    # [('degree', 'inverse_size'), ('weighted', 'inverse_size'), ('weighted', 'size')]
    for mode, edge_weight in importance_settings:
        sim_9_vital_node_identification(
            hypergraph_name,
            min_r,
            max_r,
            num_runs,
            k=k,
            importance_mode=mode,
            edge_weight=edge_weight,
        )
        sim_10_composite_phi(
            hypergraph_name,
            min_r,
            max_r,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nrmse_metric=nrmse_metric,
        )
        export_mainline_summary(hypergraph_name, min_r, max_r)
        _snapshot_outputs(hypergraph_name, f"imp_{mode}_{edge_weight}_k{k}")
    return

def run_phi_weight_sweep(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    num_runs: int,
    k: int,
    weight_sets: list,
    nrmse_metric: str = "node_degree_dist",
    importance_mode: str = "degree",
    edge_weight: str = "inverse_size",
):
    # weight_sets example:
    # [(1.0,1.0,1.0), (2.0,1.0,1.0), (1.0,2.0,1.0), (1.0,1.0,2.0)]
    sim_9_vital_node_identification(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=k,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
    )
    for alpha, beta, gamma in weight_sets:
        sim_10_composite_phi(
            hypergraph_name,
            min_r,
            max_r,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nrmse_metric=nrmse_metric,
        )
        export_mainline_summary(hypergraph_name, min_r, max_r)
        _snapshot_outputs(hypergraph_name, f"phi_k{k}_a{alpha}_b{beta}_g{gamma}")
    return

import importlib
import time
from pathlib import Path
import sys
import os
if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[1]
else:
    cwd = Path.cwd().resolve()
    ROOT = cwd.parent if cwd.name == "final_all_datasets" else cwd
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import sim


# ============================
# Final experiment config
# ============================
DATASETS = [
    "mag-geology",
    "mag-history",
    "dblp",
    "amazon",
    "stack-overflow",
]

MIN_R = 100
MAX_R = 1000
NUM_RUNS = 30
K = 100

IMPORTANCE_MODE = "degree"
EDGE_WEIGHT = "inverse_size"
NRMSE_METRIC = "node_degree_dist"
REPEAT_L = 2

ALPHA = 1.0
BETA = 1.0
GAMMA = 1.0

IMPORTANCE_SETTINGS = [
    ("degree", "inverse_size"),
    ("weighted", "inverse_size"),
    ("weighted", "size"),
]


def log(msg: str):
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def ensure_project_root():
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    if not results_dir.exists():
        raise FileNotFoundError(f"results directory not found: {results_dir}")
    return root


def run_one_dataset(dataset: str):
    start = time.time()
    log(f"START dataset={dataset}")

    importlib.reload(sim)

    log(f"{dataset}: run_mainline_pipeline")
    sim.run_mainline_pipeline(
        dataset,
        min_r=MIN_R,
        max_r=MAX_R,
        num_runs=NUM_RUNS,
        k=K,
        importance_mode=IMPORTANCE_MODE,
        edge_weight=EDGE_WEIGHT,
        alpha=ALPHA,
        beta=BETA,
        gamma=GAMMA,
        nrmse_metric=NRMSE_METRIC,
        repeat_l=REPEAT_L,
    )

    log(f"{dataset}: export_mainline_summary")
    sim.export_mainline_summary(dataset, MIN_R, MAX_R)

    log(f"{dataset}: run_explanatory_analysis")
    sim.run_explanatory_analysis(
        dataset,
        MIN_R,
        MAX_R,
        primary_metric="phi",
        smooth_window=5,
        eps=1e-4,
    )

    log(f"{dataset}: run_importance_ablation")
    sim.run_importance_ablation(
        dataset,
        MIN_R,
        MAX_R,
        NUM_RUNS,
        k=K,
        importance_settings=IMPORTANCE_SETTINGS,
        alpha=ALPHA,
        beta=BETA,
        gamma=GAMMA,
        nrmse_metric=NRMSE_METRIC,
    )

    log(f"{dataset}: analyze_importance_consistency")
    sim.analyze_importance_consistency(
        dataset,
        k=K,
        importance_settings=IMPORTANCE_SETTINGS,
        min_r=MIN_R,
        max_r=MAX_R,
    )

    elapsed = time.time() - start
    log(f"END dataset={dataset}, elapsed={elapsed / 60.0:.2f} min")


def main():
    root = ensure_project_root()
    log(f"Project root: {root}")
    log(
        "Config: "
        f"min_r={MIN_R}, max_r={MAX_R}, num_runs={NUM_RUNS}, "
        f"k={K}, importance_mode={IMPORTANCE_MODE}, edge_weight={EDGE_WEIGHT}, "
        f"alpha={ALPHA}, beta={BETA}, gamma={GAMMA}, nrmse_metric={NRMSE_METRIC}"
    )

    total_start = time.time()
    for dataset in DATASETS:
        run_one_dataset(dataset)

    total_elapsed = time.time() - total_start
    log(f"ALL DONE, total_elapsed={total_elapsed / 3600.0:.2f} h")


if __name__ == "__main__":
    main()

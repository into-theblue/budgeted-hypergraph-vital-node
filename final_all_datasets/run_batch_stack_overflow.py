import importlib
import time
import shutil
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
import plot_mainline_figures

DATASET = "stack-overflow"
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

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def archive_results():
    results_dir = ROOT / "results"
    target_dir = results_dir / "final_stack_overflow"
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in results_dir.iterdir():
        if path.is_file() and path.name.startswith(DATASET + "_"):
            shutil.copy2(path, target_dir / path.name)

def generate_and_archive_figures():
    target_dir = ROOT / "results" / "final_stack_overflow"
    plot_mainline_figures.generate_figures_for_datasets([DATASET], output_dir=str(target_dir), prefix=DATASET)

def main():
    start = time.time()
    importlib.reload(sim)
    log(f"START {DATASET}")
    sim.run_mainline_pipeline(DATASET, MIN_R, MAX_R, NUM_RUNS, k=K, importance_mode=IMPORTANCE_MODE, edge_weight=EDGE_WEIGHT, alpha=ALPHA, beta=BETA, gamma=GAMMA, nrmse_metric=NRMSE_METRIC, repeat_l=REPEAT_L)
    sim.export_mainline_summary(DATASET, MIN_R, MAX_R)
    sim.run_explanatory_analysis(DATASET, MIN_R, MAX_R, primary_metric="phi", smooth_window=5, eps=1e-4)
    sim.run_importance_ablation(DATASET, MIN_R, MAX_R, NUM_RUNS, k=K, importance_settings=IMPORTANCE_SETTINGS, alpha=ALPHA, beta=BETA, gamma=GAMMA, nrmse_metric=NRMSE_METRIC)
    sim.analyze_importance_consistency(DATASET, k=K, importance_settings=IMPORTANCE_SETTINGS, min_r=MIN_R, max_r=MAX_R)
    archive_results()
    generate_and_archive_figures()
    log(f"END {DATASET}, elapsed={((time.time()-start)/60.0):.2f} min")

if __name__ == "__main__":
    main()

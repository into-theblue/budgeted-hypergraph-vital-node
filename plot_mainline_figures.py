import csv
import os
from typing import Dict, List, Tuple


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def read_summary(dataset: str) -> List[Dict[str, float]]:
    path = os.path.join(RESULTS_DIR, f"{dataset}_mainline_summary.csv")
    rows: List[Dict[str, float]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {k: (int(v) if k == "r" else float(v)) for k, v in row.items()}
            rows.append(parsed)
    return rows


def _min_max(values: List[float]) -> Tuple[float, float]:
    mn, mx = min(values), max(values)
    if mn == mx:
        return mn - 1.0, mx + 1.0
    return mn, mx


def _polyline(points: List[Tuple[float, float]], color: str, width: int = 2) -> str:
    coord_str = " ".join([f"{x:.2f},{y:.2f}" for x, y in points])
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="{coord_str}" />'


def _text(x: float, y: float, s: str, size: int = 13, anchor: str = "start", weight: str = "normal") -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
        f'font-family="Arial, sans-serif" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
    )


def _panel_svg(
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    r_values: List[int],
    h_values: List[float],
    n_values: List[float],
) -> str:
    pad_l, pad_r, pad_t, pad_b = 55.0, 18.0, 28.0, 35.0
    px0, py0 = x0 + pad_l, y0 + pad_t
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    y_min, y_max = _min_max(h_values + n_values)
    x_min, x_max = float(min(r_values)), float(max(r_values))

    def sx(v: float) -> float:
        return px0 + (v - x_min) * pw / (x_max - x_min)

    def sy(v: float) -> float:
        return py0 + ph - (v - y_min) * ph / (y_max - y_min)

    h_points = [(sx(r), sy(v)) for r, v in zip(r_values, h_values)]
    n_points = [(sx(r), sy(v)) for r, v in zip(r_values, n_values)]

    parts = []
    parts.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" fill="white" stroke="#dddddd"/>')
    parts.append(_text(x0 + w / 2, y0 + 18, title, size=14, anchor="middle", weight="bold"))

    parts.append(f'<line x1="{px0:.2f}" y1="{py0 + ph:.2f}" x2="{px0 + pw:.2f}" y2="{py0 + ph:.2f}" stroke="#333"/>')
    parts.append(f'<line x1="{px0:.2f}" y1="{py0:.2f}" x2="{px0:.2f}" y2="{py0 + ph:.2f}" stroke="#333"/>')

    for t in [0.0, 0.5, 1.0]:
        yv = y_min + (y_max - y_min) * t
        yy = sy(yv)
        parts.append(f'<line x1="{px0:.2f}" y1="{yy:.2f}" x2="{px0 + pw:.2f}" y2="{yy:.2f}" stroke="#eeeeee"/>')
        parts.append(_text(px0 - 8, yy + 4, f"{yv:.4g}", size=11, anchor="end"))

    for rv in [r_values[0], r_values[len(r_values) // 2], r_values[-1]]:
        xx = sx(float(rv))
        parts.append(f'<line x1="{xx:.2f}" y1="{py0:.2f}" x2="{xx:.2f}" y2="{py0 + ph:.2f}" stroke="#f2f2f2"/>')
        parts.append(_text(xx, py0 + ph + 18, str(rv), size=11, anchor="middle"))

    parts.append(_polyline(h_points, "#1f77b4"))
    parts.append(_polyline(n_points, "#d62728"))
    return "\n".join(parts)


def save_metric_svg(
    datasets: List[str],
    horw_key: str,
    nbhorw_key: str,
    title: str,
    filename: str,
    output_dir: str = FIGURES_DIR,
):
    width = max(420, 700 * len(datasets))
    height = 460
    panel_w = (width - 60) / len(datasets)
    x_start = 20
    y_start = 45

    svg_parts = []
    svg_parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    svg_parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    svg_parts.append(_text(width / 2, 28, title, size=18, anchor="middle", weight="bold"))
    svg_parts.append(_text(60, 420, "Budget r", size=12))

    # legend
    svg_parts.append('<line x1="1120" y1="24" x2="1160" y2="24" stroke="#1f77b4" stroke-width="3"/>')
    svg_parts.append(_text(1168, 28, "HO-RW", size=12))
    svg_parts.append('<line x1="1240" y1="24" x2="1280" y2="24" stroke="#d62728" stroke-width="3"/>')
    svg_parts.append(_text(1288, 28, "NB-HO-RW", size=12))

    for i, ds in enumerate(datasets):
        rows = read_summary(ds)
        r_values = [int(x["r"]) for x in rows]
        h_values = [float(x[horw_key]) for x in rows]
        n_values = [float(x[nbhorw_key]) for x in rows]
        x0 = x_start + i * panel_w
        svg_parts.append(_panel_svg(x0, y_start, panel_w - 20, 360, ds, r_values, h_values, n_values))

    svg_parts.append("</svg>")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(svg_parts))
    return out_path


def generate_figures_for_datasets(datasets: List[str], output_dir: str = FIGURES_DIR, prefix: str = ""):
    outputs = []
    pfx = f"{prefix}_" if prefix else ""
    outputs.append(
        save_metric_svg(
            datasets,
            "acc_horw",
            "acc_nbhorw",
            "Acc@K vs Sampling Budget",
            f"{pfx}acc_at_k.svg",
            output_dir=output_dir,
        )
    )
    outputs.append(
        save_metric_svg(
            datasets,
            "coverage_horw",
            "coverage_nbhorw",
            "Coverage vs Sampling Budget",
            f"{pfx}coverage.svg",
            output_dir=output_dir,
        )
    )
    outputs.append(
        save_metric_svg(
            datasets,
            "hyperedge_repeat_horw",
            "hyperedge_repeat_nbhorw",
            "Hyperedge Repeat Ratio vs Sampling Budget",
            f"{pfx}hyperedge_repeat_ratio.svg",
            output_dir=output_dir,
        )
    )
    outputs.append(
        save_metric_svg(
            datasets,
            "query_hyperedges_horw_strict",
            "query_hyperedges_nbhorw_strict",
            "Strict Hyperedge Query Cost vs Sampling Budget",
            f"{pfx}query_hyperedges_strict.svg",
            output_dir=output_dir,
        )
    )
    return outputs


def main():
    datasets = ["dblp", "amazon"]
    outputs = generate_figures_for_datasets(datasets, output_dir=FIGURES_DIR)

    print("Generated figures:")
    for p in outputs:
        print(p)


if __name__ == "__main__":
    main()

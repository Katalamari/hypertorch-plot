from pathlib import Path
import numpy as np
import pandas as pd

from hypertorch.train.plot import LogParser
from hypertorch.train.plot.heatmap_plotter import HeatmapPlotter


def create_sample_composite_csv(csv_path: Path) -> None:
    """Generate a realistic multi-dataset, multi-model, multi-seed composite CSV."""
    rng = np.random.default_rng(42)

    datasets = ["cora", "citeseer", "pubmed", "dblp"]
    models = ["gcn", "hgnnp", "hypergcn_fast", "hnhn", "mlp"]
    seeds = [0, 1, 2]

    model_bias = {
        "gcn": 0.00,
        "hgnnp": 0.04,
        "hypergcn_fast": 0.06,
        "hnhn": 0.02,
        "mlp": -0.07,
    }
    dataset_base_auc = {
        "cora": 0.84,
        "citeseer": 0.78,
        "pubmed": 0.89,
        "dblp": 0.81,
    }

    rows: list[dict[str, object]] = []
    for ds in datasets:
        for model in models:
            # Leave one cell missing to preview the gray "—" placeholder
            if model == "mlp" and ds == "dblp":
                continue

            for run_idx in seeds:
                auc = float(
                    np.clip(
                        dataset_base_auc[ds] + model_bias[model] + rng.normal(0.0, 0.012),
                        0.50,
                        0.99,
                    )
                )
                acc = float(np.clip(auc - 0.05 + rng.normal(0.0, 0.015), 0.45, 0.98))
                ap = float(np.clip(auc + 0.02 + rng.normal(0.0, 0.010), 0.50, 0.99))
                loss = float(np.clip(1.15 - auc + rng.normal(0.0, 0.025), 0.05, 1.50))

                rows.append(
                    {
                        "dataset": ds,
                        "model_name": model,
                        "model_run": run_idx,
                        "epoch": 10,
                        "step": 200,
                        "test/auc": auc,
                        "test/accuracy": acc,
                        "test/avg_precision": ap,
                        "test/loss": loss,
                    }
                )

    pd.DataFrame(rows).to_csv(csv_path, index=False)


def main() -> None:
    out_root = Path("heatmap_demo_output")
    col_norm_dir = out_root / "column_normalized"
    global_dir = out_root / "global_scale"
    col_norm_dir.mkdir(parents=True, exist_ok=True)
    global_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_root / "sample_merged_results.csv"
    create_sample_composite_csv(csv_path)

    parser = LogParser(out_root)
    parsed_runs = parser.parse_path(csv_path)
    print(f"Parsed {len(parsed_runs)} runs from {csv_path}")

    col_plotter = HeatmapPlotter(normalize_columns=True, show_std=True)
    saved_col = col_plotter.plot(
        parsed_runs,
        metric_names=["auc", "accuracy", "avg_precision", "loss"],
        output_dir=col_norm_dir,
        create_subfolder=False,
    )

    global_plotter = HeatmapPlotter(normalize_columns=False, show_std=True)
    saved_global = global_plotter.plot(
        parsed_runs,
        metric_names=["auc", "accuracy", "avg_precision", "loss"],
        output_dir=global_dir,
        create_subfolder=False,
    )

    print("Generated plots:")
    for path in saved_col + saved_global:
        print(f"  - {path.resolve()}")


if __name__ == "__main__":
    main()

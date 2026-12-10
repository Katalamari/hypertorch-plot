from collections.abc import Callable, Sequence
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

from hypertorch.train.plot.plot_utils import (
    calculate_grid_dims,
    clean_experiment_name,
    fetch_last_split_value,
    format_label,
    normalize_metrics,
    resolve_dest_dir,
    resolve_model_group,
    resolve_plots_dir,
    resolve_run_naming,
    resolve_split_with_fallback,
    resolve_target_metrics,
    validate_metrics_list,
)
from hypertorch.train.plot.plotter import Plotter
from hypertorch.types.parsed_metrics import ParsedMetrics


class HeatmapPlotter(Plotter):
    """Renders cross-dataset Model x Dataset benchmark heatmaps with multi-seed aggregation."""

    PRIMARY_SPLIT: str = "test"
    FALLBACK_SPLIT: str = "val"
    GENERIC_DIR_PATTERN: re.Pattern[str] = re.compile(
        r"^(?:logs?|experiments?|runs?|outputs?|results?|checkpoints?|plots?|version_\d+|\d{4}-\d{2}-\d{2}.*)$",
        re.IGNORECASE,
    )
    DEFAULT_LOWER_IS_BETTER: tuple[str, ...] = (
        "loss",
        "ece",
        "brier",
        "mae",
        "rmse",
        "fnr",
        "fpr",
    )

    def __init__(
        self,
        datasets: Sequence[str] | None = None,
        normalize_columns: bool = True,
        show_std: bool = True,
        lower_is_better: Sequence[str] = DEFAULT_LOWER_IS_BETTER,
        group_fn: Callable[[ParsedMetrics], tuple[str, str]] | None = None,
    ) -> None:
        """
        Initialize HeatmapPlotter.

        Args:
            datasets: Optional sequence of known dataset names to match against run names/paths.
            normalize_columns: Whether to normalize cell color intensity per dataset column.
            show_std: Whether to include `±std` beneath the mean when multiple seeds exist.
            lower_is_better: Metric name substrings for which lower values represent better scores.
            group_fn: Optional callable returning `(model_name, dataset_name)` per ParsedMetrics.
        """
        super().__init__()
        self.datasets: tuple[str, ...] = tuple(datasets) if datasets is not None else ()
        self.normalize_columns: bool = normalize_columns
        self.show_std: bool = show_std
        self.lower_is_better: tuple[str, ...] = tuple(s.lower() for s in lower_is_better)
        self.group_fn = group_fn

    def _resolve_model_and_dataset(
        self,
        parsed: ParsedMetrics,
        fallback_idx: int,
    ) -> tuple[str, str]:
        """Resolve canonical `(model_name, dataset_name)` labels from a ParsedMetrics run."""
        if self.group_fn is not None:
            return self.group_fn(parsed)

        cleaned = resolve_model_group(parsed, fallback_idx)
        path_parts = list(parsed.experiment_dir.parts) if parsed.experiment_dir is not None else []

        # 1. Explicit dataset list provided by user
        if self.datasets:
            matched_ds = self._match_known_dataset(cleaned, path_parts)
            if matched_ds is not None:
                ds_pattern = re.compile(
                    rf"(?:^|[_/-]){re.escape(matched_ds)}(?=$|[_/-])",
                    re.IGNORECASE,
                )
                model_name = ds_pattern.sub("", cleaned).strip("_-/\\") or cleaned
                return model_name, matched_ds

        # 2. Infer dataset from non-generic parent directory (e.g. logs/cora/0_gcn_seed1/...)
        if parsed.experiment_dir is not None:
            for parent in (parsed.experiment_dir.parent, parsed.experiment_dir.parent.parent):
                if (
                    parent.name
                    and clean_experiment_name(parent.name) != cleaned
                    and not self.GENERIC_DIR_PATTERN.match(parent.name)
                ):
                    return cleaned, parent.name

        # 3. Infer "{model}_{dataset}" from cleaned run name
        if "_" in cleaned:
            model_part, ds_part = cleaned.rsplit("_", 1)
            if model_part and ds_part:
                return model_part, ds_part

        return cleaned, "default"

    def _match_known_dataset(self, cleaned_name: str, path_parts: list[str]) -> str | None:
        """Match any configured dataset name against cleaned run name or path segments."""
        for ds in sorted(self.datasets, key=len, reverse=True):
            ds_re = re.compile(rf"(?:^|[_/-]){re.escape(ds)}(?=$|[_/-])", re.IGNORECASE)
            if ds_re.search(cleaned_name) or any(ds.lower() == p.lower() for p in path_parts):
                return ds
        return None

    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        """
        Render and save cross-dataset Model x Dataset heatmaps for the test split (fallback: val).

        Args:
            metrics: Single ParsedMetrics or sequence of multi-dataset/multi-seed metrics.
            metric_names: Optional subset of metric variables to plot.
            output_dir: Optional destination path for plot outputs.
            create_subfolder: Whether to save inside a 'plots' subfolder.

        Returns:
            saved_plots: List containing the path to the saved heatmap grid PNG, or empty list.

        Raises:
            ImportError: If matplotlib is not installed.
        """
        plt = self._init_charting()
        metrics_list = normalize_metrics(metrics)
        validate_metrics_list(metrics_list)

        targets = resolve_target_metrics(metrics_list, metric_names)
        if not targets:
            return []

        split_name, matrix_data, model_order, dataset_order = self._resolve_split_data(
            metrics_list, targets
        )
        if not matrix_data:
            return []

        if len(dataset_order) < 2:
            warnings.warn(
                "HeatmapPlotter is designed for cross-dataset comparisons, but fewer than 2 "
                "datasets were detected.",
                category=UserWarning,
                stacklevel=2,
            )

        plots_dir = resolve_plots_dir(metrics_list, output_dir, create_subfolder)
        is_multi_model = len(model_order) > 1
        title_prefix, suffix = resolve_run_naming(is_multi_model, model_order[0])
        dest_dir = resolve_dest_dir(
            plots_dir=plots_dir,
            is_multi=len(metrics_list) > 1,
            total_runs=len(metrics_list),
            create_subfolder=create_subfolder,
        )

        out_path = self._render_heatmap_grid(
            targets=targets,
            matrix_data=matrix_data,
            model_order=model_order,
            dataset_order=dataset_order,
            split_name=split_name,
            title_prefix=title_prefix,
            suffix=suffix,
            dest_dir=dest_dir,
            plt=plt,
        )
        return [out_path]

    def _resolve_split_data(
        self,
        metrics_list: list[ParsedMetrics],
        targets: list[str],
    ) -> tuple[str, dict[str, dict[tuple[str, str], list[float]]], list[str], list[str]]:
        """Collect `(model, dataset)` seed lists from test split, falling back to val."""
        split_name, (matrix_data, model_order, dataset_order) = resolve_split_with_fallback(
            lambda split: self._collect_split_data(metrics_list, targets, split),
            self.PRIMARY_SPLIT,
            self.FALLBACK_SPLIT,
            is_empty=lambda res: not bool(res[0]),
        )
        return split_name, matrix_data, model_order, dataset_order

    def _collect_split_data(
        self,
        metrics_list: list[ParsedMetrics],
        targets: list[str],
        split_name: str,
    ) -> tuple[dict[str, dict[tuple[str, str], list[float]]], list[str], list[str]]:
        """Aggregate final metric scores per `(model, dataset)` pair across seeds."""
        grouped: dict[str, dict[tuple[str, str], list[float]]] = {m: {} for m in targets}
        model_order: list[str] = []
        dataset_order: list[str] = []

        for idx, parsed in enumerate(metrics_list):
            model_name, dataset_name = self._resolve_model_and_dataset(parsed, idx)
            found_any = False

            for var_name in targets:
                val = fetch_last_split_value(parsed, var_name, split_name)
                if val is not None:
                    grouped[var_name].setdefault((model_name, dataset_name), []).append(val)
                    found_any = True

            if found_any:
                if model_name not in model_order:
                    model_order.append(model_name)
                if dataset_name not in dataset_order:
                    dataset_order.append(dataset_name)

        populated = {k: v for k, v in grouped.items() if v}
        return populated, model_order, dataset_order

    def _is_lower_better(self, var_name: str) -> bool:
        """Return True if lower metric values correspond to better model performance."""
        lowered = var_name.lower()
        return any(token in lowered for token in self.lower_is_better)

    def _build_color_matrix(self, mean_matrix: np.ndarray, invert: bool) -> np.ndarray:
        """Compute normalized `[0, 1]` color intensity matrix with optional column-wise scaling."""
        color_mat = np.full_like(mean_matrix, np.nan, dtype=float)

        if self.normalize_columns:
            for col_i in range(mean_matrix.shape[1]):
                col = mean_matrix[:, col_i]
                valid = ~np.isnan(col)
                if not np.any(valid):
                    continue
                c_min = float(np.nanmin(col))
                c_max = float(np.nanmax(col))
                span = c_max - c_min
                if span <= 1e-12:
                    color_mat[valid, col_i] = 0.5
                else:
                    normed = (col[valid] - c_min) / span
                    color_mat[valid, col_i] = 1.0 - normed if invert else normed
            return color_mat

        valid_all = ~np.isnan(mean_matrix)
        if not np.any(valid_all):
            return color_mat

        g_min = float(np.nanmin(mean_matrix))
        g_max = float(np.nanmax(mean_matrix))
        span = g_max - g_min
        if span <= 1e-12:
            color_mat[valid_all] = 0.5
        else:
            normed = (mean_matrix[valid_all] - g_min) / span
            color_mat[valid_all] = 1.0 - normed if invert else normed
        return color_mat

    def _render_heatmap_grid(
        self,
        targets: list[str],
        matrix_data: dict[str, dict[tuple[str, str], list[float]]],
        model_order: list[str],
        dataset_order: list[str],
        split_name: str,
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render a grid of Model x Dataset heatmaps, one subplot per metric."""
        active_targets = [t for t in targets if t in matrix_data]
        n_plots = len(active_targets)
        n_cols, n_rows = calculate_grid_dims(n_plots)

        per_panel_w = max(5.2, 1.55 * len(dataset_order) + 2.4)
        per_panel_h = max(4.2, 0.85 * len(model_order) + 2.2)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(per_panel_w * n_cols, per_panel_h * n_rows),
            squeeze=False,
        )
        flat_axes = axes.flatten()

        for idx, var_name in enumerate(active_targets):
            self._plot_metric_heatmap(
                ax=flat_axes[idx],
                var_name=var_name,
                cell_scores=matrix_data[var_name],
                model_order=model_order,
                dataset_order=dataset_order,
                fig=fig,
                plt=plt,
            )

        for empty_idx in range(n_plots, len(flat_axes)):
            flat_axes[empty_idx].set_visible(False)

        scale_note = "Column-Normalized" if self.normalize_columns else "Global Scale"
        fig.suptitle(
            f"{title_prefix} — Cross-Dataset Benchmark ({split_name.capitalize()}, {scale_note})",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )

        out_path = dest_dir / f"HeatmapPlot_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _plot_metric_heatmap(
        self,
        ax: Any,
        var_name: str,
        cell_scores: dict[tuple[str, str], list[float]],
        model_order: list[str],
        dataset_order: list[str],
        fig: Any,
        plt: Any,
    ) -> None:
        """Render a single annotated Model x Dataset heatmap subplot."""
        n_models = len(model_order)
        n_datasets = len(dataset_order)
        mean_mat = np.full((n_models, n_datasets), np.nan, dtype=float)
        std_mat = np.full((n_models, n_datasets), np.nan, dtype=float)
        count_mat = np.zeros((n_models, n_datasets), dtype=int)

        for r_i, model_name in enumerate(model_order):
            for c_i, ds_name in enumerate(dataset_order):
                vals = cell_scores.get((model_name, ds_name))
                if vals:
                    arr = np.asarray(vals, dtype=float)
                    mean_mat[r_i, c_i] = float(arr.mean())
                    std_mat[r_i, c_i] = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0
                    count_mat[r_i, c_i] = int(arr.size)

        invert = self._is_lower_better(var_name)
        color_mat = self._build_color_matrix(mean_mat, invert=invert)

        cmap = plt.get_cmap("cividis").copy()
        cmap.set_bad(color="#E8E8E8")
        im = ax.imshow(color_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

        for r_i in range(n_models):
            for c_i in range(n_datasets):
                if np.isnan(mean_mat[r_i, c_i]):
                    ax.text(
                        c_i,
                        r_i,
                        "—",
                        ha="center",
                        va="center",
                        fontsize=9.5,
                        color="#666666",
                    )
                    continue

                mean_v = mean_mat[r_i, c_i]
                std_v = std_mat[r_i, c_i]
                n_seeds = count_mat[r_i, c_i]
                cell_txt = (
                    f"{mean_v:.3f}\n±{std_v:.3f}"
                    if (self.show_std and n_seeds >= 2)
                    else f"{mean_v:.3f}"
                )
                norm_v = float(color_mat[r_i, c_i])
                txt_color = "white" if norm_v < 0.45 else "#111111"

                ax.text(
                    c_i,
                    r_i,
                    cell_txt,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=txt_color,
                )

        ax.set_xticks(list(range(n_datasets)))
        ax.set_xticklabels(dataset_order, fontsize=9.5, fontweight="bold", rotation=15, ha="right")
        ax.set_yticks(list(range(n_models)))
        ax.set_yticklabels(model_order, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Dataset", fontsize=9.5)
        ax.set_ylabel("Model", fontsize=9.5)
        ax.set_title(format_label(var_name), fontsize=11, fontweight="bold", pad=8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(
            "Relative Score (Col-Norm)" if self.normalize_columns else "Normalized Score",
            fontsize=8.0,
        )
        cbar.ax.tick_params(labelsize=7.5)

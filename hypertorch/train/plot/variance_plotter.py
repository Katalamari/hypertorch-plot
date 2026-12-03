from collections.abc import Sequence
from pathlib import Path
from typing import Any
import warnings

import numpy as np

from hypertorch.train.plot.plot_utils import (
    SEED_SUFFIX_PATTERN,
    calculate_grid_dims,
    clean_experiment_name,
    fetch_last_split_value,
    format_label,
    normalize_metrics,
    resolve_dest_dir,
    resolve_plots_dir,
    resolve_run_naming,
    resolve_split_with_fallback,
    resolve_target_metrics,
    validate_metrics_list,
)
from hypertorch.train.plot.plotter import Plotter
from hypertorch.types.parsed_metrics import ParsedMetrics


class VariancePlotter(Plotter):
    """Renders multi-seed variance violin plots with IQR bars and individual seed markers."""

    PRIMARY_SPLIT: str = "test"
    FALLBACK_SPLIT: str = "val"

    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        """
        Render and save multi-seed distribution violin plots for the test split (fallback: val).

        Args:
            metrics: Single ParsedMetrics or sequence of multi-seed metrics to plot.
            metric_names: Optional subset of metric variables to plot.
            output_dir: Optional destination path for plot outputs.
            create_subfolder: Whether to save inside a 'plots' subfolder.

        Returns:
            saved_plots: List containing the path to the saved violin grid PNG, or empty list.

        Raises:
            ImportError: If matplotlib is not installed.
        """
        plt = self._init_charting()
        metrics_list = normalize_metrics(metrics)
        validate_metrics_list(metrics_list)

        targets = resolve_target_metrics(metrics_list, metric_names)
        if not targets:
            return []

        split_name, grouped_data, model_order = self._resolve_split_data(metrics_list, targets)
        if not grouped_data:
            return []

        max_seeds = max(len(vals) for m_dict in grouped_data.values() for vals in m_dict.values())
        if max_seeds < 2:
            warnings.warn(
                "VariancePlotter visualizes variance across multiple seeds, but each model "
                "group currently has only 1 run.",
                category=UserWarning,
                stacklevel=2,
            )

        plots_dir = resolve_plots_dir(metrics_list, output_dir, create_subfolder)
        is_multi_group = len(model_order) > 1
        title_prefix, suffix = resolve_run_naming(is_multi_group, model_order[0])
        dest_dir = resolve_dest_dir(
            plots_dir=plots_dir,
            is_multi=len(metrics_list) > 1,
            total_runs=len(metrics_list),
            create_subfolder=create_subfolder,
        )

        out_path = self._render_violin_grid(
            targets=targets,
            grouped_data=grouped_data,
            model_order=model_order,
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
    ) -> tuple[str, dict[str, dict[str, list[float]]], list[str]]:
        """Collect grouped seed values from test split, falling back to val."""
        split_name, (grouped_data, model_order) = resolve_split_with_fallback(
            lambda split: self._collect_split_data(metrics_list, targets, split),
            self.PRIMARY_SPLIT,
            self.FALLBACK_SPLIT,
            is_empty=lambda res: not bool(res[0]),
        )
        return split_name, grouped_data, model_order

    def _collect_split_data(
        self,
        metrics_list: list[ParsedMetrics],
        targets: list[str],
        split_name: str,
    ) -> tuple[dict[str, dict[str, list[float]]], list[str]]:
        """Aggregate final metric scores per model group across seeds for one split."""
        grouped: dict[str, dict[str, list[float]]] = {m_name: {} for m_name in targets}
        model_order: list[str] = []

        for idx, parsed in enumerate(metrics_list):
            model_name = self._resolve_model_group(parsed, idx)
            found_any = False

            for var_name in targets:
                val = fetch_last_split_value(parsed, var_name, split_name)
                if val is not None:
                    grouped[var_name].setdefault(model_name, []).append(val)
                    found_any = True

            if found_any and model_name not in model_order:
                model_order.append(model_name)

        populated = {k: v for k, v in grouped.items() if v}
        return populated, model_order

    def _render_violin_grid(
        self,
        targets: list[str],
        grouped_data: dict[str, dict[str, list[float]]],
        model_order: list[str],
        split_name: str,
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render a grid of violin + IQR + seed-scatter panels, one per metric."""
        active_targets = [t for t in targets if t in grouped_data]
        n_plots = len(active_targets)
        n_cols, n_rows = calculate_grid_dims(n_plots)

        per_panel_w = max(4.8, 1.35 * len(model_order) + 2.0)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(per_panel_w * n_cols, 4.5 * n_rows),
            squeeze=False,
        )
        flat_axes = axes.flatten()

        for idx, var_name in enumerate(active_targets):
            self._plot_metric_panel(
                ax=flat_axes[idx],
                var_name=var_name,
                model_scores=grouped_data[var_name],
                model_order=model_order,
            )

        for empty_idx in range(n_plots, len(flat_axes)):
            flat_axes[empty_idx].set_visible(False)

        fig.suptitle(
            f"{title_prefix} — Multi-Seed Variance ({split_name.capitalize()})",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )

        out_path = dest_dir / f"ViolinPlot_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    @staticmethod
    def _resolve_model_group(parsed: ParsedMetrics, fallback_idx: int) -> str:
        """Resolve the canonical model name used to aggregate multiple seeds."""
        candidates: list[str] = []
        if parsed.experiment_name:
            candidates.append(parsed.experiment_name)
        if parsed.experiment_dir is not None:
            if parsed.experiment_dir.name:
                candidates.append(parsed.experiment_dir.name)
            if parsed.experiment_dir.parent.name:
                candidates.append(parsed.experiment_dir.parent.name)

        raw_name = next(
            (c for c in candidates if SEED_SUFFIX_PATTERN.search(c)),
            candidates[0] if candidates else f"model_{fallback_idx}",
        )
        return clean_experiment_name(raw_name)

    def _plot_metric_panel(
        self,
        ax: Any,
        var_name: str,
        model_scores: dict[str, list[float]],
        model_order: list[str],
    ) -> None:
        """Draw violins, IQR bars, mean markers, and individual seed dots for one metric."""
        arrays = [np.asarray(model_scores.get(m, []), dtype=float) for m in model_order]

        # Render KDE violin bodies only where variance is non-zero across >= 2 seeds
        violin_positions = [
            i for i, arr in enumerate(arrays) if arr.size >= 2 and float(np.ptp(arr)) > 1e-12
        ]
        if violin_positions:
            parts = ax.violinplot(
                [arrays[i] for i in violin_positions],
                positions=violin_positions,
                widths=0.62,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            for pos_idx, body in zip(violin_positions, parts["bodies"], strict=True):
                color = self.colourblind_palette[pos_idx % len(self.colourblind_palette)]
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.28)
                body.set_linewidth(1.2)

        all_vals = np.concatenate([arr for arr in arrays if arr.size > 0])
        y_min, y_max = float(all_vals.min()), float(all_vals.max())
        y_span = max(y_max - y_min, 0.02)

        for idx, arr in enumerate(arrays):
            if arr.size == 0:
                continue
            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]
            mean_val = float(arr.mean())
            std_val = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0

            if arr.size >= 2:
                q25, q75 = np.percentile(arr, [25.0, 75.0])
                ax.vlines(
                    idx,
                    float(arr.min()),
                    float(arr.max()),
                    color="#444444",
                    linewidth=1.1,
                    zorder=3,
                )
                ax.vlines(
                    idx, float(q25), float(q75), color=color, linewidth=5.0, alpha=0.85, zorder=4
                )

            # Horizontal mean bar and deterministic jittered seed markers
            ax.hlines(mean_val, idx - 0.16, idx + 0.16, color="#111111", linewidth=2.0, zorder=5)
            jitter = np.linspace(-0.07, 0.07, arr.size) if arr.size > 1 else np.zeros(1)
            ax.scatter(
                np.full(arr.size, float(idx)) + jitter,
                arr,
                color=color,
                marker=marker,
                s=34,
                edgecolors="black",
                linewidths=0.6,
                zorder=6,
            )

            label_txt = f"{mean_val:.3f}\n±{std_val:.3f}" if arr.size >= 2 else f"{mean_val:.3f}"
            ax.text(
                idx,
                float(arr.max()) + y_span * 0.06,
                label_txt,
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

        pad_bottom = y_span * 0.12
        pad_top = y_span * 0.28
        ax.set_ylim(y_min - pad_bottom, y_max + pad_top)
        ax.set_xticks(list(range(len(model_order))))
        ax.set_xticklabels(model_order, fontsize=9.5, fontweight="bold")
        ax.set_ylabel(format_label(var_name), fontsize=9.5)
        ax.set_title(format_label(var_name), fontsize=11, fontweight="bold", pad=8)

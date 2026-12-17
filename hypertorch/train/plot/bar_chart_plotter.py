from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
import warnings

import numpy as np

from hypertorch.train.plot.plot_utils import (
    calculate_grid_dims,
    collect_composite_split_data,
    fetch_last_split_value,
    format_label,
    normalize_metrics,
    resolve_dest_dir,
    resolve_plots_dir,
    resolve_run_label,
    resolve_run_naming,
    resolve_split_with_fallback,
    resolve_target_metrics,
    validate_metrics_list,
)
from hypertorch.train.plot.plotter import Plotter
from hypertorch.types.parsed_metrics import ParsedMetrics

RankedSplitScore = tuple[int, str, float]
SplitMetricEntry = tuple[str, list[RankedSplitScore]]


class BarChartPlotter(Plotter):
    """
    Generates consolidated horizontal bar chart collections and multi-metric vertical
    column charts for the Test split (fallback: Val), with persistent model colors and
    sorted leaderboards.
    """

    PRIMARY_SPLIT: str = "test"
    FALLBACK_SPLIT: str = "val"

    def __init__(self, zero_baseline: bool = False) -> None:
        """
        Args:
            zero_baseline: Whether to force metric axes to start at 0.0.
        """
        super().__init__()
        self.zero_baseline = zero_baseline

    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        """
        Render consolidated metric collections and comprehensive vertical column charts
        for the test split (falling back to val when test is unavailable).

        Args:
            metrics: Single ParsedMetrics or sequence of metrics to plot.
            metric_names: Optional subset of metric variables to plot.
            output_dir: Optional destination path for plot outputs.
            create_subfolder: Whether to save inside categorized subfolders.

        Returns:
            saved_plots: List of file paths to generated PNG images.

        Raises:
            ImportError: If matplotlib is not installed.
        """
        plt = self._init_charting()
        metrics_list = normalize_metrics(metrics)
        validate_metrics_list(metrics_list)

        if len(metrics_list) == 1:
            warnings.warn(
                "BarChartPlotter is designed for multi-model comparisons, but only 1 "
                "experiment run was provided.",
                category=UserWarning,
                stacklevel=2,
            )

        targets = resolve_target_metrics(metrics_list, metric_names)
        if not targets:
            return []

        split_name, valid_metric_data = resolve_split_with_fallback(
            lambda split: self._collect_split_metrics(metrics_list, targets, split),
            self.PRIMARY_SPLIT,
            self.FALLBACK_SPLIT,
        )
        if not valid_metric_data:
            return []

        plots_dir = resolve_plots_dir(metrics_list, output_dir, create_subfolder)
        is_multi = len(metrics_list) > 1
        first_run_name = metrics_list[0].experiment_name or "0"
        _, suffix = resolve_run_naming(is_multi, first_run_name)
        dest_dir = resolve_dest_dir(
            plots_dir=plots_dir,
            is_multi=is_multi,
            total_runs=len(metrics_list),
            create_subfolder=create_subfolder,
        )

        saved_plots: list[Path] = [
            self._render_split_collection(
                split_name=split_name,
                valid_metric_data=valid_metric_data,
                dest_dir=dest_dir,
                suffix=suffix,
                plt=plt,
            )
        ]

        active_targets = [var_name for var_name, _ in valid_metric_data]
        if len(active_targets) > 1:
            comp_data = collect_composite_split_data(metrics_list, active_targets, split_name)
            comp_path = self._render_composite_split_chart(
                split_name=split_name,
                targets=active_targets,
                comp_data=comp_data,
                dest_dir=dest_dir,
                suffix=suffix,
                plt=plt,
            )
            saved_plots.append(comp_path)

        return saved_plots

    def _render_split_collection(
        self,
        split_name: str,
        valid_metric_data: list[SplitMetricEntry],
        dest_dir: Path,
        suffix: str,
        plt: Any,
    ) -> Path:
        """Render a collection with bar subplots for one split."""
        n_plots = len(valid_metric_data)
        n_cols, n_rows = calculate_grid_dims(n_plots)
        max_models = max(len(s) for _, s in valid_metric_data)

        fig_width = max(6.5, 4.8 * n_cols)
        fig_height = max(3.8, (max_models * 0.45 + 1.2) * n_rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height), squeeze=False)
        flat_axes = axes.flatten()

        for idx, (var_name, scores) in enumerate(valid_metric_data):
            ax = flat_axes[idx]
            labels = [item[1] for item in scores]
            values = [item[2] for item in scores]
            colors = [
                self.colourblind_palette[item[0] % len(self.colourblind_palette)] for item in scores
            ]

            x_left, x_right = self._resolve_axis_limits(values)
            span = x_right - x_left
            indices = np.arange(len(scores))

            bars = ax.barh(
                indices,
                [v - x_left for v in values],
                left=x_left,
                height=0.52,
                color=colors,
                edgecolor="black",
                linewidth=0.6,
                zorder=2,
            )

            self._annotate_bars(
                ax,
                bars,
                values,
                offset=span * 0.02,
                fontsize=8.5,
                orientation="horizontal",
            )

            ax.set_yticks(indices)
            ax.set_yticklabels(labels, fontsize=9.5)
            ax.invert_yaxis()
            ax.set_xlim(x_left, x_right)
            ax.set_title(format_label(var_name), fontsize=11, pad=8)
            ax.set_xlabel("Score", fontsize=9.5)

        for empty_idx in range(n_plots, len(flat_axes)):
            flat_axes[empty_idx].set_visible(False)

        fig.suptitle(split_name.capitalize(), fontsize=13, fontweight="bold", y=1.01)

        out_path = dest_dir / f"BarChart_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _render_composite_split_chart(
        self,
        split_name: str,
        targets: list[str],
        comp_data: list[tuple[str, dict[str, float]]],
        dest_dir: Path,
        suffix: str,
        plt: Any,
    ) -> Path:
        """Render comprehensive chart comparing all metrics per model."""
        num_models = len(comp_data)
        num_metrics = len(targets)
        labels = [item[0] for item in comp_data]

        all_values = [v for _, m in comp_data for v in m.values()]
        y_bottom, y_top = self._resolve_axis_limits(all_values)
        span = y_top - y_bottom

        fig_width = max(7.5, num_models * (num_metrics * 0.45 + 0.8) + 1.5)
        fig, ax = plt.subplots(figsize=(fig_width, 5.2))
        ax.set_axisbelow(True)

        group_indices = np.arange(num_models)
        bar_width = min(0.26, 0.75 / num_metrics)
        offsets = np.linspace(
            -(num_metrics - 1) / 2 * bar_width,
            (num_metrics - 1) / 2 * bar_width,
            num_metrics,
        )

        offset_text = span * 0.015
        for m_idx, var_name in enumerate(targets):
            color = self.colourblind_palette[m_idx % len(self.colourblind_palette)]
            vals = [m.get(var_name, np.nan) for _, m in comp_data]

            bars = ax.bar(
                group_indices + offsets[m_idx],
                [v - y_bottom if not np.isnan(v) else np.nan for v in vals],
                bottom=y_bottom,
                width=bar_width,
                color=color,
                edgecolor="black",
                linewidth=0.5,
                label=format_label(var_name),
                zorder=2,
            )

            self._annotate_bars(
                ax,
                bars,
                vals,
                offset=offset_text,
                fontsize=7.5,
                orientation="vertical",
            )

        ax.set_xticks(group_indices)
        ax.set_xticklabels(
            labels,
            fontsize=9.5,
        )

        ax.set_ylim(y_bottom, y_top)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_xlabel("Model Version", fontsize=10)

        fig.suptitle(split_name.capitalize(), fontsize=12, fontweight="bold", y=0.98)
        ax.legend(
            title="Metrics",
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            borderaxespad=0.0,
            frameon=True,
        )

        out_path = dest_dir / f"BarChart_comprehensive_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    @staticmethod
    def _collect_split_metrics(
        metrics_list: Sequence[ParsedMetrics],
        targets: Sequence[str],
        split_name: str,
    ) -> list[SplitMetricEntry]:
        """Collect descending ranked `(run_idx, label, score)` entries per metric for one split."""
        valid_metric_data: list[SplitMetricEntry] = []
        for var_name in targets:
            scores: list[RankedSplitScore] = []
            for run_idx, m in enumerate(metrics_list):
                val = fetch_last_split_value(m, var_name, split_name)
                if val is not None:
                    scores.append((run_idx, resolve_run_label(m, run_idx), val))
            if scores:
                scores.sort(key=lambda item: item[2], reverse=True)
                valid_metric_data.append((var_name, scores))
        return valid_metric_data

    def _resolve_axis_limits(self, values: list[float]) -> tuple[float, float]:
        """Calculate dynamic zoom or zero-anchored metric axis bounds."""
        if not values:
            return 0.0, 1.0

        min_v, max_v = min(values), max(values)
        span = max_v - min_v

        if self.zero_baseline or span == 0:
            low = 0.0 if min_v >= 0 else min_v * 1.15
            high = max_v * 1.18 if max_v > 0 else 1.0
            return low, high

        padding = max(span * 0.25, 0.015)
        low = max(0.0, min_v - padding) if min_v >= 0 else min_v - padding
        high = max_v + padding * 1.5
        return low, high

    @staticmethod
    def _annotate_bars(
        ax: Any,
        bars: Any,
        values: Sequence[float],
        offset: float,
        fontsize: float = 8.5,
        orientation: Literal["horizontal", "vertical"] = "horizontal",
    ) -> None:
        """Annotate horizontal/vertical bars."""
        try:
            for bar, val in zip(bars, values, strict=True):
                if np.isnan(val):
                    continue
                if orientation == "horizontal":
                    ax.text(
                        val + offset,
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.4f}",
                        va="center",
                        ha="left",
                        fontsize=fontsize,
                        fontweight="bold",
                    )
                else:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + offset,
                        f"{val:.4f}",
                        va="bottom",
                        ha="center",
                        fontsize=fontsize,
                        fontweight="bold",
                    )
        except ValueError as exc:
            raise ValueError(
                f"Bar count ({len(bars)}) does not match value count ({len(values)})."
            ) from exc

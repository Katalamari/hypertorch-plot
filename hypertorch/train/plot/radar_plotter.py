from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np

from hypertorch.train.plot.plotter import Plotter
from hypertorch.types.parsed_metrics import ParsedMetrics


class RadarPlotter(Plotter):
    """Generates individual-grid and overlapped radar charts for Test splits."""

    SPLIT_NAME: str = "test"

    def __init__(self, zero_baseline: bool = True) -> None:
        """
        Initialize RadarPlotter.

        Args:
            zero_baseline: Whether to anchor radial metric axes at 0.0.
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
        Render an individual-quadrant radar grid and an overlapped radar chart for the test split.

        Args:
            metrics: Single ParsedMetrics or sequence of metrics to plot.
            metric_names: Optional subset of metric variables to plot (minimum 3).
            output_dir: Optional destination path for plot outputs.
            create_subfolder: Whether to save inside categorized subfolders.

        Returns:
            saved_plots: List of file paths to generated PNG images.

        Raises:
            ValueError: If fewer than 3 target metrics are available.
            ImportError: If matplotlib is not installed.
        """
        plt = self._init_charting()
        metrics_list = self._normalize_metrics(metrics)
        self._validate_metrics_list(metrics_list)

        if len(metrics_list) == 1:
            warnings.warn(
                "RadarPlotter is designed for multi-model comparisons, but only 1 "
                "experiment run was provided.",
                category=UserWarning,
                stacklevel=2,
            )

        targets = self._resolve_target_metrics(metrics_list, metric_names)
        if not targets:
            return []
        if len(targets) < 3:
            raise ValueError(
                "RadarPlotter requires at least 3 metrics "
                f"to form a radar chart; got {len(targets)}."
            )

        comp_data = self._collect_composite_data(metrics_list, targets, self.SPLIT_NAME)
        if not comp_data:
            return []

        plots_dir = self._resolve_plots_dir(metrics_list, output_dir, create_subfolder)
        is_multi = len(metrics_list) > 1
        first_run_name = metrics_list[0].experiment_name or "0"
        title_prefix, suffix = self._resolve_run_naming(is_multi, first_run_name)
        dest_dir = self._resolve_dest_dir(
            plots_dir=plots_dir,
            is_multi=is_multi,
            total_runs=len(metrics_list),
            create_subfolder=create_subfolder,
        )

        # Persistent color and marker assignment per model across both charts
        model_styles = {
            (m.experiment_name or f"run_{i}"): (
                self.colourblind_palette[i % len(self.colourblind_palette)],
                self.marker_succession[i % len(self.marker_succession)],
            )
            for i, m in enumerate(metrics_list)
        }

        all_values = [v for _, m in comp_data for v in m.values()]
        r_min, r_max = self._resolve_axis_limits(all_values)

        saved_plots: list[Path] = [
            self._render_individual_radars(
                targets=targets,
                comp_data=comp_data,
                model_styles=model_styles,
                r_bounds=(r_min, r_max),
                title_prefix=title_prefix,
                suffix=suffix,
                dest_dir=dest_dir,
                plt=plt,
            ),
            self._render_overlapped_radar(
                targets=targets,
                comp_data=comp_data,
                model_styles=model_styles,
                r_bounds=(r_min, r_max),
                title_prefix=title_prefix,
                suffix=suffix,
                dest_dir=dest_dir,
                plt=plt,
            ),
        ]

        return saved_plots

    @staticmethod
    def _calculate_grid_dims(n_plots: int) -> tuple[int, int]:
        """Calculate (n_cols, n_rows) grid dimensions scaling as square-ish grids."""
        n_cols = math.ceil(math.sqrt(n_plots))
        n_rows = math.ceil(n_plots / n_cols)
        return n_cols, n_rows

    @classmethod
    def _collect_composite_data(
        cls,
        metrics_list: list[ParsedMetrics],
        targets: list[str],
        split_name: str,
    ) -> list[tuple[str, dict[str, float]]]:
        """Collect final target metric values for one split per model."""
        comp_data: list[tuple[str, dict[str, float]]] = []

        for run_idx, m in enumerate(metrics_list):
            run_label = m.experiment_name or f"run_{run_idx}"
            model_metrics: dict[str, float] = {}

            for var_name in targets:
                if var_name not in m:
                    continue

                df = m.fetch(var_name)
                splits = [str(s) for s in df["split"].unique()]
                matched = next((s for s in splits if split_name in s.lower()), None)
                if matched is None:
                    continue

                split_df = df[df["split"] == matched]
                if not split_df.empty:
                    model_metrics[var_name] = float(split_df["value"].iloc[-1])

            if model_metrics:
                comp_data.append((run_label, model_metrics))

        return comp_data

    def _resolve_axis_limits(self, values: list[float]) -> tuple[float, float]:
        """Calculate dynamic zoom or zero-anchored radial axis bounds."""
        if not values:
            return 0.0, 1.0

        min_v, max_v = min(values), max(values)
        span = max_v - min_v

        if self.zero_baseline or span == 0:
            low = 0.0 if min_v >= 0 else min_v * 1.15
            high = max(max_v * 1.1, 1.0) if max_v <= 1.0 else max_v * 1.15
            return low, high

        padding = max(span * 0.2, 0.02)
        low = max(0.0, min_v - padding) if min_v >= 0 else min_v - padding
        high = max_v + padding
        return low, high

    def _configure_polar_axis(
        self,
        ax: Any,
        angles: list[float],
        targets: list[str],
        r_bounds: tuple[float, float],
        label_fontsize: float = 9.0,
    ) -> None:
        """Apply consistent orientation, spoke labels, and radial bounds to a polar axis."""
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([self._format_label(m) for m in targets], fontsize=label_fontsize)
        ax.tick_params(axis="x", pad=8)
        ax.set_ylim(r_bounds[0], r_bounds[1])
        ax.set_rlabel_position(30)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(True, linestyle="--", alpha=0.55)

    @staticmethod
    def _build_closed_angles(num_metrics: int) -> list[float]:
        """Return evenly spaced polar angles closed back to the starting angle."""
        angles = np.linspace(0.0, 2.0 * np.pi, num_metrics, endpoint=False).tolist()
        angles.append(angles[0])
        return angles

    def _render_individual_radars(
        self,
        targets: list[str],
        comp_data: list[tuple[str, dict[str, float]]],
        model_styles: dict[str, tuple[str, str]],
        r_bounds: tuple[float, float],
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render each model's test metrics in its own radar subplot arranged in a grid."""
        n_plots = len(comp_data)
        n_cols, n_rows = self._calculate_grid_dims(n_plots)
        angles = self._build_closed_angles(len(targets))

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4.8 * n_cols, 4.6 * n_rows),
            subplot_kw={"projection": "polar"},
            squeeze=False,
        )
        flat_axes = axes.flatten()

        for idx, (run_label, model_metrics) in enumerate(comp_data):
            ax = flat_axes[idx]
            color, marker = model_styles[run_label]
            vals = [model_metrics.get(m, r_bounds[0]) for m in targets]
            vals.append(vals[0])

            self._configure_polar_axis(ax, angles, targets, r_bounds, label_fontsize=8.5)
            ax.plot(
                angles,
                vals,
                color=color,
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
            )
            ax.fill(angles, vals, color=color, alpha=0.22)
            ax.set_title(run_label, fontsize=11, fontweight="bold", pad=16)

        for empty_idx in range(n_plots, len(flat_axes)):
            flat_axes[empty_idx].set_visible(False)

        fig.suptitle(
            f"{title_prefix} — Individual Radar Charts ({self.SPLIT_NAME.capitalize()})",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )

        out_path = dest_dir / f"RadarChart_individual_{self.SPLIT_NAME}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _render_overlapped_radar(
        self,
        targets: list[str],
        comp_data: list[tuple[str, dict[str, float]]],
        model_styles: dict[str, tuple[str, str]],
        r_bounds: tuple[float, float],
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render all models overlapped on a single radar chart."""
        angles = self._build_closed_angles(len(targets))
        fig, ax = plt.subplots(figsize=(7.5, 6.8), subplot_kw={"projection": "polar"})

        self._configure_polar_axis(ax, angles, targets, r_bounds, label_fontsize=9.5)

        for run_label, model_metrics in comp_data:
            color, marker = model_styles[run_label]
            vals = [model_metrics.get(m, r_bounds[0]) for m in targets]
            vals.append(vals[0])

            ax.plot(
                angles,
                vals,
                color=color,
                marker=marker,
                markersize=5.0,
                linewidth=2.0,
                label=run_label,
            )
            ax.fill(angles, vals, color=color, alpha=0.10)

        ax.set_title(
            f"{title_prefix} — Overlapped Radar Chart ({self.SPLIT_NAME.capitalize()})",
            fontsize=12,
            fontweight="bold",
            pad=20,
        )
        ax.legend(
            title="Models",
            bbox_to_anchor=(1.15, 1.05),
            loc="upper left",
            borderaxespad=0.0,
            frameon=True,
        )

        out_path = dest_dir / f"RadarChart_overlapped_{self.SPLIT_NAME}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

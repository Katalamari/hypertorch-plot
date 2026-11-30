from collections.abc import Sequence
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from hypertorch.train.plot.plotter import Plotter
from hypertorch.types.parsed_metrics import ParsedMetrics


class SplitsPlotter(Plotter):
    """Renders TRUE/FALSE score-group composition and train/val/test split distribution charts."""

    SCORE_GROUP_PATTERN: re.Pattern[str] = re.compile(r"^split_(pos|neg)_(\d+)$")
    CLASS_COUNT_PATTERN: re.Pattern[str] = re.compile(r"^split_class_(\d+)$")
    PRIMARY_SPLIT: str = "test"
    FALLBACK_SPLIT: str = "val"
    DATASET_SPLITS: tuple[str, ...] = ("train", "val", "test")
    GROUP_PALETTE: tuple[str, ...] = (
        "#D55E00",
        "#E69F00",
        "#F0E442",
        "#009E73",
        "#56B4E9",
        "#0072B2",
        "#332288",
        "#882255",
    )

    def __init__(
        self,
        score_groups: bool = True,
        dataset_splits: bool = True,
    ) -> None:
        """
        Initialize SplitsPlotter with the desired split views enabled.

        Args:
            score_groups: Whether to render TRUE vs. FALSE score-group stacked bar charts.
            dataset_splits: Whether to render train/val/test volume and class-balance charts.

        Raises:
            ValueError: If both score_groups and dataset_splits are False.
        """
        super().__init__()
        if not any((score_groups, dataset_splits)):
            raise ValueError(
                "At least one split visualization (score_groups, dataset_splits) must be enabled."
            )

        self.score_groups: bool = score_groups
        self.dataset_splits: bool = dataset_splits

    def _validate_requirements(
        self,
        metrics_list: list[ParsedMetrics],
        metric_names: list[str] | None,
    ) -> tuple[list[int], list[int]]:
        """Validate required score-group and class-count keys across all runs."""
        group_counts: list[int] = []
        class_counts: list[int] = []
        requested = set(metric_names) if metric_names is not None else None

        for m in metrics_list:
            if self.score_groups:
                n_groups = self._detect_group_count(m)
                group_counts.append(n_groups)
                if requested is not None:
                    req = {f"split_{k}_{g}" for g in range(n_groups) for k in ("pos", "neg")}
                    if not req.issubset(requested):
                        raise ValueError(
                            "metric_names must include all required score-group "
                            "(split_pos_*, split_neg_*) keys."
                        )

            if self.dataset_splits:
                n_classes = self._detect_class_count(m)
                class_counts.append(n_classes)
                if requested is not None:
                    req = {f"split_class_{c}" for c in range(n_classes)}
                    if not req.issubset(requested):
                        raise ValueError(
                            "metric_names must include all required dataset-split "
                            "(split_class_*) keys."
                        )

        return group_counts, class_counts

    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        """
        Render and save enabled split charts.

        Args:
            metrics: Single ParsedMetrics or sequence of metrics to plot.
            metric_names: Optional subset of metric variables to validate against.
            output_dir: Optional destination path for plot outputs.
            create_subfolder: Whether to save inside a 'plots' subfolder.

        Returns:
            saved_plots: List of file paths to saved split PNG files.

        Raises:
            ValueError: If required split metrics are missing.
            ImportError: If matplotlib is not installed.
        """
        plt = self._init_charting()
        metrics_list = self._normalize_metrics(metrics)
        self._validate_metrics_list(metrics_list)

        group_counts, class_counts = self._validate_requirements(metrics_list, metric_names)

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

        saved_plots: list[Path] = []

        if self.score_groups:
            split_name, group_data = self._resolve_score_group_data(metrics_list, group_counts)
            if group_data:
                saved_plots.append(
                    self._render_score_groups(
                        data=group_data,
                        split_name=split_name,
                        title_prefix=title_prefix,
                        suffix=suffix,
                        dest_dir=dest_dir,
                        plt=plt,
                    )
                )

        if self.dataset_splits:
            ds_data = self._collect_dataset_split_data(metrics_list, class_counts)
            if ds_data:
                saved_plots.append(
                    self._render_dataset_splits(
                        data=ds_data,
                        title_prefix=title_prefix,
                        suffix=suffix,
                        dest_dir=dest_dir,
                        plt=plt,
                    )
                )

        return saved_plots

    @staticmethod
    def _calculate_grid_dims(n_plots: int) -> tuple[int, int]:
        """Calculate (n_cols, n_rows) grid dimensions scaling as square-ish grids."""
        n_cols = math.ceil(math.sqrt(n_plots))
        n_rows = math.ceil(n_plots / n_cols)
        return n_cols, n_rows

    @classmethod
    def _detect_group_count(cls, parsed: ParsedMetrics) -> int:
        """Detect and validate the number of score groups logged in ParsedMetrics."""
        names = set(parsed.names())
        indices = [
            int(match.group(2))
            for name in names
            if (match := cls.SCORE_GROUP_PATTERN.match(name)) is not None
        ]
        if indices:
            n_groups = max(indices) + 1
            expected = {f"split_{k}_{g}" for g in range(n_groups) for k in ("pos", "neg")}
            if n_groups >= 2 and expected.issubset(names):
                return n_groups

        run_id = parsed.experiment_name or "unknown"
        raise ValueError(
            f"ParsedMetrics '{run_id}' does not contain complete score-group metrics "
            "(split_pos_{g}, split_neg_{g} for at least 2 groups)."
        )

    @classmethod
    def _detect_class_count(cls, parsed: ParsedMetrics) -> int:
        """Detect and validate the number of dataset-split class counters in ParsedMetrics."""
        names = set(parsed.names())
        indices = [
            int(match.group(1))
            for name in names
            if (match := cls.CLASS_COUNT_PATTERN.match(name)) is not None
        ]
        if indices:
            n_classes = max(indices) + 1
            expected = {f"split_class_{c}" for c in range(n_classes)}
            if n_classes >= 2 and expected.issubset(names):
                return n_classes

        run_id = parsed.experiment_name or "unknown"
        raise ValueError(
            f"ParsedMetrics '{run_id}' does not contain complete dataset-split class counts "
            "(split_class_{c} for at least 2 classes)."
        )

    @staticmethod
    def _fetch_last_split_value(
        parsed: ParsedMetrics,
        key: str,
        split_name: str,
    ) -> float | None:
        """Fetch the final logged value of a metric for a given split."""
        df = parsed.fetch(key)
        splits = [str(s) for s in df["split"].unique()]
        matched = next((s for s in splits if split_name in s.lower()), None)
        if matched is None:
            return None

        split_df = df[df["split"] == matched]
        if split_df.empty:
            return None

        return float(split_df["value"].iloc[-1])

    @classmethod
    def _resolve_score_group_data(
        cls,
        metrics_list: list[ParsedMetrics],
        group_counts: list[int],
    ) -> tuple[str, list[tuple[str, np.ndarray, np.ndarray]]]:
        """Collect score-group counts from the primary (test) split, falling back to val."""
        test_data = cls._collect_score_group_data(metrics_list, group_counts, cls.PRIMARY_SPLIT)
        if test_data:
            return cls.PRIMARY_SPLIT, test_data

        val_data = cls._collect_score_group_data(metrics_list, group_counts, cls.FALLBACK_SPLIT)
        return cls.FALLBACK_SPLIT, val_data

    @classmethod
    def _collect_score_group_data(
        cls,
        metrics_list: list[ParsedMetrics],
        group_counts: list[int],
        split_name: str,
    ) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Extract (label, neg_counts, pos_counts) per run containing the split."""
        collected: list[tuple[str, np.ndarray, np.ndarray]] = []
        for idx, (m, n_groups) in enumerate(zip(metrics_list, group_counts, strict=True)):
            extracted = cls._extract_run_score_groups(m, n_groups, split_name)
            if extracted is not None:
                neg_counts, pos_counts = extracted
                label = m.experiment_name or f"run_{idx}"
                collected.append((label, neg_counts, pos_counts))
        return collected

    @classmethod
    def _extract_run_score_groups(
        cls,
        parsed: ParsedMetrics,
        n_groups: int,
        split_name: str,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Extract (neg_counts, pos_counts) arrays for a single run and split."""
        neg = np.zeros(n_groups, dtype=float)
        pos = np.zeros(n_groups, dtype=float)
        for g in range(n_groups):
            neg_val = cls._fetch_last_split_value(parsed, f"split_neg_{g}", split_name)
            pos_val = cls._fetch_last_split_value(parsed, f"split_pos_{g}", split_name)
            if neg_val is None or pos_val is None:
                return None
            neg[g] = neg_val
            pos[g] = pos_val
        return neg, pos

    @classmethod
    def _collect_dataset_split_data(
        cls,
        metrics_list: list[ParsedMetrics],
        class_counts: list[int],
    ) -> list[tuple[str, dict[str, np.ndarray]]]:
        """Extract per-split class count vectors across train, val, and test for each run."""
        collected: list[tuple[str, dict[str, np.ndarray]]] = []
        for idx, (m, n_classes) in enumerate(zip(metrics_list, class_counts, strict=True)):
            split_map = cls._extract_run_dataset_splits(m, n_classes)
            if split_map:
                label = m.experiment_name or f"run_{idx}"
                collected.append((label, split_map))
        return collected

    @classmethod
    def _extract_run_dataset_splits(
        cls,
        parsed: ParsedMetrics,
        n_classes: int,
    ) -> dict[str, np.ndarray]:
        """Extract class count arrays for every available split in (train, val, test)."""
        split_map: dict[str, np.ndarray] = {}
        for split_name in cls.DATASET_SPLITS:
            counts = np.zeros(n_classes, dtype=float)
            if cls._populate_split_class_counts(parsed, split_name, counts):
                split_map[split_name] = counts
        return split_map

    @classmethod
    def _populate_split_class_counts(
        cls,
        parsed: ParsedMetrics,
        split_name: str,
        counts: np.ndarray,
    ) -> bool:
        """Populate class counts for one split; return False if any class is absent."""
        for c in range(len(counts)):
            val = cls._fetch_last_split_value(parsed, f"split_class_{c}", split_name)
            if val is None:
                return False
            counts[c] = val
        return True

    def _render_score_groups(
        self,
        data: list[tuple[str, np.ndarray, np.ndarray]],
        split_name: str,
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render 100% stacked bar charts comparing FALSE vs. TRUE across score groups."""
        n_plots = len(data)
        n_cols, n_rows = self._calculate_grid_dims(n_plots)
        max_groups = max(len(neg) for _, neg, _ in data)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(5.0 * n_cols, 4.8 * n_rows),
            squeeze=False,
        )
        flat_axes = axes.flatten()
        x_pos = np.array([0, 1])

        for idx, (run_label, neg_counts, pos_counts) in enumerate(data):
            ax = flat_axes[idx]
            n_groups = len(neg_counts)

            neg_tot = float(neg_counts.sum())
            pos_tot = float(pos_counts.sum())
            neg_pct = (neg_counts / neg_tot * 100.0) if neg_tot > 0 else np.zeros(n_groups)
            pos_pct = (pos_counts / pos_tot * 100.0) if pos_tot > 0 else np.zeros(n_groups)

            bottoms = np.zeros(2, dtype=float)
            for g in range(n_groups):
                heights = np.array([neg_pct[g], pos_pct[g]])
                color = self.GROUP_PALETTE[g % len(self.GROUP_PALETTE)]
                group_label = (
                    f"Group {g + 1} (Low)"
                    if g == 0
                    else (f"Group {g + 1} (High)" if g == n_groups - 1 else f"Group {g + 1}")
                )
                ax.bar(
                    x_pos,
                    heights,
                    bottom=bottoms,
                    width=0.58,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    label=group_label if idx == 0 else None,
                )

                for col_i, pct_val in enumerate(heights):
                    if pct_val >= 5.0:
                        ax.text(
                            float(x_pos[col_i]),
                            float(bottoms[col_i] + pct_val / 2.0),
                            f"{pct_val:.1f}%",
                            ha="center",
                            va="center",
                            fontsize=8.0,
                            fontweight="bold",
                            color="black",
                        )

                bottoms += heights

            ax.set_xticks(x_pos)
            ax.set_xticklabels(["FALSE", "TRUE"], fontsize=10, fontweight="bold")
            ax.set_ylim(0.0, 100.0)
            ax.set_ylabel("Percentage by Tag (%)", fontsize=9.5)
            ax.set_title(run_label, fontsize=11, fontweight="bold", pad=8)

        for empty_idx in range(n_plots, len(flat_axes)):
            flat_axes[empty_idx].set_visible(False)

        handles, labels = flat_axes[0].get_legend_handles_labels()
        fig.legend(
            handles[::-1],
            labels[::-1],
            title=f"Score Groups (1–{max_groups})",
            bbox_to_anchor=(1.02, 0.92),
            loc="upper left",
            frameon=True,
        )
        fig.suptitle(
            f"{title_prefix} — Split Groups ({split_name.capitalize()})",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )

        out_path = dest_dir / f"SplitsChart_score_groups_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _render_dataset_splits(
        self,
        data: list[tuple[str, dict[str, np.ndarray]]],
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render sample volume and class-balance charts across train, val, and test splits."""
        n_runs = len(data)
        fig, axes = plt.subplots(
            n_runs,
            2,
            figsize=(11.5, 4.3 * n_runs),
            squeeze=False,
        )

        for row_idx, (run_label, split_map) in enumerate(data):
            ax_vol = axes[row_idx, 0]
            ax_bal = axes[row_idx, 1]

            ordered_splits = [s for s in self.DATASET_SPLITS if s in split_map]
            split_labels = [s.capitalize() for s in ordered_splits]
            x_pos = np.arange(len(ordered_splits))
            matrix = np.vstack([split_map[s] for s in ordered_splits])  # (n_splits, n_classes)
            n_classes = matrix.shape[1]

            split_totals = matrix.sum(axis=1)
            grand_total = float(split_totals.sum())

            # Left panel: absolute sample counts and split share
            bottoms_vol = np.zeros(len(ordered_splits), dtype=float)
            bottoms_bal = np.zeros(len(ordered_splits), dtype=float)
            row_pcts = np.divide(
                matrix,
                split_totals[:, None],
                out=np.zeros_like(matrix),
                where=split_totals[:, None] != 0,
            ) * 100.0

            for c in range(n_classes):
                color = self.colourblind_palette[c % len(self.colourblind_palette)]
                class_label = f"Class {c}" if row_idx == 0 else None

                ax_vol.bar(
                    x_pos,
                    matrix[:, c],
                    bottom=bottoms_vol,
                    width=0.55,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    label=class_label,
                )
                bottoms_vol += matrix[:, c]

                ax_bal.bar(
                    x_pos,
                    row_pcts[:, c],
                    bottom=bottoms_bal,
                    width=0.55,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                )
                for s_i, pct_val in enumerate(row_pcts[:, c]):
                    if pct_val >= 6.0:
                        ax_bal.text(
                            float(x_pos[s_i]),
                            float(bottoms_bal[s_i] + pct_val / 2.0),
                            f"{pct_val:.1f}%",
                            ha="center",
                            va="center",
                            fontsize=8.0,
                            fontweight="bold",
                            color="white",
                        )
                bottoms_bal += row_pcts[:, c]

            y_pad = max(float(split_totals.max()) * 0.02, 0.5)
            for s_i, tot in enumerate(split_totals):
                share = (tot / grand_total * 100.0) if grand_total > 0 else 0.0
                ax_vol.text(
                    float(x_pos[s_i]),
                    float(tot + y_pad),
                    f"{round(tot)}\n({share:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

            ax_vol.set_xticks(x_pos)
            ax_vol.set_xticklabels(split_labels, fontsize=9.5, fontweight="bold")
            ax_vol.set_ylim(0.0, max(float(split_totals.max()) * 1.18, 1.0))
            ax_vol.set_ylabel("Sample Count", fontsize=9.5)
            ax_vol.set_title(f"{run_label} — Split Volume & Ratio", fontsize=10.5, pad=8)

            ax_bal.set_xticks(x_pos)
            ax_bal.set_xticklabels(split_labels, fontsize=9.5, fontweight="bold")
            ax_bal.set_ylim(0.0, 100.0)
            ax_bal.set_ylabel("Class Proportion (%)", fontsize=9.5)
            ax_bal.set_title(f"{run_label} — Class Balance Across Splits", fontsize=10.5, pad=8)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title="Classes",
            bbox_to_anchor=(1.02, 0.92),
            loc="upper left",
            frameon=True,
        )
        fig.suptitle(
            f"{title_prefix} — Dataset Split Comparison",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )

        out_path = dest_dir / f"SplitsChart_dataset_splits_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path
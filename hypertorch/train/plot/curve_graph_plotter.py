from collections.abc import Callable, Sequence
from pathlib import Path
import re
from statistics import NormalDist
from typing import Any

import numpy as np

from hypertorch.train.plot.plot_utils import (
    calculate_grid_dims,
    detect_indexed_metric_count,
    fetch_last_split_value,
    fetch_split_vector,
    normalize_metrics,
    resolve_dest_dir,
    resolve_plots_dir,
    resolve_run_label,
    resolve_run_naming,
    resolve_split_with_fallback,
    validate_metrics_list,
)
from hypertorch.train.plot.plotter import Plotter
from hypertorch.types.parsed_metrics import ParsedMetrics

ThresholdRunEntry = tuple[str, dict[str, np.ndarray]]
ThresholdPanel = tuple[str | None, list[ThresholdRunEntry]]
CalibrationRunEntry = tuple[str, np.ndarray, np.ndarray, np.ndarray | None, float | None]


class CurveGraphPlotter(Plotter):
    CONFUSION_KEYS: tuple[str, ...] = ("tp", "fp", "tn", "fn")
    THRESHOLD_PATTERN: re.Pattern[str] = re.compile(r"^(tp|fp|tn|fn)_t(\d+)$")
    MULTICLASS_THRESHOLD_PATTERN: re.Pattern[str] = re.compile(r"^(tp|fp|tn|fn)_c(\d+)_t(\d+)$")
    CALIBRATION_PATTERN: re.Pattern[str] = re.compile(r"^cal_(conf|acc)_(\d+)$")
    DET_TICK_PROBS: tuple[float, ...] = (0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99)
    PRIMARY_SPLIT: str = "test"
    FALLBACK_SPLIT: str = "val"

    def __init__(
        self,
        roc: bool = False,
        toc: bool = False,
        det: bool = False,
        pr: bool = False,
        calibration: bool = False,
        cumulative: bool = False,
        residuals: bool = False,
    ) -> None:
        """
        Renders evaluation curves from logged metrics.
        Supports ROC, TOC, DET, Precision-Recall, Calibration, Cumulative, and Residuals.
        """
        if not any((roc, toc, det, pr, calibration, cumulative, residuals)):
            raise ValueError(
                "At least one curve type "
                "(roc, toc, det, pr, calibration, cumulative, residuals) must be enabled."
            )

        self.roc = roc
        self.toc = toc
        self.det = det
        self.pr = pr
        self.calibration = calibration
        self.cumulative = cumulative
        self.residuals = residuals

    @property
    def _needs_threshold_metrics(self) -> bool:
        return any((self.roc, self.toc, self.det, self.pr, self.cumulative))

    @property
    def _needs_calibration_metrics(self) -> bool:
        return any((self.calibration, self.residuals))

    @staticmethod
    def _require_keys(requested: set[str] | None, required: set[str], desc: str) -> None:
        if requested is not None and not required.issubset(requested):
            raise ValueError(f"metric_names must include all required {desc} keys.")

    @classmethod
    def _detect_threshold_count(cls, parsed: ParsedMetrics) -> int:
        """Detect and validate the number of binary threshold steps logged in ParsedMetrics."""
        return detect_indexed_metric_count(
            parsed,
            cls.THRESHOLD_PATTERN,
            ("tp_t", "fp_t", "tn_t", "fn_t"),
            "thresholded confusion metrics (tp_t{k}, fp_t{k}, tn_t{k}, "
            "fn_t{k} for at least 2 thresholds)",
            index_group=2,
        )

    @classmethod
    def _detect_threshold_schema(cls, parsed: ParsedMetrics) -> tuple[int | None, int]:
        """Detect binary `(None, n_thresh)` or multiclass `(n_classes, n_thresh)` threshold keys."""
        names = set(parsed.names())
        mc_matches = [
            (int(match.group(2)), int(match.group(3)))
            for name in names
            if (match := cls.MULTICLASS_THRESHOLD_PATTERN.match(name)) is not None
        ]
        if mc_matches:
            n_classes = max(c for c, _ in mc_matches) + 1
            n_thresh = max(t for _, t in mc_matches) + 1
            expected = {
                f"{k}_c{c}_t{t}"
                for c in range(n_classes)
                for t in range(n_thresh)
                for k in cls.CONFUSION_KEYS
            }
            if n_classes >= 2 and n_thresh >= 2 and expected.issubset(names):
                return n_classes, n_thresh

            run_id = parsed.experiment_name or "unknown"
            raise ValueError(
                f"ParsedMetrics '{run_id}' does not contain complete multiclass thresholded "
                "confusion metrics (tp_c{c}_t{k}, fp_c{c}_t{k}, tn_c{c}_t{k}, fn_c{c}_t{k} "
                "for at least 2 classes and 2 thresholds)."
            )

        return None, cls._detect_threshold_count(parsed)

    @classmethod
    def _detect_calibration_bins(cls, parsed: ParsedMetrics) -> int:
        """Detect and validate the number of calibration bins logged in ParsedMetrics."""
        return detect_indexed_metric_count(
            parsed,
            cls.CALIBRATION_PATTERN,
            ("cal_conf_", "cal_acc_"),
            "calibration metrics (cal_conf_{b}, cal_acc_{b} for at least 2 bins)",
            index_group=2,
        )

    @classmethod
    def _collect_threshold_data(
        cls,
        metrics_list: Sequence[ParsedMetrics],
        threshold_schemas: Sequence[tuple[int | None, int]],
        split_name: str,
    ) -> list[ThresholdPanel]:
        """Extract thresholded TP/FP/TN/FN arrays per panel (binary or multiclass OvR)."""
        if not metrics_list:
            return []

        n_classes = threshold_schemas[0][0]
        class_specs: list[tuple[int | None, str | None]] = (
            [(None, None)]
            if n_classes is None
            else [(c_idx, f"Class {c_idx}") for c_idx in range(n_classes)]
        )

        panels: list[ThresholdPanel] = []
        for class_idx, title in class_specs:
            entries: list[ThresholdRunEntry] = []
            for idx, (m, (_, n_thresh)) in enumerate(
                zip(metrics_list, threshold_schemas, strict=True)
            ):
                arrays = cls._fetch_threshold_arrays(m, n_thresh, split_name, class_idx)
                if arrays is not None:
                    entries.append((resolve_run_label(m, idx), arrays))
            if entries:
                panels.append((title, entries))

        return panels

    @classmethod
    def _fetch_threshold_arrays(
        cls,
        parsed: ParsedMetrics,
        n_thresh: int,
        split_name: str,
        class_idx: int | None,
    ) -> dict[str, np.ndarray] | None:
        """Fetch TP/FP/TN/FN vectors for a binary run or a single OvR class."""
        arrays: dict[str, np.ndarray] = {}
        suffix = f"_c{class_idx}_t" if class_idx is not None else "_t"
        for k in cls.CONFUSION_KEYS:
            vec = fetch_split_vector(
                parsed, [f"{k}{suffix}{i}" for i in range(n_thresh)], split_name
            )
            if vec is None:
                return None
            arrays[k] = vec
        return arrays

    @classmethod
    def _collect_calibration_data(
        cls,
        metrics_list: Sequence[ParsedMetrics],
        calibration_bins: Sequence[int],
        split_name: str,
    ) -> list[CalibrationRunEntry]:
        """Extract calibration (confidence, accuracy, optional bin counts & ECE) per run."""
        collected: list[CalibrationRunEntry] = []
        for idx, (m, n_bins) in enumerate(zip(metrics_list, calibration_bins, strict=True)):
            confs = fetch_split_vector(m, [f"cal_conf_{b}" for b in range(n_bins)], split_name)
            accs = fetch_split_vector(m, [f"cal_acc_{b}" for b in range(n_bins)], split_name)
            if confs is None or accs is None:
                continue
            counts = fetch_split_vector(m, [f"cal_count_{b}" for b in range(n_bins)], split_name)
            ece = fetch_last_split_value(m, "ece", split_name)
            collected.append((resolve_run_label(m, idx), confs, accs, counts, ece))
        return collected

    def _run_style(self, idx: int) -> tuple[str, str]:
        return (
            self.colourblind_palette[idx % len(self.colourblind_palette)],
            self.marker_succession[idx % len(self.marker_succession)],
        )

    @staticmethod
    def _safe_div(num: np.ndarray, den: np.ndarray, default: float = 0.0) -> np.ndarray:
        return np.divide(num, den, out=np.full_like(num, default, dtype=float), where=den != 0)

    @staticmethod
    def _trapezoid_area(y: np.ndarray, x: np.ndarray) -> float:
        """Compute area under curve via the trapezoidal rule (NumPy 1.x & 2.x safe)."""
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))

    @staticmethod
    def _ece_label(run_label: str, ece: float | None) -> str:
        return f"{run_label} (ECE = {ece:.4f})" if ece is not None else run_label

    @staticmethod
    def _style_ax(
        ax: Any,
        xlabel: str,
        ylabel: str,
        *,
        xlim: tuple[float, float] | None = (0.0, 1.0),
        ylim: tuple[float, float] | None = (0.0, 1.02),
        legend_loc: str | None = None,
    ) -> None:
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if legend_loc is not None:
            ax.legend(loc=legend_loc, framealpha=0.85)

    @staticmethod
    def _save_figure(
        fig: Any, dest_dir: Path, tag: str, split_name: str, suffix: str, plt: Any
    ) -> Path:
        out_path = dest_dir / f"CurveGraph_{tag}_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _validate_curve_requirements(
        self,
        metrics_list: Sequence[ParsedMetrics],
        metric_names: list[str] | None,
    ) -> tuple[list[tuple[int | None, int]], list[int]]:
        """Validate required threshold and calibration keys across all runs."""
        threshold_schemas: list[tuple[int | None, int]] = []
        calibration_bins: list[int] = []
        requested = set(metric_names) if metric_names is not None else None

        for m in metrics_list:
            if self._needs_threshold_metrics:
                n_classes, n_thresh = self._detect_threshold_schema(m)
                threshold_schemas.append((n_classes, n_thresh))
                if n_classes is None:
                    req = {f"{k}_t{i}" for i in range(n_thresh) for k in self.CONFUSION_KEYS}
                    self._require_keys(requested, req, "thresholded (tp_t*, fp_t*, tn_t*, fn_t*)")
                else:
                    req = {
                        f"{k}_c{c}_t{i}"
                        for c in range(n_classes)
                        for i in range(n_thresh)
                        for k in self.CONFUSION_KEYS
                    }
                    self._require_keys(
                        requested,
                        req,
                        "multiclass thresholded (tp_c*_t*, fp_c*_t*, tn_c*_t*, fn_c*_t*)",
                    )

            if self._needs_calibration_metrics:
                n_bins = self._detect_calibration_bins(m)
                calibration_bins.append(n_bins)
                req = {f"cal_{k}_{b}" for b in range(n_bins) for k in ("conf", "acc")}
                self._require_keys(requested, req, "calibration (cal_conf_*, cal_acc_*)")

        if threshold_schemas and len({n_cls for n_cls, _ in threshold_schemas}) > 1:
            raise ValueError(
                "All ParsedMetrics runs must share the same classification mode and "
                "number of classes for threshold curves."
            )

        return threshold_schemas, calibration_bins

    def _render_threshold_figure(
        self,
        panels: list[ThresholdPanel],
        draw_fn: Callable[[Any, list[ThresholdRunEntry]], None],
        curve_title: str,
        filename_tag: str,
        split_name: str,
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render a single binary panel or a multiclass OvR grid into one image file."""
        heading = f"{title_prefix} {curve_title} ({split_name.capitalize()})"
        if len(panels) == 1 and panels[0][0] is None:
            fig, ax = plt.subplots(figsize=(8.0, 5.5))
            draw_fn(ax, panels[0][1])
            ax.set_title(heading, fontsize=12, pad=10)
        else:
            n_plots = len(panels)
            n_cols, n_rows = calculate_grid_dims(n_plots)
            fig, axes = plt.subplots(
                n_rows, n_cols, figsize=(6.4 * n_cols, 5.0 * n_rows), squeeze=False
            )
            flat_axes = axes.flatten()
            for idx, (class_title, run_entries) in enumerate(panels):
                draw_fn(flat_axes[idx], run_entries)
                flat_axes[idx].set_title(
                    class_title or f"Class {idx}", fontsize=11, fontweight="bold", pad=8
                )
            for empty_idx in range(n_plots, len(flat_axes)):
                flat_axes[empty_idx].set_visible(False)
            fig.suptitle(heading, fontsize=13, fontweight="bold", y=1.01)

        return self._save_figure(fig, dest_dir, filename_tag, split_name, suffix, plt)

    def _draw_cumulative_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Cumulative Distribution (ECDF / KS) curve onto an axis."""
        for idx, (run_label, arr) in enumerate(data):
            tp, fp, tn, fn = arr["tp"], arr["fp"], arr["tn"], arr["fn"]
            thresholds = np.linspace(0.0, 1.0, len(tp))
            neg_cdf = self._safe_div(tn, fp + tn)
            pos_cdf = self._safe_div(fn, tp + fn)

            ks_diffs = np.abs(neg_cdf - pos_cdf)
            ks_idx = int(np.argmax(ks_diffs))
            color, marker = self._run_style(idx)

            ax.plot(
                thresholds,
                neg_cdf,
                color=color,
                linestyle="--",
                marker=marker,
                markersize=3.5,
                linewidth=1.6,
                label=f"{run_label} Negative",
            )
            ax.plot(
                thresholds,
                pos_cdf,
                color=color,
                linestyle="-",
                marker=marker,
                markersize=3.5,
                linewidth=1.8,
                label=f"{run_label} Positive (KS = {float(ks_diffs[ks_idx]):.4f})",
            )
            ax.vlines(
                x=float(thresholds[ks_idx]),
                ymin=float(min(neg_cdf[ks_idx], pos_cdf[ks_idx])),
                ymax=float(max(neg_cdf[ks_idx], pos_cdf[ks_idx])),
                colors=color,
                linestyles=":",
                linewidth=1.4,
                alpha=0.85,
            )

        self._style_ax(ax, "Score Threshold", "Cumulative Proportion", legend_loc="lower right")

    def _draw_roc_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the ROC curve onto an axis."""
        for idx, (run_label, arr) in enumerate(data):
            fpr = self._safe_div(arr["fp"], arr["fp"] + arr["tn"])
            tpr = self._safe_div(arr["tp"], arr["tp"] + arr["fn"])
            order = np.lexsort((tpr, fpr))
            fpr_s, tpr_s = fpr[order], tpr[order]
            color, marker = self._run_style(idx)
            ax.plot(
                fpr_s,
                tpr_s,
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=f"{run_label} (AUC = {self._trapezoid_area(tpr_s, fpr_s):.4f})",
            )

        ax.plot([0.0, 1.0], [0.0, 1.0], "--", color="#666666", linewidth=1.2, label="Random")
        self._style_ax(
            ax, "False Positive Rate (FPR)", "True Positive Rate (TPR)", legend_loc="lower right"
        )

    def _draw_pr_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Precision-Recall curve onto an axis."""
        for idx, (run_label, arr) in enumerate(data):
            recall = self._safe_div(arr["tp"], arr["tp"] + arr["fn"])
            precision = self._safe_div(arr["tp"], arr["tp"] + arr["fp"], default=1.0)
            order = np.lexsort((-precision, recall))
            rec_s, prec_s = recall[order], precision[order]
            color, marker = self._run_style(idx)
            ax.plot(
                rec_s,
                prec_s,
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=f"{run_label} (AP = {self._trapezoid_area(prec_s, rec_s):.4f})",
            )

        self._style_ax(ax, "Recall", "Precision", legend_loc="lower left")

    def _draw_det_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Detection Error Tradeoff (DET) curve on normal-deviate axes."""
        norm = NormalDist()
        for idx, (run_label, arr) in enumerate(data):
            fpr = np.clip(self._safe_div(arr["fp"], arr["fp"] + arr["tn"]), 1e-4, 1.0 - 1e-4)
            fnr = np.clip(self._safe_div(arr["fn"], arr["tp"] + arr["fn"]), 1e-4, 1.0 - 1e-4)
            x_det = np.array([norm.inv_cdf(float(v)) for v in fpr])
            y_det = np.array([norm.inv_cdf(float(v)) for v in fnr])
            order = np.argsort(x_det)
            color, marker = self._run_style(idx)
            ax.plot(
                x_det[order],
                y_det[order],
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=run_label,
            )

        tick_locs = [norm.inv_cdf(p) for p in self.DET_TICK_PROBS]
        tick_labels = [f"{p * 100:g}%" for p in self.DET_TICK_PROBS]
        ax.set_xticks(tick_locs)
        ax.set_xticklabels(tick_labels)
        ax.set_yticks(tick_locs)
        ax.set_yticklabels(tick_labels)
        self._style_ax(
            ax,
            "False Positive Rate (FPR)",
            "False Negative Rate (FNR)",
            xlim=None,
            ylim=None,
            legend_loc="upper right",
        )

    def _draw_toc_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Total Operating Characteristic (TOC) curve onto an axis."""
        ref_arr = data[0][1]
        positives = float((ref_arr["tp"] + ref_arr["fn"])[0])
        negatives = float((ref_arr["fp"] + ref_arr["tn"])[0])
        total = positives + negatives

        for xs, ys, ls, col, lbl in (
            ([0.0, positives, total], [0.0, positives, positives], ":", "#444444", "Maximum"),
            ([0.0, negatives, total], [0.0, 0.0, positives], ":", "#888888", "Minimum"),
            ([0.0, total], [0.0, positives], "--", "#666666", "Uniform"),
        ):
            ax.plot(xs, ys, linestyle=ls, color=col, linewidth=1.2, label=lbl)

        for idx, (run_label, arr) in enumerate(data):
            hits = arr["tp"]
            hits_plus_fa = arr["tp"] + arr["fp"]
            order = np.argsort(hits_plus_fa)
            color, marker = self._run_style(idx)
            ax.plot(
                hits_plus_fa[order],
                hits[order],
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=run_label,
            )

        self._style_ax(
            ax,
            "Hits + False Alarms (TP + FP)",
            "Hits (TP)",
            xlim=(0.0, max(total, 1.0)),
            ylim=(0.0, max(positives * 1.05, 1.0)),
            legend_loc="lower right",
        )

    def _render_calibration(
        self,
        data: list[CalibrationRunEntry],
        split_name: str,
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render and save the Calibration Curve (Reliability Diagram)."""
        fig, ax = plt.subplots(figsize=(8.0, 5.5))
        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            "--",
            color="#666666",
            linewidth=1.2,
            label="Perfectly Calibrated",
        )

        for idx, (run_label, confs, accs, _, ece) in enumerate(data):
            order = np.argsort(confs)
            color, marker = self._run_style(idx)
            ax.plot(
                confs[order],
                accs[order],
                color=color,
                marker=marker,
                markersize=5.0,
                linewidth=1.8,
                label=self._ece_label(run_label, ece),
            )

        ax.set_title(
            f"{title_prefix} Calibration Curve ({split_name.capitalize()})", fontsize=12, pad=10
        )
        self._style_ax(
            ax, "Mean Predicted Confidence", "Empirical Accuracy", legend_loc="upper left"
        )
        return self._save_figure(fig, dest_dir, "Calibration", split_name, suffix, plt)

    def _render_residuals(
        self,
        data: list[CalibrationRunEntry],
        split_name: str,
        title_prefix: str,
        suffix: str,
        dest_dir: Path,
        plt: Any,
    ) -> Path:
        """Render and save a two-panel Binned Residuals plot."""
        fig, (ax_res, ax_cnt) = plt.subplots(
            2, 1, figsize=(8.0, 6.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        ax_res.axhline(0.0, linestyle="--", color="#666666", linewidth=1.2, label="Zero Residual")

        n_runs, n_bins = len(data), len(data[0][1])
        bar_width = (0.75 / max(n_bins, 1)) / max(n_runs, 1)
        any_counts = False

        for idx, (run_label, confs, accs, counts, ece) in enumerate(data):
            order = np.argsort(confs)
            confs_s = confs[order]
            res_s = accs[order] - confs_s
            color, marker = self._run_style(idx)
            offset = (idx - (n_runs - 1) / 2.0) * bar_width

            ax_res.bar(
                confs_s + offset, res_s, width=bar_width, color=color, edgecolor=color, alpha=0.25
            )
            ax_res.plot(
                confs_s,
                res_s,
                color=color,
                marker=marker,
                markersize=5.0,
                linewidth=1.8,
                label=self._ece_label(run_label, ece),
            )
            if counts is not None:
                any_counts = True
                ax_cnt.bar(
                    confs_s + offset,
                    counts[order],
                    width=bar_width,
                    color=color,
                    edgecolor="black",
                    linewidth=0.4,
                    alpha=0.75,
                )

        if not any_counts:
            ax_cnt.text(
                0.5,
                0.5,
                "Sample counts (cal_count_*) not logged",
                ha="center",
                va="center",
                transform=ax_cnt.transAxes,
                fontsize=9,
                color="#666666",
            )
            ax_cnt.set_yticks([])

        ax_res.set_title(
            f"{title_prefix} Binned Residuals ({split_name.capitalize()})", fontsize=12, pad=10
        )
        self._style_ax(ax_res, "", "Residual (Accuracy - Confidence)", ylim=None, legend_loc="best")
        self._style_ax(ax_cnt, "Mean Predicted Confidence", "Sample Count", ylim=None)
        return self._save_figure(fig, dest_dir, "Residuals", split_name, suffix, plt)

    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        """Render and save enabled evaluation curves for test splits (fallback: val)."""
        plt = self._init_plotting()
        metrics_list = normalize_metrics(metrics)
        validate_metrics_list(metrics_list)

        threshold_schemas, calibration_bins = self._validate_curve_requirements(
            metrics_list, metric_names
        )

        thresh_split: str = self.PRIMARY_SPLIT
        thresh_panels: list[ThresholdPanel] = []
        if self._needs_threshold_metrics:
            thresh_split, thresh_panels = resolve_split_with_fallback(
                lambda s: self._collect_threshold_data(metrics_list, threshold_schemas, s),
                self.PRIMARY_SPLIT,
                self.FALLBACK_SPLIT,
            )

        cal_split: str = self.PRIMARY_SPLIT
        cal_data: list[CalibrationRunEntry] = []
        if self._needs_calibration_metrics:
            cal_split, cal_data = resolve_split_with_fallback(
                lambda s: self._collect_calibration_data(metrics_list, calibration_bins, s),
                self.PRIMARY_SPLIT,
                self.FALLBACK_SPLIT,
            )

        if not thresh_panels and not cal_data:
            return []

        plots_dir = resolve_plots_dir(metrics_list, output_dir, create_subfolder)
        is_multi = len(metrics_list) > 1
        title_prefix, suffix = resolve_run_naming(is_multi, metrics_list[0].experiment_name or "0")
        dest_dir = resolve_dest_dir(
            plots_dir=plots_dir,
            is_multi=is_multi,
            total_runs=len(metrics_list),
            create_subfolder=create_subfolder,
        )

        saved_plots: list[Path] = []
        if thresh_panels:
            threshold_specs: tuple[
                tuple[bool, Callable[[Any, list[ThresholdRunEntry]], None], str, str],
                ...,
            ] = (
                (self.roc, self._draw_roc_ax, "ROC Curve", "ROC"),
                (self.pr, self._draw_pr_ax, "Precision-Recall Curve", "PR"),
                (self.det, self._draw_det_ax, "DET Curve", "DET"),
                (self.toc, self._draw_toc_ax, "TOC Curve", "TOC"),
                (
                    self.cumulative,
                    self._draw_cumulative_ax,
                    "Cumulative Distribution / KS",
                    "Cumulative",
                ),
            )
            saved_plots.extend(
                self._render_threshold_figure(
                    thresh_panels,
                    draw_fn,
                    title,
                    tag,
                    thresh_split,
                    title_prefix,
                    suffix,
                    dest_dir,
                    plt,
                )
                for enabled, draw_fn, title, tag in threshold_specs
                if enabled
            )

        if cal_data:
            for enabled, render_fn in (
                (self.calibration, self._render_calibration),
                (self.residuals, self._render_residuals),
            ):
                if enabled:
                    saved_plots.append(
                        render_fn(cal_data, cal_split, title_prefix, suffix, dest_dir, plt)
                    )

        return saved_plots

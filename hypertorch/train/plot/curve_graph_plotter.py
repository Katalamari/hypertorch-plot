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
    THRESHOLD_PATTERN: re.Pattern[str] = re.compile(r"^(tp|fp|tn|fn)_t(\d+)$")
    MULTICLASS_THRESHOLD_PATTERN: re.Pattern[str] = re.compile(r"^(tp|fp|tn|fn)_c(\d+)_t(\d+)$")
    CALIBRATION_PATTERN: re.Pattern[str] = re.compile(r"^cal_(conf|acc)_(\d+)$")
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
        Currently supports ROC, TOC, DET, Precision-Recall, Calibration, Cumulative, and Residuals.

        Args:
            roc: Enable Receiver Operating Characteristic (ROC) curve.
            toc: Enable Total Operating Characteristic (TOC) curve.
            det: Enable Detection Error Tradeoff (DET) curve.
            pr: Enable Precision-Recall (PR) curve.
            calibration: Enable Calibration Curve (Reliability Diagram).
            cumulative: Enable Cumulative Distribution (ECDF / KS) curve.
            residuals: Enable Binned Calibration Residuals plot.
        """
        if not any((roc, toc, det, pr, calibration, cumulative, residuals)):
            raise ValueError(
                "At least one curve type "
                "(roc, toc, det, pr, calibration, cumulative, residuals) must be enabled."
            )

        self.roc: bool = roc
        self.toc: bool = toc
        self.det: bool = det
        self.pr: bool = pr
        self.calibration: bool = calibration
        self.cumulative: bool = cumulative
        self.residuals: bool = residuals

    @property
    def _needs_threshold_metrics(self) -> bool:
        """Return True if any threshold-based curve (ROC, TOC, DET, PR, Cumulative) is enabled."""
        return any((self.roc, self.toc, self.det, self.pr, self.cumulative))

    @property
    def _needs_calibration_metrics(self) -> bool:
        """Return True if any calibration-based curve (Calibration, Residuals) is enabled."""
        return any((self.calibration, self.residuals))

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
                if requested is not None:
                    if n_classes is None:
                        req = {
                            f"{k}_t{i}" for i in range(n_thresh) for k in ("tp", "fp", "tn", "fn")
                        }
                        if not req.issubset(requested):
                            raise ValueError(
                                "metric_names must include all required thresholded "
                                "(tp_t*, fp_t*, tn_t*, fn_t*) keys."
                            )
                    else:
                        req = {
                            f"{k}_c{c}_t{i}"
                            for c in range(n_classes)
                            for i in range(n_thresh)
                            for k in ("tp", "fp", "tn", "fn")
                        }
                        if not req.issubset(requested):
                            raise ValueError(
                                "metric_names must include all required multiclass thresholded "
                                "(tp_c*_t*, fp_c*_t*, tn_c*_t*, fn_c*_t*) keys."
                            )

            if self._needs_calibration_metrics:
                n_bins = self._detect_calibration_bins(m)
                calibration_bins.append(n_bins)
                if requested is not None:
                    req = {f"cal_{k}_{b}" for b in range(n_bins) for k in ("conf", "acc")}
                    if not req.issubset(requested):
                        raise ValueError(
                            "metric_names must include all required calibration "
                            "(cal_conf_*, cal_acc_*) keys."
                        )

        if threshold_schemas:
            unique_class_counts = {n_cls for n_cls, _ in threshold_schemas}
            if len(unique_class_counts) > 1:
                raise ValueError(
                    "All ParsedMetrics runs must share the same classification mode and "
                    "number of classes for threshold curves."
                )
            n_classes = threshold_schemas[0][0]

        return threshold_schemas, calibration_bins

    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        """
        Render and save enabled evaluation curves for test splits.
        Fallback on latest val otherwise.
        """
        plt = self._init_plotting()
        metrics_list = normalize_metrics(metrics)
        validate_metrics_list(metrics_list)

        threshold_schemas, calibration_bins = self._validate_curve_requirements(
            metrics_list, metric_names
        )

        plots_dir = resolve_plots_dir(metrics_list, output_dir, create_subfolder)
        is_multi = len(metrics_list) > 1
        first_run_name = metrics_list[0].experiment_name or "0"
        title_prefix, suffix = resolve_run_naming(is_multi, first_run_name)
        dest_dir = resolve_dest_dir(
            plots_dir=plots_dir,
            is_multi=is_multi,
            total_runs=len(metrics_list),
            create_subfolder=create_subfolder,
        )

        saved_plots: list[Path] = []

        if self._needs_threshold_metrics:
            thresh_split, thresh_panels = self._resolve_threshold_data(
                metrics_list, threshold_schemas
            )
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
                for enabled, draw_fn, curve_title, filename_tag in threshold_specs:
                    if enabled:
                        saved_plots.append(
                            self._render_threshold_figure(
                                panels=thresh_panels,
                                draw_fn=draw_fn,
                                curve_title=curve_title,
                                filename_tag=filename_tag,
                                split_name=thresh_split,
                                title_prefix=title_prefix,
                                suffix=suffix,
                                dest_dir=dest_dir,
                                plt=plt,
                            )
                        )

        if self._needs_calibration_metrics:
            cal_split, cal_data = self._resolve_calibration_data(metrics_list, calibration_bins)
            if cal_data:
                calibration_renderers = (
                    (self.calibration, self._render_calibration),
                    (self.residuals, self._render_residuals),
                )
                saved_plots.extend(
                    render_fn(cal_data, cal_split, title_prefix, suffix, dest_dir, plt)
                    for enabled, render_fn in calibration_renderers
                    if enabled
                )

        return saved_plots

    @classmethod
    def _resolve_threshold_data(
        cls,
        metrics_list: Sequence[ParsedMetrics],
        threshold_schemas: Sequence[tuple[int | None, int]],
    ) -> tuple[str, list[ThresholdPanel]]:
        """Collect threshold panels from the primary (test) split, falling back to val."""
        return resolve_split_with_fallback(
            lambda split: cls._collect_threshold_data(metrics_list, threshold_schemas, split),
            cls.PRIMARY_SPLIT,
            cls.FALLBACK_SPLIT,
        )

    @classmethod
    def _resolve_calibration_data(
        cls,
        metrics_list: Sequence[ParsedMetrics],
        calibration_bins: Sequence[int],
    ) -> tuple[str, list[CalibrationRunEntry]]:
        """Collect calibration metrics from the primary (test) split, falling back to val."""
        return resolve_split_with_fallback(
            lambda split: cls._collect_calibration_data(metrics_list, calibration_bins, split),
            cls.PRIMARY_SPLIT,
            cls.FALLBACK_SPLIT,
        )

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
                for k in ("tp", "fp", "tn", "fn")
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
        """
        Extract thresholded TP/FP/TN/FN arrays per panel for each run containing the split.

        Binary schemas yield a single `(None, entries)` panel; multiclass schemas yield one
        `(class_title, entries)` OvR panel per class.
        """
        if not metrics_list:
            return []

        n_classes = threshold_schemas[0][0]
        if n_classes is None:
            entries: list[ThresholdRunEntry] = []
            for idx, (m, (_, n_thresh)) in enumerate(
                zip(metrics_list, threshold_schemas, strict=True)
            ):
                arrays = cls._fetch_threshold_arrays(m, n_thresh, split_name, class_idx=None)
                if arrays is not None:
                    entries.append((resolve_run_label(m, idx), arrays))
            return [(None, entries)] if entries else []

        panels: list[ThresholdPanel] = []
        for c_idx in range(n_classes):
            class_entries: list[ThresholdRunEntry] = []
            for idx, (m, (_, n_thresh)) in enumerate(
                zip(metrics_list, threshold_schemas, strict=True)
            ):
                arrays = cls._fetch_threshold_arrays(m, n_thresh, split_name, class_idx=c_idx)
                if arrays is not None:
                    class_entries.append((resolve_run_label(m, idx), arrays))
            if class_entries:
                title = f"Class {c_idx}"
                panels.append((title, class_entries))

        return panels

    @staticmethod
    def _fetch_threshold_arrays(
        parsed: ParsedMetrics,
        n_thresh: int,
        split_name: str,
        class_idx: int | None,
    ) -> dict[str, np.ndarray] | None:
        """Fetch TP/FP/TN/FN vectors for a binary run or a single OvR class."""
        arrays: dict[str, np.ndarray] = {}
        suffix = f"_c{class_idx}_t" if class_idx is not None else "_t"
        for k in ("tp", "fp", "tn", "fn"):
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
            label = resolve_run_label(m, idx)
            collected.append((label, confs, accs, counts, ece))

        return collected

    @staticmethod
    def _trapezoid_area(y: np.ndarray, x: np.ndarray) -> float:
        """Compute area under curve via the trapezoidal rule (NumPy 1.x & 2.x safe)."""
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))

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
        is_binary = len(panels) == 1 and panels[0][0] is None

        if is_binary:
            fig, ax = plt.subplots(figsize=(8.0, 5.5))
            draw_fn(ax, panels[0][1])
            ax.set_title(
                f"{title_prefix} {curve_title} ({split_name.capitalize()})",
                fontsize=12,
                pad=10,
            )
        else:
            n_plots = len(panels)
            n_cols, n_rows = calculate_grid_dims(n_plots)
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(6.4 * n_cols, 5.0 * n_rows),
                squeeze=False,
            )
            flat_axes = axes.flatten()

            for idx, (class_title, run_entries) in enumerate(panels):
                ax = flat_axes[idx]
                draw_fn(ax, run_entries)
                ax.set_title(class_title or f"Class {idx}", fontsize=11, fontweight="bold", pad=8)

            for empty_idx in range(n_plots, len(flat_axes)):
                flat_axes[empty_idx].set_visible(False)

            fig.suptitle(
                f"{title_prefix} — {curve_title} ({split_name.capitalize()})",
                fontsize=13,
                fontweight="bold",
                y=1.01,
            )

        out_path = dest_dir / f"CurveGraph_{filename_tag}_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _draw_cumulative_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Cumulative Distribution (ECDF / KS) curve onto an axis."""
        for idx, (run_label, arr) in enumerate(data):
            tp, fp, tn, fn = arr["tp"], arr["fp"], arr["tn"], arr["fn"]
            thresholds = np.linspace(0.0, 1.0, len(tp))

            neg_cdf = np.divide(tn, fp + tn, out=np.zeros_like(tn), where=(fp + tn) != 0)
            pos_cdf = np.divide(fn, tp + fn, out=np.zeros_like(fn), where=(tp + fn) != 0)

            ks_diffs = np.abs(neg_cdf - pos_cdf)
            ks_idx = int(np.argmax(ks_diffs))
            ks_val = float(ks_diffs[ks_idx])

            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]

            ax.plot(
                thresholds,
                neg_cdf,
                color=color,
                linestyle="--",
                marker=marker,
                markersize=3.5,
                linewidth=1.6,
                label=f"{run_label} — Negative",
            )
            ax.plot(
                thresholds,
                pos_cdf,
                color=color,
                linestyle="-",
                marker=marker,
                markersize=3.5,
                linewidth=1.8,
                label=f"{run_label} — Positive (KS = {ks_val:.4f})",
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

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Score Threshold")
        ax.set_ylabel("Cumulative Proportion")
        ax.legend(loc="lower right", framealpha=0.85)

    def _draw_roc_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the ROC curve onto an axis."""
        for idx, (run_label, arr) in enumerate(data):
            tp, fp, tn, fn = arr["tp"], arr["fp"], arr["tn"], arr["fn"]
            fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp), where=(fp + tn) != 0)
            tpr = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)

            order = np.argsort(fpr)
            fpr_sorted, tpr_sorted = fpr[order], tpr[order]
            auc_val = self._trapezoid_area(tpr_sorted, fpr_sorted)

            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]
            ax.plot(
                fpr_sorted,
                tpr_sorted,
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=f"{run_label} (AUC = {auc_val:.4f})",
            )

        ax.plot(
            [0.0, 1.0], [0.0, 1.0], linestyle="--", color="#666666", linewidth=1.2, label="Random"
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")
        ax.legend(loc="lower right", framealpha=0.85)

    def _draw_pr_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Precision-Recall curve onto an axis."""
        for idx, (run_label, arr) in enumerate(data):
            tp, fp, fn = arr["tp"], arr["fp"], arr["fn"]
            recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
            precision = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) != 0)

            order = np.argsort(recall)
            rec_sorted, prec_sorted = recall[order], precision[order]
            ap_val = self._trapezoid_area(prec_sorted, rec_sorted)

            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]
            ax.plot(
                rec_sorted,
                prec_sorted,
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=f"{run_label} (AP = {ap_val:.4f})",
            )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left", framealpha=0.85)

    def _draw_det_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Detection Error Tradeoff (DET) curve on normal-deviate axes."""
        norm = NormalDist()

        for idx, (run_label, arr) in enumerate(data):
            tp, fp, tn, fn = arr["tp"], arr["fp"], arr["tn"], arr["fn"]
            fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp), where=(fp + tn) != 0)
            fnr = np.divide(fn, tp + fn, out=np.zeros_like(fn), where=(tp + fn) != 0)

            fpr_clipped = np.clip(fpr, 1e-4, 1.0 - 1e-4)
            fnr_clipped = np.clip(fnr, 1e-4, 1.0 - 1e-4)

            x_det = np.array([norm.inv_cdf(float(v)) for v in fpr_clipped])
            y_det = np.array([norm.inv_cdf(float(v)) for v in fnr_clipped])

            order = np.argsort(x_det)
            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]
            ax.plot(
                x_det[order],
                y_det[order],
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=run_label,
            )

        tick_probs = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99]
        tick_locs = [norm.inv_cdf(p) for p in tick_probs]
        tick_labels = [f"{p * 100:g}%" for p in tick_probs]

        ax.set_xticks(tick_locs)
        ax.set_xticklabels(tick_labels)
        ax.set_yticks(tick_locs)
        ax.set_yticklabels(tick_labels)
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("False Negative Rate (FNR)")
        ax.legend(loc="upper right", framealpha=0.85)

    def _draw_toc_ax(self, ax: Any, data: list[ThresholdRunEntry]) -> None:
        """Draw the Total Operating Characteristic (TOC) curve onto an axis."""
        ref_arr = data[0][1]
        positives = float((ref_arr["tp"] + ref_arr["fn"])[0])
        negatives = float((ref_arr["fp"] + ref_arr["tn"])[0])
        total = positives + negatives

        # TOC parallelogram bounds and uniform baseline
        ax.plot(
            [0.0, positives, total],
            [0.0, positives, positives],
            linestyle=":",
            color="#444444",
            linewidth=1.2,
            label="Maximum",
        )
        ax.plot(
            [0.0, negatives, total],
            [0.0, 0.0, positives],
            linestyle=":",
            color="#888888",
            linewidth=1.2,
            label="Minimum",
        )
        ax.plot(
            [0.0, total],
            [0.0, positives],
            linestyle="--",
            color="#666666",
            linewidth=1.2,
            label="Uniform",
        )

        for idx, (run_label, arr) in enumerate(data):
            hits = arr["tp"]
            hits_plus_fa = arr["tp"] + arr["fp"]

            order = np.argsort(hits_plus_fa)
            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]
            ax.plot(
                hits_plus_fa[order],
                hits[order],
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.8,
                label=run_label,
            )

        ax.set_xlim(0.0, max(total, 1.0))
        ax.set_ylim(0.0, max(positives * 1.05, 1.0))
        ax.set_xlabel("Hits + False Alarms (TP + FP)")
        ax.set_ylabel("Hits (TP)")
        ax.legend(loc="lower right", framealpha=0.85)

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
            linestyle="--",
            color="#666666",
            linewidth=1.2,
            label="Perfectly Calibrated",
        )

        for idx, (run_label, confs, accs, _, ece) in enumerate(data):
            order = np.argsort(confs)
            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]
            legend_label = f"{run_label} (ECE = {ece:.4f})" if ece is not None else run_label
            ax.plot(
                confs[order],
                accs[order],
                color=color,
                marker=marker,
                markersize=5.0,
                linewidth=1.8,
                label=legend_label,
            )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(
            f"{title_prefix} — Calibration Curve ({split_name.capitalize()})",
            fontsize=12,
            pad=10,
        )
        ax.legend(loc="upper left", framealpha=0.85)

        out_path = dest_dir / f"CurveGraph_Calibration_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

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
            2,
            1,
            figsize=(8.0, 6.8),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )

        ax_res.axhline(
            0.0,
            linestyle="--",
            color="#666666",
            linewidth=1.2,
            label="Zero Residual",
        )

        n_runs = len(data)
        n_bins = len(data[0][1])
        bar_width = (0.75 / max(n_bins, 1)) / max(n_runs, 1)
        any_counts = False

        for idx, (run_label, confs, accs, counts, ece) in enumerate(data):
            order = np.argsort(confs)
            confs_s = confs[order]
            res_s = accs[order] - confs_s

            color = self.colourblind_palette[idx % len(self.colourblind_palette)]
            marker = self.marker_succession[idx % len(self.marker_succession)]
            offset = (idx - (n_runs - 1) / 2.0) * bar_width
            legend_label = f"{run_label} (ECE = {ece:.4f})" if ece is not None else run_label

            ax_res.bar(
                confs_s + offset,
                res_s,
                width=bar_width,
                color=color,
                edgecolor=color,
                alpha=0.25,
            )
            ax_res.plot(
                confs_s,
                res_s,
                color=color,
                marker=marker,
                markersize=5.0,
                linewidth=1.8,
                label=legend_label,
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

        ax_res.set_xlim(0.0, 1.0)
        ax_res.set_ylabel("Residual (Accuracy - Confidence)")
        ax_res.set_title(
            f"{title_prefix} — Binned Residuals ({split_name.capitalize()})",
            fontsize=12,
            pad=10,
        )
        ax_res.legend(loc="best", framealpha=0.85)

        ax_cnt.set_xlim(0.0, 1.0)
        ax_cnt.set_xlabel("Mean Predicted Confidence")
        ax_cnt.set_ylabel("Sample Count")

        out_path = dest_dir / f"CurveGraph_Residuals_{split_name}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from hypertorch.train.plot import CurveGraphPlotter
from hypertorch.train.plot.plot_utils import fetch_last_split_value
from hypertorch.types.parsed_metrics import ParsedMetrics


def _make_parsed_metrics(
    metric_frames: dict[str, pd.DataFrame],
    experiment_name: str = "run_0",
    experiment_dir: Path | None = None,
    x_col: str = "epoch",
    model_name: str | None = None,
    model_run: str | None = None,
    dataset: str | None = None,
) -> ParsedMetrics:
    """Create a real ParsedMetrics instance for unit testing."""
    parsed = ParsedMetrics(
        x_col=x_col,
        experiment_name=experiment_name,
        experiment_dir=experiment_dir,
        model_name=model_name,
        model_run=model_run,
        dataset=dataset,
    )
    for key, df in metric_frames.items():
        parsed.add(key, df)
    return parsed


def _make_df(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    """Build a metric DataFrame with (epoch, split, value) rows."""
    return pd.DataFrame(rows, columns=pd.Index(["epoch", "split", "value"]))


def _make_threshold_frames(
    num_thresholds: int = 5,
    splits: tuple[str, ...] = ("val", "test"),
) -> dict[str, pd.DataFrame]:
    """Create binary thresholded tp/fp/tn/fn DataFrames across requested splits."""
    frames: dict[str, pd.DataFrame] = {}
    positives = 50.0
    negatives = 50.0

    for t in range(num_thresholds):
        frac = t / max(num_thresholds - 1, 1)
        tp = positives * (1.0 - frac * 0.8)
        fn = positives - tp
        fp = negatives * (1.0 - frac)
        tn = negatives - fp

        for key, val in (("tp", tp), ("fp", fp), ("tn", tn), ("fn", fn)):
            rows: list[tuple[int, str, float]] = []
            for split in splits:
                rows.append((0, split, val * 0.5))
                rows.append((1, split, val))
            frames[f"{key}_t{t}"] = _make_df(rows)

    return frames


def _make_multiclass_threshold_frames(
    num_classes: int = 3,
    num_thresholds: int = 4,
    splits: tuple[str, ...] = ("val", "test"),
) -> dict[str, pd.DataFrame]:
    """Create multiclass OvR thresholded tp/fp/tn/fn DataFrames across requested splits."""
    frames: dict[str, pd.DataFrame] = {}
    positives = 40.0
    negatives = 80.0

    for c in range(num_classes):
        class_shift = 0.05 * c
        for t in range(num_thresholds):
            frac = t / max(num_thresholds - 1, 1)
            tp = positives * max(0.05, 1.0 - frac * (0.75 + class_shift))
            fn = positives - tp
            fp = negatives * max(0.0, 1.0 - frac * (0.95 - class_shift))
            tn = negatives - fp

            for key, val in (("tp", tp), ("fp", fp), ("tn", tn), ("fn", fn)):
                rows: list[tuple[int, str, float]] = []
                for split in splits:
                    rows.append((0, split, val * 0.5))
                    rows.append((1, split, val))
                frames[f"{key}_c{c}_t{t}"] = _make_df(rows)

    return frames


def _make_calibration_frames(
    num_bins: int = 4,
    splits: tuple[str, ...] = ("val", "test"),
    include_ece: bool = True,
    include_counts: bool = True,
) -> dict[str, pd.DataFrame]:
    """Create calibration bin DataFrames across requested splits."""
    frames: dict[str, pd.DataFrame] = {}
    for b in range(num_bins):
        conf = (b + 0.5) / num_bins
        acc = min(1.0, conf * 0.95)
        count = float((b + 1) * 25)
        frames[f"cal_conf_{b}"] = _make_df([(0, s, conf) for s in splits])
        frames[f"cal_acc_{b}"] = _make_df([(0, s, acc) for s in splits])
        if include_counts:
            frames[f"cal_count_{b}"] = _make_df([(0, s, count) for s in splits])

    if include_ece:
        frames["ece"] = _make_df([(0, s, 0.042) for s in splits])

    return frames


def _make_curve_metrics(
    tmp_path: Path,
    experiment_name: str = "gcn_curves",
    model_name: str | None = None,
    model_run: str | None = None,
    splits: tuple[str, ...] = ("val", "test"),
    include_thresholds: bool = True,
    include_calibration: bool = True,
    include_ece: bool = True,
    include_counts: bool = True,
    num_classes: int | None = None,
    num_thresholds: int = 5,
    num_bins: int = 4,
) -> ParsedMetrics:
    """Create a ParsedMetrics with binary/multiclass thresholded and/or calibration metrics."""
    frames: dict[str, pd.DataFrame] = {}
    if include_thresholds:
        if num_classes is None:
            frames.update(_make_threshold_frames(num_thresholds=num_thresholds, splits=splits))
        else:
            frames.update(
                _make_multiclass_threshold_frames(
                    num_classes=num_classes,
                    num_thresholds=num_thresholds,
                    splits=splits,
                )
            )
    if include_calibration:
        frames.update(
            _make_calibration_frames(
                num_bins=num_bins,
                splits=splits,
                include_ece=include_ece,
                include_counts=include_counts,
            )
        )

    exp_dir = tmp_path / (experiment_name or "unnamed")
    exp_dir.mkdir(parents=True, exist_ok=True)
    return _make_parsed_metrics(
        frames,
        experiment_name=experiment_name,
        experiment_dir=exp_dir,
        model_name=model_name,
        model_run=model_run,
    )


"""Initialization & detection validation"""


def test_init_raises_when_all_curves_disabled() -> None:
    with pytest.raises(ValueError, match="At least one curve type"):
        CurveGraphPlotter()


def test_detect_threshold_count_and_schema_binary(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(tmp_path, num_thresholds=5, include_calibration=False)
    assert CurveGraphPlotter._detect_threshold_count(parsed) == 5
    assert CurveGraphPlotter._detect_threshold_schema(parsed) == (None, 5)


def test_detect_threshold_count_raises_on_incomplete_or_missing(tmp_path: Path) -> None:
    frames = {
        "tp_t0": _make_df([(0, "test", 10.0)]),
        "fp_t0": _make_df([(0, "test", 2.0)]),
        "tn_t0": _make_df([(0, "test", 8.0)]),
        "fn_t0": _make_df([(0, "test", 1.0)]),
        "tp_t1": _make_df([(0, "test", 8.0)]),
        "fp_t1": _make_df([(0, "test", 1.0)]),
        "tn_t1": _make_df([(0, "test", 9.0)]),
    }
    parsed = _make_parsed_metrics(frames, experiment_name="broken_thresh", experiment_dir=tmp_path)
    with pytest.raises(ValueError, match="does not contain complete thresholded"):
        CurveGraphPlotter._detect_threshold_count(parsed)

    unrelated = _make_parsed_metrics(
        {"loss": _make_df([(0, "test", 0.5)])},
        experiment_name="no_thresh",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="does not contain complete thresholded"):
        CurveGraphPlotter._detect_threshold_count(unrelated)


def test_detect_threshold_schema_multiclass_valid_and_invalid(tmp_path: Path) -> None:
    valid_mc = _make_curve_metrics(
        tmp_path,
        experiment_name="mc_valid",
        num_classes=3,
        num_thresholds=4,
        include_calibration=False,
    )
    assert CurveGraphPlotter._detect_threshold_schema(valid_mc) == (3, 4)

    # Missing a required key (fn_c1_t1)
    incomplete_frames = _make_multiclass_threshold_frames(num_classes=2, num_thresholds=2)
    del incomplete_frames["fn_c1_t1"]
    incomplete_mc = _make_parsed_metrics(
        incomplete_frames, experiment_name="broken_mc", experiment_dir=tmp_path
    )
    with pytest.raises(ValueError, match=r"broken_mc.*multiclass thresholded"):
        CurveGraphPlotter._detect_threshold_schema(incomplete_mc)

    # Fewer than 2 classes (only c0 present)
    single_class = _make_parsed_metrics(
        _make_multiclass_threshold_frames(num_classes=1, num_thresholds=2),
        experiment_name="",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match=r"unknown.*multiclass thresholded"):
        CurveGraphPlotter._detect_threshold_schema(single_class)

    # Fewer than 2 thresholds (only t0 present)
    single_thresh = _make_parsed_metrics(
        _make_multiclass_threshold_frames(num_classes=2, num_thresholds=1),
        experiment_name="one_thresh",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match=r"one_thresh.*multiclass thresholded"):
        CurveGraphPlotter._detect_threshold_schema(single_thresh)


def test_detect_calibration_bins_valid(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(tmp_path, num_bins=4, include_thresholds=False)
    assert CurveGraphPlotter._detect_calibration_bins(parsed) == 4


def test_detect_calibration_bins_raises_on_incomplete_or_missing(tmp_path: Path) -> None:
    frames = {
        "cal_conf_0": _make_df([(0, "test", 0.25)]),
        "cal_acc_0": _make_df([(0, "test", 0.20)]),
        "cal_conf_1": _make_df([(0, "test", 0.75)]),
    }
    parsed = _make_parsed_metrics(frames, experiment_name="broken_cal", experiment_dir=tmp_path)
    with pytest.raises(ValueError, match="does not contain complete calibration"):
        CurveGraphPlotter._detect_calibration_bins(parsed)

    unrelated = _make_parsed_metrics(
        {"accuracy": _make_df([(0, "test", 0.9)])},
        experiment_name="no_cal",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="does not contain complete calibration"):
        CurveGraphPlotter._detect_calibration_bins(unrelated)


def test_fetch_last_split_value_returns_none_when_filtered_df_empty(tmp_path: Path) -> None:
    class _SplitWrapper:
        def __str__(self) -> str:
            return "test"

    frames = {
        "tp_t0": pd.DataFrame(
            [(0, _SplitWrapper(), 10.0)],
            columns=pd.Index(["epoch", "split", "value"]),
        )
    }
    parsed = _make_parsed_metrics(frames, experiment_dir=tmp_path)
    assert fetch_last_split_value(parsed, "tp_t0", "test") is None


def test_collect_threshold_data_empty_and_partial_multiclass_runs(tmp_path: Path) -> None:
    # Empty metrics list hits early guard
    assert CurveGraphPlotter._collect_threshold_data([], [], "test") == []

    # Binary: one run has test, second run has only train
    bin_test = _make_curve_metrics(
        tmp_path,
        experiment_name="exp_0",
        model_name="gcn",
        model_run="0",
        splits=("test",),
        include_calibration=False,
        num_thresholds=2,
    )
    bin_train = _make_curve_metrics(
        tmp_path,
        experiment_name="exp_0",
        model_name="mlp",
        splits=("train",),
        include_calibration=False,
        num_thresholds=2,
    )
    bin_panels = CurveGraphPlotter._collect_threshold_data(
        [bin_test, bin_train], [(None, 2), (None, 2)], "test"
    )
    assert len(bin_panels) == 1
    assert bin_panels[0][0] is None
    assert [label for label, _ in bin_panels[0][1]] == ["gcn (run 0)"]

    # Multiclass: class 0 has test split on run 1 only; class 1 has only train on both runs
    mc_frames = _make_multiclass_threshold_frames(
        num_classes=2, num_thresholds=2, splits=("train",)
    )
    for t in range(2):
        for k in ("tp", "fp", "tn", "fn"):
            mc_frames[f"{k}_c0_t{t}"] = _make_df([(0, "test", 10.0)])

    mc_partial = _make_parsed_metrics(
        mc_frames, experiment_name="exp_0", model_name="gcn", experiment_dir=tmp_path
    )
    mc_train_only = _make_curve_metrics(
        tmp_path,
        experiment_name="exp_0",
        model_name="mlp",
        splits=("train",),
        num_classes=2,
        num_thresholds=2,
        include_calibration=False,
    )

    mc_panels = CurveGraphPlotter._collect_threshold_data(
        [mc_partial, mc_train_only], [(2, 2), (2, 2)], "test"
    )
    assert len(mc_panels) == 1
    assert mc_panels[0][0] == "Class 0"
    assert [label for label, _ in mc_panels[0][1]] == ["gcn"]


"""Rendering & split resolution"""


def test_plot_all_curves_prefers_test_over_val(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(tmp_path, experiment_name="gcn_all", splits=("val", "test"))
    plotter = CurveGraphPlotter(
        roc=True,
        toc=True,
        det=True,
        pr=True,
        calibration=True,
        cumulative=True,
        residuals=True,
    )

    saved = plotter.plot(parsed)

    assert len(saved) == 7
    names = {p.name for p in saved}
    assert names == {
        "CurveGraph_ROC_test_gcn_all.png",
        "CurveGraph_PR_test_gcn_all.png",
        "CurveGraph_DET_test_gcn_all.png",
        "CurveGraph_TOC_test_gcn_all.png",
        "CurveGraph_Calibration_test_gcn_all.png",
        "CurveGraph_Cumulative_test_gcn_all.png",
        "CurveGraph_Residuals_test_gcn_all.png",
    }
    for path in saved:
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_multiclass_non_square_grid_all_threshold_curves(tmp_path: Path) -> None:
    # 3 classes -> 2x2 grid with 1 empty axis hidden; single image per curve type
    runs = [
        _make_curve_metrics(
            tmp_path,
            experiment_name="experiment_0",
            model_name=model,
            num_classes=3,
            num_thresholds=4,
            include_calibration=False,
        )
        for model in ("gcn", "hgnnp")
    ]
    plotter = CurveGraphPlotter(
        roc=True,
        pr=True,
        det=True,
        toc=True,
        cumulative=True,
    )

    saved = plotter.plot(runs, output_dir=tmp_path)

    assert len(saved) == 5
    assert {p.name for p in saved} == {
        "CurveGraph_ROC_test_comparison.png",
        "CurveGraph_PR_test_comparison.png",
        "CurveGraph_DET_test_comparison.png",
        "CurveGraph_TOC_test_comparison.png",
        "CurveGraph_Cumulative_test_comparison.png",
    }
    for path in saved:
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_multiclass_full_grid_val_fallback_and_train_only(tmp_path: Path) -> None:
    # 2 classes -> 2x1 grid (zero empty axes) with val fallback
    val_mc = _make_curve_metrics(
        tmp_path,
        experiment_name="mc_val",
        splits=("val",),
        num_classes=2,
        num_thresholds=3,
        include_calibration=False,
    )
    plotter = CurveGraphPlotter(roc=True)
    saved = plotter.plot(val_mc)

    assert len(saved) == 1
    assert saved[0].name == "CurveGraph_ROC_val_mc_val.png"
    assert saved[0].exists() and saved[0].stat().st_size > 0

    train_mc = _make_curve_metrics(
        tmp_path,
        experiment_name="mc_train",
        splits=("train",),
        num_classes=2,
        num_thresholds=3,
        include_calibration=False,
    )
    assert plotter.plot(train_mc) == []


def test_plot_falls_back_to_val_and_handles_no_eval_splits(tmp_path: Path) -> None:
    plotter = CurveGraphPlotter(roc=True, calibration=True)

    val_only = _make_curve_metrics(tmp_path, experiment_name="val_only", splits=("val",))
    saved_val = plotter.plot(val_only)
    assert len(saved_val) == 2
    assert {p.name for p in saved_val} == {
        "CurveGraph_ROC_val_val_only.png",
        "CurveGraph_Calibration_val_val_only.png",
    }

    train_only = _make_curve_metrics(tmp_path, experiment_name="train_only", splits=("train",))
    saved_none = plotter.plot(train_only)
    assert saved_none == []


def test_plot_calibration_only_without_ece(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(
        tmp_path,
        experiment_name="cal_no_ece",
        include_thresholds=False,
        include_calibration=True,
        include_ece=False,
        include_counts=False,
    )
    plotter = CurveGraphPlotter(calibration=True)

    saved = plotter.plot(parsed)

    assert len(saved) == 1
    assert saved[0].name == "CurveGraph_Calibration_test_cal_no_ece.png"
    assert saved[0].exists()


def test_plot_residuals_only_without_counts_or_ece(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(
        tmp_path,
        experiment_name="res_no_counts",
        include_thresholds=False,
        include_calibration=True,
        include_ece=False,
        include_counts=False,
    )
    plotter = CurveGraphPlotter(residuals=True)

    saved = plotter.plot(parsed)

    assert len(saved) == 1
    assert saved[0].name == "CurveGraph_Residuals_test_res_no_counts.png"
    assert saved[0].exists()


def test_plot_residuals_when_count_missing_for_split(tmp_path: Path) -> None:
    frames = {
        "cal_conf_0": _make_df([(0, "test", 0.25)]),
        "cal_acc_0": _make_df([(0, "test", 0.20)]),
        "cal_count_0": _make_df([(0, "test", 40.0)]),
        "cal_conf_1": _make_df([(0, "test", 0.75)]),
        "cal_acc_1": _make_df([(0, "test", 0.70)]),
        # Present in metric names, but missing from the "test" split
        "cal_count_1": _make_df([(0, "val", 60.0)]),
    }
    parsed = _make_parsed_metrics(frames, experiment_name="partial_counts", experiment_dir=tmp_path)
    plotter = CurveGraphPlotter(residuals=True)

    saved = plotter.plot(parsed)

    assert len(saved) == 1
    assert saved[0].name == "CurveGraph_Residuals_test_partial_counts.png"
    assert saved[0].exists()


def test_plot_pr_only_without_roc(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(tmp_path, experiment_name="pr_only", include_calibration=False)
    plotter = CurveGraphPlotter(pr=True)

    saved = plotter.plot(parsed)

    assert len(saved) == 1
    assert saved[0].name == "CurveGraph_PR_test_pr_only.png"
    assert saved[0].exists()


def test_plot_multi_run_comparison(tmp_path: Path) -> None:
    runs = [
        _make_curve_metrics(
            tmp_path,
            experiment_name="experiment_0",
            model_name=f"model_{i}",
            model_run=str(i),
        )
        for i in range(3)
    ]
    plotter = CurveGraphPlotter(roc=True, pr=True, calibration=True, residuals=True)

    saved = plotter.plot(runs, output_dir=tmp_path)

    assert len(saved) == 4
    for path in saved:
        assert path.parent == tmp_path / "plots" / "comparison"
        assert path.name.endswith("_comparison.png")
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_without_subfolder(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(tmp_path, experiment_name="flat_run", include_calibration=False)
    out_dir = tmp_path / "custom_out"
    out_dir.mkdir()

    plotter = CurveGraphPlotter(roc=True)
    saved = plotter.plot(parsed, output_dir=out_dir, create_subfolder=False)

    assert len(saved) == 1
    assert saved[0].parent == out_dir


def test_plot_handles_zero_denominators_safely(tmp_path: Path) -> None:
    frames = {
        f"{k}_t{i}": _make_df([(0, "test", 0.0)])
        for i in range(2)
        for k in ("tp", "fp", "tn", "fn")
    }
    parsed = _make_parsed_metrics(frames, experiment_name="all_zeros", experiment_dir=tmp_path)
    plotter = CurveGraphPlotter(roc=True, pr=True, det=True, toc=True, cumulative=True)

    saved = plotter.plot(parsed)
    assert len(saved) == 5
    assert all(p.exists() for p in saved)


def test_plot_metric_names_validation_binary_and_multiclass(tmp_path: Path) -> None:
    # Binary validation
    parsed = _make_curve_metrics(tmp_path, num_thresholds=2, num_bins=2)
    valid_thresh = [f"{k}_t{i}" for i in range(2) for k in ("tp", "fp", "tn", "fn")]
    valid_cal = [f"cal_{k}_{b}" for b in range(2) for k in ("conf", "acc")]

    plotter = CurveGraphPlotter(roc=True, calibration=True)
    saved = plotter.plot(parsed, metric_names=valid_thresh + valid_cal)
    assert len(saved) == 2

    with pytest.raises(ValueError, match="metric_names must include all required thresholded"):
        plotter.plot(parsed, metric_names=valid_cal)

    with pytest.raises(ValueError, match="metric_names must include all required calibration"):
        plotter.plot(parsed, metric_names=valid_thresh)

    # Multiclass validation
    parsed_mc = _make_curve_metrics(
        tmp_path,
        experiment_name="mc_names",
        num_classes=2,
        num_thresholds=2,
        include_calibration=False,
    )
    valid_mc = [
        f"{k}_c{c}_t{i}" for c in range(2) for i in range(2) for k in ("tp", "fp", "tn", "fn")
    ]
    mc_plotter = CurveGraphPlotter(roc=True)
    saved_mc = mc_plotter.plot(parsed_mc, metric_names=valid_mc)
    assert len(saved_mc) == 1

    with pytest.raises(
        ValueError, match="metric_names must include all required multiclass thresholded"
    ):
        mc_plotter.plot(parsed_mc, metric_names=valid_mc[:-1])


def test_plot_raises_on_mismatched_classification_schemas(tmp_path: Path) -> None:
    binary_run = _make_curve_metrics(
        tmp_path, experiment_name="bin", num_thresholds=2, include_calibration=False
    )
    mc_2_run = _make_curve_metrics(
        tmp_path, experiment_name="mc2", num_classes=2, num_thresholds=2, include_calibration=False
    )
    mc_3_run = _make_curve_metrics(
        tmp_path, experiment_name="mc3", num_classes=3, num_thresholds=2, include_calibration=False
    )
    plotter = CurveGraphPlotter(roc=True)

    with pytest.raises(ValueError, match="same classification mode and number of classes"):
        plotter.plot([binary_run, mc_2_run], output_dir=tmp_path)

    with pytest.raises(ValueError, match="same classification mode and number of classes"):
        plotter.plot([mc_2_run, mc_3_run], output_dir=tmp_path)


def test_plot_raises_import_error_without_matplotlib(tmp_path: Path) -> None:
    parsed = _make_curve_metrics(tmp_path)
    plotter = CurveGraphPlotter(roc=True)

    with (
        patch.object(CurveGraphPlotter, "_is_plotting_available", return_value=False),
        pytest.raises(ImportError, match="Plotting dependencies are not available"),
    ):
        plotter.plot(parsed)

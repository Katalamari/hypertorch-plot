from pathlib import Path
from unittest.mock import MagicMock, patch
import warnings

import pandas as pd
import pytest

from hypertorch.train.plot.plot_utils import fetch_last_split_value
from hypertorch.train.plot.variance_plotter import VariancePlotter
from hypertorch.types.parsed_metrics import ParsedMetrics


def _make_parsed_metrics(
    metric_frames: dict[str, pd.DataFrame],
    experiment_name: str | None = "run_0",
    experiment_dir: Path | None = None,
    x_col: str = "epoch",
) -> MagicMock:
    """Create a spec-compliant mock ParsedMetrics instance for unit testing."""
    parsed = MagicMock(spec=ParsedMetrics)
    parsed.x_col = x_col
    parsed.experiment_name = experiment_name
    parsed.experiment_dir = experiment_dir
    parsed.__len__.return_value = len(metric_frames)
    parsed.names.return_value = list(metric_frames.keys())
    parsed.__contains__.side_effect = lambda key: key in metric_frames
    parsed.fetch.side_effect = lambda key: metric_frames[key]
    return parsed


def _make_df(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    """Build a metric DataFrame with (epoch, split, value) rows."""
    return pd.DataFrame(rows, columns=pd.Index(["epoch", "split", "value"]))


def _make_variance_metrics(
    tmp_path: Path,
    experiment_name: str | None = "0_gcn-h32_seed1_node-classification",
    splits: tuple[str, ...] = ("val", "test"),
    scores: dict[str, float] | None = None,
    experiment_dir: Path | None = None,
) -> MagicMock:
    """Create a ParsedMetrics with scalar evaluation metrics across requested splits."""
    vals = (
        scores
        if scores is not None
        else {
            "accuracy": 0.85,
            "f1": 0.82,
            "auc": 0.91,
        }
    )
    frames: dict[str, pd.DataFrame] = {}
    for key, val in vals.items():
        rows: list[tuple[int, str, float]] = []
        for split in splits:
            rows.append((0, split, val * 0.85))
            rows.append((1, split, val))
        frames[key] = _make_df(rows)

    resolved_dir = experiment_dir
    if resolved_dir is None:
        dir_name = experiment_name or "unnamed_run"
        resolved_dir = tmp_path / dir_name
        resolved_dir.mkdir(parents=True, exist_ok=True)

    return _make_parsed_metrics(
        frames,
        experiment_name=experiment_name,
        experiment_dir=resolved_dir,
    )


"""Model group resolution"""


def test_resolve_model_group_variants(tmp_path: Path) -> None:
    plotter = VariancePlotter()

    # Full MultiModelTrainer format
    p_full = _make_parsed_metrics(
        {},
        experiment_name="2_gcn-h64_seed2_node-classification",
        experiment_dir=tmp_path,
    )
    assert plotter._resolve_model_group(p_full, 0) == "gcn-h64"

    # Hyperlink prediction task suffix and run suffix
    p_hlp = _make_parsed_metrics(
        {},
        experiment_name="0_hgnn-conv_run3_hyperlink-prediction",
        experiment_dir=tmp_path,
    )
    assert plotter._resolve_model_group(p_hlp, 1) == "hgnn-conv"

    # experiment_dir.parent.name
    nested_dir = tmp_path / "gcn-h32_seed3" / "version_0"
    nested_dir.mkdir(parents=True)
    p_parent = _make_parsed_metrics({}, experiment_name="version_0", experiment_dir=nested_dir)
    assert plotter._resolve_model_group(p_parent, 2) == "gcn-h32"

    # experiment_dir.name
    leaf_dir = tmp_path / "gat_fold1"
    leaf_dir.mkdir()
    p_leaf = _make_parsed_metrics({}, experiment_name=None, experiment_dir=leaf_dir)
    assert plotter._resolve_model_group(p_leaf, 3) == "gat"

    # uses candidate[0]
    p_plain = _make_parsed_metrics({}, experiment_name=None, experiment_dir=Path("plain_model"))
    assert plotter._resolve_model_group(p_plain, 4) == "plain_model"

    # falls back to "model_{idx}"
    p_empty = _make_parsed_metrics({}, experiment_name=None, experiment_dir=Path(""))
    assert plotter._resolve_model_group(p_empty, 5) == "model_5"

    # falls back to raw_name
    p_only_seed = _make_parsed_metrics({}, experiment_name="0seed1", experiment_dir=None)
    assert plotter._resolve_model_group(p_only_seed, 6) == "0seed1"


"""Data collection & split fallback"""


def test_fetch_last_split_value_edge_cases(tmp_path: Path) -> None:
    class _SplitWrapper:
        def __str__(self) -> str:
            return "test"

    frames = {
        "accuracy": _make_df([(0, "val", 0.8)]),
        "f1": pd.DataFrame(
            [(0, _SplitWrapper(), 0.75)],
            columns=pd.Index(["epoch", "split", "value"]),
        ),
    }
    parsed = _make_parsed_metrics(frames, experiment_dir=tmp_path)

    # Missing metric key
    assert fetch_last_split_value(parsed, "auc", "test") is None
    # Key present, split missing
    assert fetch_last_split_value(parsed, "accuracy", "test") is None
    # Matched string name, empty boolean filter
    assert fetch_last_split_value(parsed, "f1", "test") is None


def test_collect_split_data_skips_runs_without_target_split(tmp_path: Path) -> None:
    plotter = VariancePlotter()
    run_with_test = _make_variance_metrics(
        tmp_path,
        experiment_name="0_gcn_seed1",
        splits=("test",),
        scores={"accuracy": 0.85, "f1": 0.80},
    )
    run_train_only = _make_variance_metrics(
        tmp_path,
        experiment_name="1_gat_seed1",
        splits=("train",),
        scores={"accuracy": 0.90, "f1": 0.88},
    )

    populated, model_order = plotter._collect_split_data(
        [run_with_test, run_train_only],
        targets=["accuracy", "f1"],
        split_name="test",
    )

    assert model_order == ["gcn"]
    assert populated == {
        "accuracy": {"gcn": [0.85]},
        "f1": {"gcn": [0.80]},
    }


"""Rendering, edge cases & validation"""


def test_plot_multi_seed_comparison_groups_and_renders(tmp_path: Path) -> None:
    runs = [
        _make_variance_metrics(
            tmp_path,
            experiment_name="0_gcn-h32_seed1_node-classification",
            scores={"accuracy": 0.80, "f1": 0.78, "auc": 0.88},
        ),
        _make_variance_metrics(
            tmp_path,
            experiment_name="1_gcn-h32_seed2_node-classification",
            scores={"accuracy": 0.82, "f1": 0.80, "auc": 0.90},
        ),
        _make_variance_metrics(
            tmp_path,
            experiment_name="2_gcn-h32_seed3_node-classification",
            scores={"accuracy": 0.81, "f1": 0.79, "auc": 0.89},
        ),
        _make_variance_metrics(
            tmp_path,
            experiment_name="3_gcn-h64_seed1_node-classification",
            scores={"accuracy": 0.84, "f1": 0.82, "auc": 0.92},
        ),
        _make_variance_metrics(
            tmp_path,
            experiment_name="4_gcn-h64_seed2_node-classification",
            scores={"accuracy": 0.86, "f1": 0.84, "auc": 0.94},
        ),
    ]
    plotter = VariancePlotter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = plotter.plot(runs, output_dir=tmp_path)

    assert len(caught) == 0
    assert len(saved) == 1
    assert saved[0] == tmp_path / "plots" / "comparison" / "ViolinPlot_test_comparison.png"
    assert saved[0].exists()
    assert saved[0].stat().st_size > 0


def test_plot_full_four_panel_grid_with_partial_model_metrics(tmp_path: Path) -> None:
    """Covers 2x2 grid with no empty axes and a model missing one metric (arr.size == 0)."""
    runs = [
        _make_variance_metrics(
            tmp_path,
            experiment_name="0_modelA_seed1",
            scores={"accuracy": 0.80, "f1": 0.78, "auc": 0.88, "precision": 0.79},
        ),
        _make_variance_metrics(
            tmp_path,
            experiment_name="1_modelA_seed2",
            scores={"accuracy": 0.84, "f1": 0.82, "auc": 0.90, "precision": 0.83},
        ),
        _make_variance_metrics(
            tmp_path,
            experiment_name="2_modelB_seed1",
            scores={"accuracy": 0.75, "f1": 0.73, "auc": 0.85},
        ),
        _make_variance_metrics(
            tmp_path,
            experiment_name="3_modelB_seed2",
            scores={"accuracy": 0.79, "f1": 0.77, "auc": 0.87},
        ),
    ]
    plotter = VariancePlotter()

    saved = plotter.plot(runs, output_dir=tmp_path, create_subfolder=False)

    assert len(saved) == 1
    assert saved[0] == tmp_path / "ViolinPlot_test_comparison.png"
    assert saved[0].exists()


def test_plot_single_seed_warns_and_handles_zero_variance(tmp_path: Path) -> None:
    solo = _make_variance_metrics(
        tmp_path,
        experiment_name="0_solo_seed1",
        splits=("val",),
        scores={"accuracy": 0.85, "f1": 0.80},
    )
    plotter = VariancePlotter()

    with pytest.warns(UserWarning, match="each model group currently has only 1 run"):
        saved = plotter.plot(solo)

    assert len(saved) == 1
    assert saved[0].name == "ViolinPlot_val_solo.png"
    assert saved[0].exists()


def test_plot_returns_empty_when_no_targets_or_no_eval_splits(tmp_path: Path) -> None:
    plotter = VariancePlotter()

    parsed = _make_variance_metrics(tmp_path, experiment_name="0_gcn_seed1")
    assert plotter.plot(parsed, metric_names=["nonexistent_metric"]) == []

    train_only = _make_variance_metrics(
        tmp_path,
        experiment_name="0_train_only_seed1",
        splits=("train",),
    )
    assert plotter.plot(train_only) == []


def test_plot_raises_import_error_without_matplotlib(tmp_path: Path) -> None:
    parsed = _make_variance_metrics(tmp_path)
    plotter = VariancePlotter()

    with (
        patch.object(VariancePlotter, "_is_plotting_available", return_value=False),
        pytest.raises(ImportError, match="Plotting dependencies are not available"),
    ):
        plotter.plot(parsed)

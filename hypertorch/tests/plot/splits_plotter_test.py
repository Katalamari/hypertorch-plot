from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from hypertorch.train.plot.splits_plotter import SplitsPlotter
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


def _make_score_group_frames(
    num_groups: int = 4,
    splits: tuple[str, ...] = ("val", "test"),
) -> dict[str, pd.DataFrame]:
    """Create split_neg_{g} and split_pos_{g} DataFrames across requested splits."""
    frames: dict[str, pd.DataFrame] = {}
    for g in range(num_groups):
        neg_val = float((num_groups - g) * 20)
        pos_val = float((g + 1) * 20)
        frames[f"split_neg_{g}"] = _make_df([(0, s, neg_val) for s in splits])
        frames[f"split_pos_{g}"] = _make_df([(0, s, pos_val) for s in splits])
    return frames


def _make_dataset_split_frames(
    num_classes: int = 3,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, pd.DataFrame]:
    """Create split_class_{c} DataFrames across train, val, and test splits."""
    scale_by_split = {"train": 70.0, "val": 10.0, "test": 20.0}
    frames: dict[str, pd.DataFrame] = {}
    for c in range(num_classes):
        rows = [
            (0, s, scale_by_split.get(s, 15.0) * (c + 1))
            for s in splits
        ]
        frames[f"split_class_{c}"] = _make_df(rows)
    return frames


def _make_splits_metrics(
    tmp_path: Path,
    experiment_name: str = "gcn_splits",
    include_score_groups: bool = True,
    include_dataset_splits: bool = True,
    group_splits: tuple[str, ...] = ("val", "test"),
    dataset_splits: tuple[str, ...] = ("train", "val", "test"),
    num_groups: int = 4,
    num_classes: int = 3,
) -> MagicMock:
    """Create a ParsedMetrics with score-group and/or dataset-split metrics."""
    frames: dict[str, pd.DataFrame] = {}
    if include_score_groups:
        frames.update(_make_score_group_frames(num_groups=num_groups, splits=group_splits))
    if include_dataset_splits:
        frames.update(_make_dataset_split_frames(num_classes=num_classes, splits=dataset_splits))

    exp_dir = tmp_path / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    return _make_parsed_metrics(frames, experiment_name=experiment_name, experiment_dir=exp_dir)


"""Initialization, grid dimensions & detection validation"""


def test_init_raises_when_all_visualizations_disabled() -> None:
    with pytest.raises(ValueError, match="At least one split visualization"):
        SplitsPlotter(score_groups=False, dataset_splits=False)


@pytest.mark.parametrize(
    ("n_plots", "expected"),
    [
        (1, (1, 1)),
        (2, (2, 1)),
        (3, (2, 2)),
        (4, (2, 2)),
        (5, (3, 2)),
        (9, (3, 3)),
    ],
)
def test_calculate_grid_dims(n_plots: int, expected: tuple[int, int]) -> None:
    assert SplitsPlotter._calculate_grid_dims(n_plots) == expected


def test_detect_group_count_valid_and_invalid(tmp_path: Path) -> None:
    valid = _make_splits_metrics(tmp_path, num_groups=4, include_dataset_splits=False)
    assert SplitsPlotter._detect_group_count(valid) == 4

    incomplete = _make_parsed_metrics(
        {
            "split_pos_0": _make_df([(0, "test", 10.0)]),
            "split_neg_0": _make_df([(0, "test", 30.0)]),
            "split_pos_1": _make_df([(0, "test", 25.0)]),
        },
        experiment_name="broken_groups",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="does not contain complete score-group metrics"):
        SplitsPlotter._detect_group_count(incomplete)

    unrelated = _make_parsed_metrics(
        {"loss": _make_df([(0, "test", 0.5)])},
        experiment_name="no_groups",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="does not contain complete score-group metrics"):
        SplitsPlotter._detect_group_count(unrelated)


def test_detect_class_count_valid_and_invalid(tmp_path: Path) -> None:
    valid = _make_splits_metrics(tmp_path, num_classes=3, include_score_groups=False)
    assert SplitsPlotter._detect_class_count(valid) == 3

    incomplete = _make_parsed_metrics(
        {"split_class_0": _make_df([(0, "train", 50.0)])},
        experiment_name="single_class",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="does not contain complete dataset-split class counts"):
        SplitsPlotter._detect_class_count(incomplete)

    unrelated = _make_parsed_metrics(
        {"accuracy": _make_df([(0, "train", 0.9)])},
        experiment_name="no_classes",
        experiment_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="does not contain complete dataset-split class counts"):
        SplitsPlotter._detect_class_count(unrelated)


def test_fetch_last_split_value_returns_none_when_filtered_df_empty(tmp_path: Path) -> None:
    class _SplitWrapper:
        def __str__(self) -> str:
            return "test"

    frames = {
        "split_pos_0": pd.DataFrame(
            [(0, _SplitWrapper(), 10.0)],
            columns=pd.Index(["epoch", "split", "value"]),
        )
    }
    parsed = _make_parsed_metrics(frames, experiment_dir=tmp_path)
    assert SplitsPlotter._fetch_last_split_value(parsed, "split_pos_0", "test") is None


"""Rendering, fallback & edge cases"""


def test_plot_both_modes_prefers_test_for_score_groups(tmp_path: Path) -> None:
    parsed = _make_splits_metrics(tmp_path, experiment_name="gcn_both")
    plotter = SplitsPlotter(score_groups=True, dataset_splits=True)

    saved = plotter.plot(parsed)

    assert len(saved) == 2
    assert {p.name for p in saved} == {
        "SplitsChart_score_groups_test_gcn_both.png",
        "SplitsChart_dataset_splits_gcn_both.png",
    }
    assert all(p.exists() and p.stat().st_size > 0 for p in saved)


def test_plot_score_groups_falls_back_to_val_and_handles_missing_splits(tmp_path: Path) -> None:
    plotter = SplitsPlotter(score_groups=True, dataset_splits=False)

    val_only = _make_splits_metrics(
        tmp_path,
        experiment_name="val_only",
        include_dataset_splits=False,
        group_splits=("val",),
    )
    saved_val = plotter.plot(val_only)
    assert len(saved_val) == 1
    assert saved_val[0].name == "SplitsChart_score_groups_val_val_only.png"

    # Missing split_pos_1 on test/val -> returns empty list
    partial_frames = {
        "split_pos_0": _make_df([(0, "test", 10.0)]),
        "split_neg_0": _make_df([(0, "test", 20.0)]),
        "split_pos_1": _make_df([(0, "train", 30.0)]),
        "split_neg_1": _make_df([(0, "test", 15.0)]),
    }
    partial_run = _make_parsed_metrics(
        partial_frames, experiment_name="partial_groups", experiment_dir=tmp_path
    )
    assert plotter.plot(partial_run) == []


def test_plot_dataset_splits_handles_partial_and_empty_splits(tmp_path: Path) -> None:
    plotter = SplitsPlotter(score_groups=False, dataset_splits=True)

    # Only train and test logged (val absent)
    two_splits = _make_splits_metrics(
        tmp_path,
        experiment_name="two_splits",
        include_score_groups=False,
        dataset_splits=("train", "test"),
    )
    saved = plotter.plot(two_splits)
    assert len(saved) == 1
    assert saved[0].name == "SplitsChart_dataset_splits_two_splits.png"

    # Unrecognized split name -> no valid dataset splits collected -> returns []
    other_split = _make_splits_metrics(
        tmp_path,
        experiment_name="other_split",
        include_score_groups=False,
        dataset_splits=("predict",),
    )
    assert plotter.plot(other_split) == []


def test_plot_multi_run_grid_and_zero_totals(tmp_path: Path) -> None:
    # 3 runs -> 2x2 grid with 1 unused subplot hidden; include an all-zero run
    zero_frames = {
        "split_pos_0": _make_df([(0, "test", 0.0)]),
        "split_neg_0": _make_df([(0, "test", 0.0)]),
        "split_pos_1": _make_df([(0, "test", 0.0)]),
        "split_neg_1": _make_df([(0, "test", 0.0)]),
        "split_class_0": _make_df([(0, "train", 0.0), (0, "test", 0.0)]),
        "split_class_1": _make_df([(0, "train", 0.0), (0, "test", 0.0)]),
    }
    runs = [
        _make_splits_metrics(tmp_path, experiment_name="model_a", num_groups=2, num_classes=2),
        _make_splits_metrics(tmp_path, experiment_name="model_b", num_groups=2, num_classes=2),
        _make_parsed_metrics(zero_frames, experiment_name="model_zero", experiment_dir=tmp_path),
    ]
    plotter = SplitsPlotter(score_groups=True, dataset_splits=True)

    saved = plotter.plot(runs, output_dir=tmp_path)

    assert len(saved) == 2
    for path in saved:
        assert path.parent == tmp_path / "plots" / "comparison"
        assert path.name.endswith("_comparison.png")
        assert path.exists()


def test_plot_without_subfolder(tmp_path: Path) -> None:
    parsed = _make_splits_metrics(tmp_path, experiment_name="flat_run", include_dataset_splits=False)
    out_dir = tmp_path / "custom_out"
    out_dir.mkdir()

    plotter = SplitsPlotter(score_groups=True, dataset_splits=False)
    saved = plotter.plot(parsed, output_dir=out_dir, create_subfolder=False)

    assert len(saved) == 1
    assert saved[0].parent == out_dir


def test_plot_metric_names_validation(tmp_path: Path) -> None:
    parsed = _make_splits_metrics(tmp_path, num_groups=2, num_classes=2)
    valid_groups = ["split_pos_0", "split_neg_0", "split_pos_1", "split_neg_1"]
    valid_classes = ["split_class_0", "split_class_1"]

    plotter = SplitsPlotter(score_groups=True, dataset_splits=True)
    saved = plotter.plot(parsed, metric_names=valid_groups + valid_classes)
    assert len(saved) == 2

    with pytest.raises(ValueError, match="metric_names must include all required score-group"):
        plotter.plot(parsed, metric_names=valid_classes)

    with pytest.raises(ValueError, match="metric_names must include all required dataset-split"):
        plotter.plot(parsed, metric_names=valid_groups)


def test_plot_raises_import_error_without_matplotlib(tmp_path: Path) -> None:
    parsed = _make_splits_metrics(tmp_path)
    plotter = SplitsPlotter()

    with (
        patch.object(SplitsPlotter, "_is_plotting_available", return_value=False),
        pytest.raises(ImportError, match="Plotting dependencies are not available"),
    ):
        plotter.plot(parsed)
from pathlib import Path
import sys
from typing import Any
from unittest.mock import MagicMock
import warnings

import numpy as np
import pandas as pd
import pytest

from hypertorch.train.plot import RadarPlotter
from hypertorch.train.plot.plot_utils import collect_composite_split_data
from hypertorch.types import ParsedMetrics


@pytest.fixture(autouse=True)
def mock_plotting_backend(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Mock matplotlib in sys.modules and importlib to run headless."""
    mock_matplotlib = MagicMock()
    mock_plt = MagicMock()
    grid_axes_calls: list[list[MagicMock]] = []
    single_axes_calls: list[MagicMock] = []

    def fake_subplots(*args: Any, **kwargs: Any) -> tuple[MagicMock, Any]:
        fig = MagicMock()
        if kwargs.get("squeeze") is False or (args and len(args) >= 2):
            axes_list = [MagicMock() for _ in range(12)]
            grid_axes_calls.append(axes_list)
            ax_container = MagicMock()
            ax_container.flatten.return_value = axes_list
            return fig, ax_container

        ax = MagicMock()
        single_axes_calls.append(ax)
        return fig, ax

    mock_plt.subplots.side_effect = fake_subplots

    def fake_savefig(path: Path | str, *args: Any, **kwargs: Any) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()

    mock_plt.savefig.side_effect = fake_savefig
    mock_matplotlib.pyplot = mock_plt

    monkeypatch.setattr(
        "hypertorch.train.plot.plotter.importlib.util.find_spec",
        lambda name: MagicMock() if name == "matplotlib" else None,
    )
    monkeypatch.setitem(sys.modules, "matplotlib", mock_matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", mock_plt)

    return {
        "matplotlib": mock_matplotlib,
        "plt": mock_plt,
        "grid_axes": grid_axes_calls,
        "single_axes": single_axes_calls,
    }


def _make_parsed_metrics(
    metric_frames: dict[str, pd.DataFrame],
    experiment_name: str | None = "run_0",
    experiment_dir: Path | None = None,
    x_col: str = "epoch",
    model_name: str | None = None,
    model_run: str | None = None,
    dataset: str | None = None,
) -> MagicMock:
    """Create a spec-compliant mock ParsedMetrics instance for unit testing."""
    parsed = MagicMock(spec=ParsedMetrics)
    parsed.x_col = x_col
    parsed.experiment_name = experiment_name
    parsed.experiment_dir = experiment_dir
    parsed.model_name = model_name
    parsed.model_run = model_run
    parsed.dataset = dataset
    parsed.__len__.return_value = len(metric_frames)
    parsed.names.return_value = list(metric_frames.keys())
    parsed.__contains__.side_effect = lambda key: key in metric_frames
    parsed.fetch.side_effect = lambda key: metric_frames[key]
    return parsed


def _make_df(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    """Build a metric DataFrame with (epoch, split, value) rows."""
    return pd.DataFrame(rows, columns=pd.Index(["epoch", "split", "value"]))


def _make_radar_metrics(
    tmp_path: Path,
    experiment_name: str | None = "gcn_model",
    model_name: str | None = None,
    model_run: str | None = None,
    dataset: str | None = None,
    splits: tuple[str, ...] = ("val", "test"),
    scores: dict[str, float] | None = None,
) -> MagicMock:
    """Create a ParsedMetrics with scalar evaluation metrics across requested splits."""
    vals = (
        scores
        if scores is not None
        else {
            "accuracy": 0.85,
            "f1": 0.82,
            "auc": 0.91,
            "precision": 0.84,
        }
    )
    frames: dict[str, pd.DataFrame] = {}
    for key, val in vals.items():
        rows: list[tuple[int, str, float]] = []
        for split in splits:
            rows.append((0, split, val * 0.8))
            rows.append((1, split, val))
        frames[key] = _make_df(rows)

    dir_name = experiment_name or "unnamed_run"
    exp_dir = tmp_path / dir_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    return _make_parsed_metrics(
        frames,
        experiment_name=experiment_name,
        experiment_dir=exp_dir,
        model_name=model_name,
        model_run=model_run,
        dataset=dataset,
    )


"""Angles & axis limits"""


def test_build_closed_angles() -> None:
    angles = RadarPlotter._build_closed_angles(4)
    assert len(angles) == 5
    assert np.isclose(angles[0], 0.0)
    assert np.isclose(angles[-1], angles[0])
    assert np.allclose(angles[:-1], [0.0, np.pi / 2, np.pi, 3 * np.pi / 2])


def test_resolve_axis_limits_variants() -> None:
    plotter_zero = RadarPlotter(zero_baseline=True)
    assert plotter_zero._resolve_axis_limits([]) == (0.0, 1.0)
    assert plotter_zero._resolve_axis_limits([0.6, 0.85]) == (0.0, 1.0)
    assert plotter_zero._resolve_axis_limits([-0.2, 2.0]) == (
        pytest.approx(-0.23),
        pytest.approx(2.3),
    )

    plotter_zoom = RadarPlotter(zero_baseline=False)
    # Zero span falls back to zero-baseline branch
    assert plotter_zoom._resolve_axis_limits([0.8, 0.8]) == (0.0, 1.0)

    low_pos, high_pos = plotter_zoom._resolve_axis_limits([0.70, 0.90])
    assert low_pos == pytest.approx(0.66)
    assert high_pos == pytest.approx(0.94)

    low_neg, high_neg = plotter_zoom._resolve_axis_limits([-0.5, 0.5])
    assert low_neg == pytest.approx(-0.7)
    assert high_neg == pytest.approx(0.7)


"""Data collection edge cases"""


def test_collect_composite_data_handles_missing_metrics_and_splits(tmp_path: Path) -> None:
    class _EmptySplitWrapper:
        def __str__(self) -> str:
            return "test"

    run_complete = _make_radar_metrics(
        tmp_path,
        experiment_name="complete",
        splits=("test",),
        scores={"accuracy": 0.9, "f1": 0.85, "auc": 0.95},
    )
    run_partial = _make_parsed_metrics(
        {
            "accuracy": _make_df([(0, "test", 0.75)]),
            # Missing "f1" completely
            "auc": _make_df([(0, "val", 0.80)]),  # Missing "test" split
        },
        experiment_name="partial",
        experiment_dir=tmp_path,
    )
    run_empty_split = _make_parsed_metrics(
        {
            "accuracy": pd.DataFrame(
                [(0, _EmptySplitWrapper(), 0.5)],
                columns=pd.Index(["epoch", "split", "value"]),
            )
        },
        experiment_name="empty_split",
        experiment_dir=tmp_path,
    )

    collected = collect_composite_split_data(
        [run_complete, run_partial, run_empty_split],
        targets=["accuracy", "f1", "auc"],
        split_name="test",
    )

    assert len(collected) == 2
    assert collected[0] == ("complete", {"accuracy": 0.9, "f1": 0.85, "auc": 0.95})
    assert collected[1] == ("partial", {"accuracy": 0.75})


def test_collect_composite_data_uses_model_name_and_run_metadata(tmp_path: Path) -> None:
    runs = [
        _make_radar_metrics(
            tmp_path,
            experiment_name="experiment_0",
            model_name="version_max",
            splits=("test",),
            scores={"accuracy": 0.9, "f1": 0.85, "auc": 0.92},
        ),
        _make_radar_metrics(
            tmp_path,
            experiment_name="experiment_0",
            model_name="gcn",
            model_run="2",
            splits=("test",),
            scores={"accuracy": 0.8, "f1": 0.78, "auc": 0.84},
        ),
        _make_radar_metrics(
            tmp_path,
            experiment_name="experiment_0",
            model_name="Not-Specified",
            splits=("test",),
            scores={"accuracy": 0.7, "f1": 0.68, "auc": 0.74},
        ),
    ]

    collected = collect_composite_split_data(
        runs,
        targets=["accuracy", "f1", "auc"],
        split_name="test",
    )

    assert [label for label, _ in collected] == [
        "version_max",
        "gcn (run 2)",
        "experiment_0",
    ]


"""Rendering & validation"""


def test_plot_single_run_warns_and_saves_both_charts(tmp_path: Path) -> None:
    parsed = _make_radar_metrics(tmp_path, experiment_name="gcn_solo")
    plotter = RadarPlotter()

    with pytest.warns(UserWarning, match="only 1 experiment run was provided"):
        saved = plotter.plot(parsed)

    assert len(saved) == 2
    assert {p.name for p in saved} == {
        "RadarChart_individual_test_gcn_solo.png",
        "RadarChart_overlapped_test_gcn_solo.png",
    }
    assert all(p.exists() for p in saved)


def test_plot_multi_run_comparison_no_warning(tmp_path: Path) -> None:
    runs = [
        _make_radar_metrics(
            tmp_path,
            experiment_name=f"model_{i}",
            scores={"accuracy": 0.7 + i * 0.05, "f1": 0.68 + i * 0.05, "auc": 0.8 + i * 0.04},
        )
        for i in range(3)
    ]
    plotter = RadarPlotter(zero_baseline=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = plotter.plot(runs, output_dir=tmp_path)

    assert len(caught) == 0
    assert len(saved) == 2
    assert {p.name for p in saved} == {
        "RadarChart_individual_test_comparison.png",
        "RadarChart_overlapped_test_comparison.png",
    }
    assert all(p.parent == tmp_path / "plots" / "comparison" for p in saved)
    assert all(p.exists() for p in saved)


def test_plot_shared_experiment_name_assigns_distinct_styles_and_model_labels(
    tmp_path: Path,
    mock_plotting_backend: dict[str, Any],
) -> None:
    model_names = ["version_max", "version_min", "version_mean"]
    runs = [
        _make_radar_metrics(
            tmp_path,
            experiment_name="experiment_0",
            model_name=name,
            scores={"accuracy": 0.7 + i * 0.05, "f1": 0.68 + i * 0.05, "auc": 0.8 + i * 0.04},
        )
        for i, name in enumerate(model_names)
    ]
    plotter = RadarPlotter()

    saved = plotter.plot(runs, output_dir=tmp_path)
    assert len(saved) == 2

    grid_axes = mock_plotting_backend["grid_axes"][0]
    overlapped_ax = mock_plotting_backend["single_axes"][0]

    expected_colors = RadarPlotter.colourblind_palette[:3]
    expected_markers = RadarPlotter.marker_succession[:3]

    # Individual radar subplots use model_name titles and distinct styles
    for idx, expected_label in enumerate(model_names):
        ax = grid_axes[idx]
        assert ax.set_title.call_args.args[0] == expected_label
        plot_kwargs = ax.plot.call_args.kwargs
        assert plot_kwargs["color"] == expected_colors[idx]
        assert plot_kwargs["marker"] == expected_markers[idx]

    # Overlapped radar chart uses matching distinct styles and legend labels
    assert len(overlapped_ax.plot.call_args_list) == 3
    for idx, expected_label in enumerate(model_names):
        plot_kwargs = overlapped_ax.plot.call_args_list[idx].kwargs
        assert plot_kwargs["label"] == expected_label
        assert plot_kwargs["color"] == expected_colors[idx]
        assert plot_kwargs["marker"] == expected_markers[idx]


def test_plot_full_grid_without_empty_axes(tmp_path: Path) -> None:
    """Fill all 12 mocked axes to cover the zero-empty-axis branch."""
    runs = [_make_radar_metrics(tmp_path, experiment_name=f"model_{i}") for i in range(12)]
    plotter = RadarPlotter()

    saved = plotter.plot(runs, output_dir=tmp_path, create_subfolder=False)

    assert len(saved) == 2
    assert all(p.parent == tmp_path for p in saved)


def test_plot_returns_empty_when_no_targets_or_no_test_split(tmp_path: Path) -> None:
    plotter = RadarPlotter()

    # No matching target metrics
    parsed = _make_radar_metrics(tmp_path, experiment_name="gcn")
    with pytest.warns(UserWarning):
        assert plotter.plot(parsed, metric_names=["nonexistent_metric"]) == []

    # Valid targets, but only val/train splits (no test split)
    val_only = _make_radar_metrics(tmp_path, experiment_name="val_only", splits=("train", "val"))
    with pytest.warns(UserWarning):
        assert plotter.plot(val_only) == []


def test_plot_raises_when_fewer_than_three_metrics(tmp_path: Path) -> None:
    parsed = _make_radar_metrics(
        tmp_path,
        experiment_name="too_few",
        scores={"accuracy": 0.85, "f1": 0.80},
    )
    plotter = RadarPlotter()

    with (
        pytest.warns(UserWarning),
        pytest.raises(ValueError, match="requires at least 3 metrics"),
    ):
        plotter.plot(parsed)


def test_plot_raises_import_error_without_matplotlib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed = _make_radar_metrics(tmp_path)
    plotter = RadarPlotter()
    monkeypatch.setattr(
        "hypertorch.train.plot.plotter.importlib.util.find_spec",
        lambda _: None,
    )

    with pytest.raises(ImportError, match="Plotting dependencies are not available"):
        plotter.plot(parsed)

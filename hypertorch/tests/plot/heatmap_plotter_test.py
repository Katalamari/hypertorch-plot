from pathlib import Path
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import pytest

from hypertorch.train.plot.heatmap_plotter import HeatmapPlotter
from hypertorch.types.parsed_metrics import ParsedMetrics


def _make_df(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    """Build a metric DataFrame with (epoch, split, value) rows."""
    return pd.DataFrame(rows, columns=pd.Index(["epoch", "split", "value"]))


def _make_run(
    tmp_path: Path,
    *,
    model_name: str | None = "gcn",
    dataset: str | None = "cora",
    model_run: str | None = "0",
    experiment_name: str | None = None,
    scores: dict[str, float] | None = None,
    splits: tuple[str, ...] = ("val", "test"),
    extra_frames: dict[str, pd.DataFrame] | None = None,
) -> ParsedMetrics:
    """Create a real ParsedMetrics instance populated with scalar evaluation metrics."""
    vals = (
        scores
        if scores is not None
        else {
            "auc": 0.85,
            "accuracy": 0.80,
            "loss": 0.35,
        }
    )
    exp_label = experiment_name or f"{dataset or 'none'}_{model_name or 'none'}_{model_run or '0'}"
    exp_dir = tmp_path / exp_label
    exp_dir.mkdir(parents=True, exist_ok=True)

    parsed = ParsedMetrics(
        x_col="epoch",
        experiment_dir=exp_dir,
        experiment_name=exp_label,
        dataset=dataset,
        model_name=model_name,
        model_run=model_run,
    )
    for key, val in vals.items():
        rows: list[tuple[int, str, float]] = []
        for split in splits:
            rows.append((0, split, val * 0.9))
            rows.append((1, split, val))
        parsed.add(key, _make_df(rows))

    if extra_frames:
        for key, df in extra_frames.items():
            parsed.add(key, df)

    return parsed


""" Metadata Validation & Directionality Tests """


def test_resolve_model_and_dataset_valid_and_trimmed(tmp_path: Path) -> None:
    parsed = _make_run(tmp_path, model_name="  gcn  ", dataset="  cora  ")
    assert HeatmapPlotter._resolve_model_and_dataset(parsed) == ("gcn", "cora")


@pytest.mark.parametrize("bad_model", [None, "", "   ", "Not-Specified"])
def test_resolve_model_and_dataset_invalid_model_raises(
    tmp_path: Path, bad_model: str | None
) -> None:
    parsed = _make_run(tmp_path, model_name=bad_model, dataset="cora", experiment_name="bad_m")
    with pytest.raises(ValueError, match="missing a valid `model_name`"):
        HeatmapPlotter._resolve_model_and_dataset(parsed)


@pytest.mark.parametrize("bad_dataset", [None, "", "   "])
def test_resolve_model_and_dataset_invalid_dataset_raises(
    tmp_path: Path, bad_dataset: str | None
) -> None:
    parsed = _make_run(tmp_path, model_name="gcn", dataset=bad_dataset, experiment_name="bad_ds")
    with pytest.raises(ValueError, match="missing `dataset` metadata"):
        HeatmapPlotter._resolve_model_and_dataset(parsed)


def test_is_lower_better_default_and_custom() -> None:
    default_plotter = HeatmapPlotter()
    assert default_plotter._is_lower_better("loss") is True
    assert default_plotter._is_lower_better("train/hlp_loss") is True
    assert default_plotter._is_lower_better("ECE") is True
    assert default_plotter._is_lower_better("rmse") is True
    assert default_plotter._is_lower_better("auc") is False
    assert default_plotter._is_lower_better("accuracy") is False

    custom_plotter = HeatmapPlotter(lower_is_better=("latency", "perplexity"))
    assert custom_plotter._is_lower_better("inference_latency") is True
    assert custom_plotter._is_lower_better("loss") is False


""" Color Matrix Normalization Tests """


def test_build_color_matrix_column_normalized() -> None:
    plotter = HeatmapPlotter(normalize_columns=True)
    # Col 0: all NaN, Col 1: constant values, Col 2: distinct values with NaN
    mean_mat = np.array(
        [
            [np.nan, 0.5, 0.2],
            [np.nan, 0.5, 0.8],
            [np.nan, np.nan, np.nan],
        ],
        dtype=float,
    )

    normal = plotter._build_color_matrix(mean_mat, invert=False)
    assert np.all(np.isnan(normal[:, 0]))
    assert normal[0, 1] == pytest.approx(0.5)
    assert normal[1, 1] == pytest.approx(0.5)
    assert np.isnan(normal[2, 1])
    assert normal[0, 2] == pytest.approx(0.0)
    assert normal[1, 2] == pytest.approx(1.0)
    assert np.isnan(normal[2, 2])

    inverted = plotter._build_color_matrix(mean_mat, invert=True)
    assert inverted[0, 2] == pytest.approx(1.0)
    assert inverted[1, 2] == pytest.approx(0.0)


def test_build_color_matrix_global_scale() -> None:
    plotter = HeatmapPlotter(normalize_columns=False)

    all_nan = np.full((2, 2), np.nan, dtype=float)
    assert np.all(np.isnan(plotter._build_color_matrix(all_nan, invert=False)))

    constant = np.array([[0.7, np.nan], [0.7, 0.7]], dtype=float)
    const_out = plotter._build_color_matrix(constant, invert=False)
    assert const_out[0, 0] == pytest.approx(0.5)
    assert np.isnan(const_out[0, 1])

    varied = np.array([[0.2, 0.6], [1.0, np.nan]], dtype=float)
    normal = plotter._build_color_matrix(varied, invert=False)
    assert normal[0, 0] == pytest.approx(0.0)
    assert normal[0, 1] == pytest.approx(0.5)
    assert normal[1, 0] == pytest.approx(1.0)
    assert np.isnan(normal[1, 1])

    inverted = plotter._build_color_matrix(varied, invert=True)
    assert inverted[0, 0] == pytest.approx(1.0)
    assert inverted[0, 1] == pytest.approx(0.5)
    assert inverted[1, 0] == pytest.approx(0.0)


""" Data Collection & Fallback Tests """


def test_collect_split_data_aggregates_seeds_and_filters_empty_runs_and_metrics(
    tmp_path: Path,
) -> None:
    plotter = HeatmapPlotter()
    runs = [
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="cora",
            model_run="0",
            scores={"auc": 0.80},
            splits=("test",),
            extra_frames={"train_only_metric": _make_df([(0, "train", 0.99)])},
        ),
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="cora",
            model_run="1",
            scores={"auc": 0.84},
            splits=("test",),
        ),
        # Has no "test" split at all -> skipped from model_order/dataset_order
        _make_run(
            tmp_path,
            model_name="mlp",
            dataset="pubmed",
            model_run="0",
            scores={"auc": 0.70},
            splits=("train",),
        ),
    ]

    populated, model_order, dataset_order = plotter._collect_split_data(
        runs, targets=["auc", "train_only_metric"], split_name="test"
    )

    assert populated == {"auc": {("gcn", "cora"): [0.80, 0.84]}}
    assert model_order == ["gcn"]
    assert dataset_order == ["cora"]


""" Rendering, Routing & Edge Case Tests """


def test_plot_multi_model_cross_dataset_grid_with_missing_cell_and_hidden_axis(
    tmp_path: Path,
) -> None:
    # 3 metrics -> 2x2 grid (1 unused subplot hidden), 2 datasets, 2 models, multi-seed + missing cell
    runs = [
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="cora",
            model_run="0",
            scores={"auc": 0.82, "accuracy": 0.78, "loss": 0.40},
        ),
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="cora",
            model_run="1",
            scores={"auc": 0.86, "accuracy": 0.81, "loss": 0.34},
        ),
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="citeseer",
            model_run="0",
            scores={"auc": 0.75, "accuracy": 0.70, "loss": 0.48},
        ),
        _make_run(
            tmp_path,
            model_name="hgnnp",
            dataset="cora",
            model_run="0",
            scores={"auc": 0.90, "accuracy": 0.86, "loss": 0.25},
        ),
        # (hgnnp, citeseer) intentionally omitted to exercise missing-cell "—" annotation
    ]
    plotter = HeatmapPlotter(normalize_columns=True, show_std=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = plotter.plot(runs, output_dir=tmp_path)

    assert len(caught) == 0
    assert len(saved) == 1
    assert saved[0] == tmp_path / "plots" / "comparison" / "HeatmapPlot_test_comparison.png"
    assert saved[0].exists() and saved[0].stat().st_size > 0


def test_plot_global_scale_without_std_and_without_subfolder(tmp_path: Path) -> None:
    # 4 metrics -> exact 2x2 grid with zero hidden subplots
    runs = [
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="cora",
            model_run="0",
            scores={"auc": 0.80, "accuracy": 0.75, "f1": 0.74, "loss": 0.42},
        ),
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="cora",
            model_run="1",
            scores={"auc": 0.84, "accuracy": 0.79, "f1": 0.78, "loss": 0.36},
        ),
        _make_run(
            tmp_path,
            model_name="gcn",
            dataset="citeseer",
            model_run="0",
            scores={"auc": 0.72, "accuracy": 0.68, "f1": 0.66, "loss": 0.51},
        ),
    ]
    out_dir = tmp_path / "flat_out"
    out_dir.mkdir()

    plotter = HeatmapPlotter(normalize_columns=False, show_std=False)
    saved = plotter.plot(runs, output_dir=out_dir, create_subfolder=False)

    assert len(saved) == 1
    assert saved[0] == out_dir / "HeatmapPlot_test_gcn.png"
    assert saved[0].exists() and saved[0].stat().st_size > 0


def test_plot_single_dataset_warns_and_falls_back_to_val(tmp_path: Path) -> None:
    parsed = _make_run(
        tmp_path,
        model_name="mlp",
        dataset="cora",
        scores={"auc": 0.77},
        splits=("val",),
    )
    plotter = HeatmapPlotter()

    with pytest.warns(UserWarning, match="fewer than 2 datasets were detected"):
        saved = plotter.plot(parsed)

    assert len(saved) == 1
    assert saved[0].name == "HeatmapPlot_val_mlp.png"
    assert saved[0].exists() and saved[0].stat().st_size > 0


def test_plot_returns_empty_when_no_targets_or_no_eval_splits(tmp_path: Path) -> None:
    plotter = HeatmapPlotter()

    parsed = _make_run(tmp_path, model_name="gcn", dataset="cora", splits=("test",))
    assert plotter.plot(parsed, metric_names=["nonexistent_metric"]) == []

    train_only = _make_run(tmp_path, model_name="gcn", dataset="cora", splits=("train",))
    assert plotter.plot(train_only) == []


def test_plot_metric_heatmap_annotations_and_text_contrast() -> None:
    plotter = HeatmapPlotter(normalize_columns=True, show_std=True)
    plt = plotter._init_charting()
    fig, ax = plt.subplots(figsize=(4, 4))

    cell_scores = {
        ("gcn", "cora"): [0.80, 0.84],
        ("hgnnp", "cora"): [0.92],
        ("gcn", "citeseer"): [0.70],
        # ("hgnnp", "citeseer") missing -> "—"
    }

    plotter._plot_metric_heatmap(
        ax=ax,
        var_name="auc",
        cell_scores=cell_scores,
        model_order=["gcn", "hgnnp"],
        dataset_order=["cora", "citeseer"],
        fig=fig,
        plt=plt,
    )

    texts = {t.get_text(): t.get_color() for t in ax.texts}
    assert "—" in texts
    assert any("±" in label for label in texts)
    assert "white" in texts.values()
    assert "#111111" in texts.values()
    plt.close(fig)


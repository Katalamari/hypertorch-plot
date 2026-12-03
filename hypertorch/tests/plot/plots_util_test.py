from pathlib import Path
import pandas as pd
import pytest

from hypertorch.train.plot.plot_utils import (
    calculate_grid_dims,
    clean_experiment_name,
    collect_composite_split_data,
    collect_ranked_split_scores,
    fetch_last_split_value,
    fetch_split_vector,
    format_label,
    get_shade,
    normalize_metrics,
    resolve_dest_dir,
    resolve_model_group,
    resolve_plots_dir,
    resolve_run_naming,
    resolve_split_with_fallback,
    resolve_target_metrics,
    sanitize,
    validate_metrics,
    validate_metrics_list,
)
from hypertorch.types import ParsedMetrics


""" String Formatting & Naming Helper Tests """


def test_format_label() -> None:
    assert format_label("loss") == "Loss"
    assert format_label("local_loss") == "Local loss"
    assert format_label("avg_precision") == "Avg precision"
    assert format_label("auc") == "AUC"
    assert format_label("") == ""


def test_sanitize() -> None:
    assert sanitize("train/loss") == "train_loss"
    assert sanitize("checkpoint/model/v1") == "checkpoint_model_v1"
    assert sanitize("standard_metric") == "standard_metric"


def test_resolve_run_naming_single_run() -> None:
    prefix, stem = resolve_run_naming(is_multi=False, run_name="exp_1")
    assert prefix == "Experiment exp_1"
    assert stem == "exp_1"


def test_resolve_run_naming_multi_run() -> None:
    prefix, stem = resolve_run_naming(is_multi=True, run_name="exp_1")
    assert prefix == "Comparison"
    assert stem == "comparison"


def test_clean_and_resolve_model_group(tmp_path: Path) -> None:
    assert clean_experiment_name("2_gcn-h64_seed2_node-classification") == "gcn-h64"
    assert clean_experiment_name("0_hgnn-conv_run3_hyperlink-prediction") == "hgnn-conv"

    nested = tmp_path / "gcn-h32_seed3" / "version_0"
    nested.mkdir(parents=True)
    p_nested = ParsedMetrics(x_col="epoch", experiment_name="version_0", experiment_dir=nested)
    assert resolve_model_group(p_nested, 0) == "gcn-h32"

    p_empty = ParsedMetrics(x_col="epoch", experiment_name="", experiment_dir=Path(""))
    assert resolve_model_group(p_empty, 4) == "model_4"

    p_no_dir = ParsedMetrics(x_col="epoch", experiment_name="0seed1", experiment_dir=None)
    assert resolve_model_group(p_no_dir, 6) == "0seed1"


""" Color, Shading & Grid Layout Helper Tests """


def test_get_shade_single_split_and_non_hex_fallback() -> None:
    base_color = (0.2, 0.4, 0.6)
    assert get_shade(base_color=base_color, split_idx=0, num_splits=1) == base_color
    assert get_shade(base_color="tab:blue", split_idx=1, num_splits=3) == "tab:blue"


def test_get_shade_multi_split_progression() -> None:
    base_color = (0.2, 0.4, 0.6)
    num_splits = 3
    shade_0 = get_shade(base_color, split_idx=0, num_splits=num_splits)
    shade_1 = get_shade(base_color, split_idx=1, num_splits=num_splits)
    shade_2 = get_shade(base_color, split_idx=2, num_splits=num_splits)

    assert shade_0 != shade_1 != shade_2
    assert all(0.0 <= channel <= 1.0 for shade in (shade_0, shade_1, shade_2) for channel in shade)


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
    assert calculate_grid_dims(n_plots) == expected


""" Destination Directory Resolution Tests """


def test_resolve_dest_dir_single_run(tmp_path: Path) -> None:
    plots_dir = tmp_path / "plots"
    dest = resolve_dest_dir(
        plots_dir=plots_dir,
        is_multi=False,
        total_runs=1,
        create_subfolder=True,
    )
    assert dest == plots_dir
    assert dest.exists()


def test_resolve_dest_dir_multi_run_comparison_subfolder(tmp_path: Path) -> None:
    plots_dir = tmp_path / "plots"
    dest = resolve_dest_dir(
        plots_dir=plots_dir,
        is_multi=True,
        total_runs=2,
        create_subfolder=True,
    )
    assert dest == plots_dir / "comparison"
    assert dest.exists()


def test_resolve_dest_dir_multi_run_unique_subfolder(tmp_path: Path) -> None:
    plots_dir = tmp_path / "plots"
    dest = resolve_dest_dir(
        plots_dir=plots_dir,
        is_multi=False,
        total_runs=2,
        create_subfolder=True,
    )
    assert dest == plots_dir / "unique"
    assert dest.exists()


def test_resolve_dest_dir_multi_run_without_subfolder(tmp_path: Path) -> None:
    plots_dir = tmp_path / "plots"
    dest = resolve_dest_dir(
        plots_dir=plots_dir,
        is_multi=True,
        total_runs=2,
        create_subfolder=False,
    )
    assert dest == plots_dir
    assert dest.exists()


""" Metrics Normalization & Validation Tests """


def test_normalize_metrics_single_instance() -> None:
    m = ParsedMetrics(x_col="epoch")
    normalized = normalize_metrics(m)
    assert isinstance(normalized, list)
    assert len(normalized) == 1
    assert normalized[0] is m


def test_normalize_metrics_sequence() -> None:
    m1 = ParsedMetrics(x_col="epoch")
    m2 = ParsedMetrics(x_col="epoch")
    normalized = normalize_metrics([m1, m2])
    assert isinstance(normalized, list)
    assert len(normalized) == 2


def test_normalize_metrics_empty_raises_value_error() -> None:
    with pytest.raises(ValueError, match="No ParsedMetrics provided to plot"):
        normalize_metrics([])


def test_validate_metrics_valid() -> None:
    m = ParsedMetrics(x_col="epoch")
    m.add("loss", pd.DataFrame({"epoch": [0], "split": ["train"], "value": [0.5]}))
    validate_metrics(m)


def test_validate_metrics_missing_x_col_raises_error() -> None:
    m = ParsedMetrics(x_col="")
    with pytest.raises(ValueError, match="contains no primary column"):
        validate_metrics(m)


def test_validate_metrics_empty_metrics_raises_error() -> None:
    m = ParsedMetrics(x_col="epoch")
    with pytest.raises(ValueError, match="contains no metrics to plot"):
        validate_metrics(m)


def test_validate_metrics_list_valid() -> None:
    m1 = ParsedMetrics(x_col="epoch")
    m1.add("loss", pd.DataFrame({"epoch": [0], "split": ["train"], "value": [0.5]}))
    m2 = ParsedMetrics(x_col="epoch")
    m2.add("acc", pd.DataFrame({"epoch": [0], "split": ["val"], "value": [0.8]}))

    validate_metrics_list([m1, m2])


def test_validate_metrics_list_empty_raises_error() -> None:
    with pytest.raises(ValueError, match="ParsedMetrics list cannot be empty"):
        validate_metrics_list([])


def test_validate_metrics_list_mismatched_x_col_raises_error() -> None:
    m1 = ParsedMetrics(x_col="epoch")
    m1.add("loss", pd.DataFrame({"epoch": [0], "split": ["train"], "value": [0.5]}))
    m2 = ParsedMetrics(x_col="step")
    m2.add("loss", pd.DataFrame({"step": [0], "split": ["train"], "value": [0.5]}))

    with pytest.raises(ValueError, match="Mismatched primary column 'step' found"):
        validate_metrics_list([m1, m2])


""" Target Metric Resolution & Split Extraction Tests """


def test_resolve_target_metrics_defaults_preserves_order() -> None:
    m1 = ParsedMetrics(x_col="epoch")
    m1.add("loss", pd.DataFrame({"epoch": [0], "split": ["train"], "value": [0.5]}))
    m1.add("auc", pd.DataFrame({"epoch": [0], "split": ["val"], "value": [0.8]}))

    m2 = ParsedMetrics(x_col="epoch")
    m2.add("auc", pd.DataFrame({"epoch": [0], "split": ["val"], "value": [0.85]}))
    m2.add("accuracy", pd.DataFrame({"epoch": [0], "split": ["val"], "value": [0.9]}))

    targets = resolve_target_metrics([m1, m2], metric_names=None)
    assert targets == ["auc", "loss", "accuracy"]


def test_resolve_target_metrics_filtered_subset() -> None:
    m1 = ParsedMetrics(x_col="epoch")
    m1.add("loss", pd.DataFrame({"epoch": [0], "split": ["train"], "value": [0.5]}))
    m1.add("auc", pd.DataFrame({"epoch": [0], "split": ["val"], "value": [0.8]}))

    targets = resolve_target_metrics([m1], metric_names=["auc", "non_existent"])
    assert targets == ["auc"]


def test_split_value_vector_and_ranking_helpers() -> None:
    m1 = ParsedMetrics(x_col="epoch", experiment_name="model_a")
    m1.add("acc", pd.DataFrame({"epoch": [0, 1], "split": ["val", "val"], "value": [0.7, 0.8]}))
    m1.add("f1", pd.DataFrame({"epoch": [0], "split": ["val"], "value": [0.75]}))

    m2 = ParsedMetrics(x_col="epoch", experiment_name="model_b")
    m2.add("acc", pd.DataFrame({"epoch": [0], "split": ["val"], "value": [0.9]}))

    assert fetch_last_split_value(m1, "acc", "val") == 0.8
    assert fetch_last_split_value(m1, "missing", "val") is None

    vec = fetch_split_vector(m1, ["acc", "f1"], "val")
    assert vec is not None and vec.tolist() == [0.8, 0.75]
    assert fetch_split_vector(m1, ["acc", "missing"], "val") is None

    ranked = collect_ranked_split_scores([m1, m2], "acc", "val")
    assert ranked == [("model_b", 0.9), ("model_a", 0.8)]

    comp = collect_composite_split_data([m1, m2], ["acc", "f1"], "val")
    assert comp == [("model_a", {"acc": 0.8, "f1": 0.75}), ("model_b", {"acc": 0.9})]

    split, data = resolve_split_with_fallback(
        lambda s: collect_ranked_split_scores([m1, m2], "acc", s),
        primary_split="test",
        fallback_split="val",
    )
    assert split == "val"
    assert data == [("model_b", 0.9), ("model_a", 0.8)]


""" Plots Directory Resolution Tests """


def test_resolve_plots_dir_explicit_output_dir(tmp_path: Path) -> None:
    m = ParsedMetrics(x_col="epoch")
    out_dir = tmp_path / "custom_output"
    out_dir.mkdir()

    resolved_with_subfolder = resolve_plots_dir(
        metrics_list=[m],
        output_dir=out_dir,
        create_subfolder=True,
    )
    assert resolved_with_subfolder == out_dir / "plots"
    assert resolved_with_subfolder.exists()

    resolved_no_subfolder = resolve_plots_dir(
        metrics_list=[m],
        output_dir=out_dir,
        create_subfolder=False,
    )
    assert resolved_no_subfolder == out_dir


def test_resolve_plots_dir_from_single_experiment_dir(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_1"
    exp_dir.mkdir()
    m = ParsedMetrics(x_col="epoch", experiment_dir=exp_dir)

    resolved = resolve_plots_dir(
        metrics_list=[m],
        output_dir=None,
        create_subfolder=True,
    )
    assert resolved == exp_dir / "plots"
    assert resolved.exists()


def test_resolve_plots_dir_from_multi_experiment_dir(tmp_path: Path) -> None:
    logs_root = tmp_path / "logs"
    exp_1 = logs_root / "exp_1"
    exp_2 = logs_root / "exp_2"
    exp_1.mkdir(parents=True)
    exp_2.mkdir(parents=True)

    m1 = ParsedMetrics(x_col="epoch", experiment_dir=exp_1)
    m2 = ParsedMetrics(x_col="epoch", experiment_dir=exp_2)

    resolved = resolve_plots_dir(
        metrics_list=[m1, m2],
        output_dir=None,
        create_subfolder=True,
    )
    assert resolved == logs_root / "plots"
    assert resolved.exists()


def test_resolve_plots_dir_missing_destination_raises_error() -> None:
    m = ParsedMetrics(x_col="epoch", experiment_dir=None)
    with pytest.raises(ValueError, match="Could not find a destination path"):
        resolve_plots_dir(metrics_list=[m], output_dir=None, create_subfolder=True)


def test_resolve_plots_dir_nonexistent_directory_raises_error(tmp_path: Path) -> None:
    non_existent = tmp_path / "ghost_dir"
    m = ParsedMetrics(x_col="epoch", experiment_dir=non_existent)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_plots_dir(metrics_list=[m], output_dir=None, create_subfolder=True)

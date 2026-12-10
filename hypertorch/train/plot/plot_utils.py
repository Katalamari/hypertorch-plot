from collections.abc import Callable, Sequence
import colorsys
import math
from pathlib import Path
import re
from typing import Any, TypeVar

import numpy as np

from hypertorch.types import ParsedMetrics
from hypertorch.utils import validate_base_dir

T = TypeVar("T")

RUN_INDEX_PREFIX_PATTERN: re.Pattern[str] = re.compile(r"^\d+[_-]")
SEED_SUFFIX_PATTERN: re.Pattern[str] = re.compile(
    r"[_-](?:seed|run|rep|repeat|fold)[_-]?\d+(?=$|[/\\_-])",
    re.IGNORECASE,
)
TASK_SUFFIX_PATTERN: re.Pattern[str] = re.compile(
    r"[/\\_-](?:node-classification|hyperlink-prediction)(?=$|[/\\_-])",
    re.IGNORECASE,
)
ACRONYMS: frozenset[str] = frozenset(
    {
        "ap",
        "auc",
        "auprc",
        "auroc",
        "det",
        "ece",
        "f1",
        "fnr",
        "fpr",
        "ks",
        "mae",
        "mse",
        "pr",
        "rmse",
        "roc",
        "tnr",
        "toc",
        "tpr",
    }
)


def calculate_grid_dims(n_plots: int) -> tuple[int, int]:
    """Calculate (n_cols, n_rows) grid dimensions scaling as square-ish grids."""
    n_cols = math.ceil(math.sqrt(n_plots))
    n_rows = math.ceil(n_plots / n_cols)
    return n_cols, n_rows


def normalize_metrics(
    metrics: ParsedMetrics | Sequence[ParsedMetrics],
) -> list[ParsedMetrics]:
    """Normalize input into a non-empty list of ParsedMetrics instances."""
    if isinstance(metrics, ParsedMetrics):
        return [metrics]
    metrics_list = list(metrics)
    if not metrics_list:
        raise ValueError("No ParsedMetrics provided to plot.")
    return metrics_list


def validate_metrics(metrics: ParsedMetrics) -> None:
    """Validate that a single ParsedMetrics instance contains usable plotting data."""
    if not getattr(metrics, "x_col", None):
        raise ValueError("ParsedMetrics contains no primary column.")
    if len(metrics) == 0:
        raise ValueError("ParsedMetrics contains no metrics to plot.")


def validate_metrics_list(metrics_list: list[ParsedMetrics]) -> None:
    """Validate that all ParsedMetrics instances in a list are compatible."""
    if not metrics_list:
        raise ValueError("ParsedMetrics list cannot be empty.")
    primary_x = metrics_list[0].x_col
    for m in metrics_list:
        validate_metrics(m)
        if m.x_col != primary_x:
            raise ValueError(
                f"Mismatched primary column '{m.x_col}' found; "
                f"expected '{primary_x}' across all experiments."
            )


def resolve_target_metrics(
    metrics_list: list[ParsedMetrics],
    metric_names: list[str] | None,
) -> list[str]:
    """Resolve target metric names while strictly preserving insertion order."""
    if metric_names is not None:
        return [name for name in metric_names if any(name in m for m in metrics_list)]
    seen: set[str] = set()
    targets: list[str] = []
    for m in metrics_list:
        for name in m.names():
            if name not in seen:
                seen.add(name)
                targets.append(name)
    return targets


def resolve_plots_dir(
    metrics_list: list[ParsedMetrics],
    output_dir: str | Path | None,
    create_subfolder: bool,
) -> Path:
    """Resolve and create the root directory where plots should be written."""
    if output_dir is not None:
        raw_base: str | Path = output_dir
    else:
        exp_dir = next(
            (m.experiment_dir for m in metrics_list if m.experiment_dir is not None),
            None,
        )
        if exp_dir is None:
            raise ValueError(
                "Could not find a destination path. Provide `output_dir` or ensure "
                "`ParsedMetrics.experiment_dir` is set."
            )
        raw_base = (
            exp_dir.parent if len(metrics_list) > 1 and exp_dir.parent != exp_dir else exp_dir
        )

    base_dir = Path(validate_base_dir(raw_base))
    plots_dir = base_dir / "plots" if create_subfolder else base_dir
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def resolve_run_naming(is_multi: bool, run_name: str) -> tuple[str, str]:
    """Return `(title_prefix, filename_suffix)` for single-run vs. comparison plots."""
    if is_multi:
        return "Comparison", "comparison"
    return f"Experiment {run_name}", run_name


def resolve_dest_dir(
    plots_dir: Path,
    is_multi: bool,
    total_runs: int,
    create_subfolder: bool,
) -> Path:
    """Create and return the final output directory for plot files."""
    if not create_subfolder:
        dest_dir = plots_dir
    elif is_multi:
        dest_dir = plots_dir / "comparison"
    elif total_runs > 1:
        dest_dir = plots_dir / "unique"
    else:
        dest_dir = plots_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    return dest_dir


def format_label(var_name: str) -> str:
    """Format a metric identifier into a human-readable axis or panel label."""
    cleaned = var_name.replace("/", " ").replace("_", " ").strip()
    words = cleaned.split()
    if not words:
        return ""
    formatted = [
        word.upper()
        if word.lower() in ACRONYMS
        else (word.capitalize() if idx == 0 else word.lower())
        for idx, word in enumerate(words)
    ]
    return " ".join(formatted)


def sanitize(text: str) -> str:
    """Sanitize a metric or run identifier for safe use in filenames."""
    cleaned = re.sub(r"[^\w\-]+", "_", text.strip())
    return re.sub(r"_+", "_", cleaned).strip("_") or "plot"


def get_shade(base_color: Any, split_idx: int, num_splits: int) -> Any:
    """Generate distinct lightness shades of a base color across multiple splits."""
    if num_splits <= 1:
        return base_color
    if isinstance(base_color, str) and base_color.startswith("#"):
        hex_val = base_color.lstrip("#")
        r, g, b = (int(hex_val[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    elif isinstance(base_color, (tuple, list)) and len(base_color) >= 3:
        r, g, b = float(base_color[0]), float(base_color[1]), float(base_color[2])
    else:
        return base_color

    hue, lightness, saturation = colorsys.rgb_to_hls(r, g, b)
    factor = 0.75 + (0.5 * split_idx / max(num_splits - 1, 1))
    new_lightness = max(0.2, min(0.82, lightness * factor))
    return colorsys.hls_to_rgb(hue, new_lightness, saturation)


def find_matching_split(
    splits: Sequence[str],
    split_name: str,
    *,
    exact_aliases: Sequence[str] = (),
) -> str | None:
    """Find the first split label matching exact aliases or containing split_name."""
    if exact_aliases:
        alias_set = {a.lower() for a in exact_aliases}
        matched = next((s for s in splits if s.lower() in alias_set), None)
        if matched is not None:
            return matched
    target = split_name.lower()
    return next((s for s in splits if target in s.lower()), None)


def fetch_last_split_value(
    parsed: ParsedMetrics,
    key: str,
    split_name: str,
    *,
    exact_aliases: Sequence[str] = (),
) -> float | None:
    """Fetch the final logged value of a metric for a matching split."""
    if key not in parsed:
        return None

    df = parsed.fetch(key)
    splits = [str(s) for s in df["split"].unique()]
    matched = find_matching_split(splits, split_name, exact_aliases=exact_aliases)
    if matched is None:
        return None

    split_df = df[df["split"] == matched]
    if split_df.empty:
        return None

    return float(split_df["value"].iloc[-1])


def fetch_split_vector(
    parsed: ParsedMetrics,
    keys: Sequence[str],
    split_name: str,
) -> np.ndarray | None:
    """Fetch a 1D float array of final split values for all keys, or None if any is missing."""
    values = np.zeros(len(keys), dtype=float)
    for idx, key in enumerate(keys):
        val = fetch_last_split_value(parsed, key, split_name)
        if val is None:
            return None
        values[idx] = val
    return values


def resolve_split_with_fallback(
    collector: Callable[[str], T],
    primary_split: str = "test",
    fallback_split: str = "val",
    is_empty: Callable[[T], bool] | None = None,
) -> tuple[str, T]:
    """Collect data for primary_split, falling back to fallback_split if empty."""
    primary_data = collector(primary_split)
    empty = is_empty(primary_data) if is_empty is not None else not bool(primary_data)
    if not empty:
        return primary_split, primary_data

    fallback_data = collector(fallback_split)
    return fallback_split, fallback_data


def detect_indexed_metric_count(
    parsed: ParsedMetrics,
    pattern: re.Pattern[str],
    required_prefixes: Sequence[str],
    description: str,
    *,
    index_group: int = 1,
    min_count: int = 2,
) -> int:
    """Detect and validate a contiguous 0..N-1 set of indexed metric keys."""
    names = set(parsed.names())
    indices = [
        int(match.group(index_group))
        for name in names
        if (match := pattern.match(name)) is not None
    ]
    if indices:
        count = max(indices) + 1
        expected = {f"{prefix}{idx}" for idx in range(count) for prefix in required_prefixes}
        if count >= min_count and expected.issubset(names):
            return count

    run_id = parsed.experiment_name or "unknown"
    raise ValueError(f"ParsedMetrics '{run_id}' does not contain complete {description}.")


def resolve_run_label(parsed: ParsedMetrics, idx: int) -> str:
    """Resolve the display label for a single ParsedMetrics run."""
    model_name = (parsed.model_name or "").strip()
    if model_name and model_name != "Not-Specified":
        label = model_name
    elif parsed.experiment_name:
        label = parsed.experiment_name
    else:
        label = f"run_{idx}"

    if parsed.model_run is not None:
        return f"{label} (run {parsed.model_run})"
    return label


def collect_composite_split_data(
    metrics_list: Sequence[ParsedMetrics],
    targets: Sequence[str],
    split_name: str,
) -> list[tuple[str, dict[str, float]]]:
    """Collect final target metric values for one split per run."""
    comp_data: list[tuple[str, dict[str, float]]] = []
    for run_idx, m in enumerate(metrics_list):
        run_label = resolve_run_label(m, run_idx)
        model_metrics: dict[str, float] = {}
        for var_name in targets:
            val = fetch_last_split_value(m, var_name, split_name)
            if val is not None:
                model_metrics[var_name] = val
        if model_metrics:
            comp_data.append((run_label, model_metrics))
    return comp_data


def collect_ranked_split_scores(
    metrics_list: Sequence[ParsedMetrics],
    var_name: str,
    split_name: str,
) -> list[tuple[str, float]]:
    """Extract and sort final scores descending for one metric in a split."""
    scores: list[tuple[str, float]] = []
    for run_idx, m in enumerate(metrics_list):
        val = fetch_last_split_value(m, var_name, split_name)
        if val is not None:
            run_label = resolve_run_label(m, run_idx)
            scores.append((run_label, val))
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def clean_experiment_name(raw_name: str) -> str:
    """Strip run index prefixes, seed/fold tags, and task suffixes from a run label."""
    cleaned = RUN_INDEX_PREFIX_PATTERN.sub("", raw_name)
    cleaned = SEED_SUFFIX_PATTERN.sub("", cleaned)
    cleaned = TASK_SUFFIX_PATTERN.sub("", cleaned).strip("_-/\\")
    return cleaned or raw_name


def resolve_model_group(parsed: ParsedMetrics, fallback_idx: int) -> str:
    """Resolve the canonical model name used to aggregate multiple seeds."""
    model_name = (parsed.model_name or "").strip()
    if model_name and model_name != "Not-Specified":
        return clean_experiment_name(model_name)

    candidates: list[str] = []
    if parsed.experiment_name:
        candidates.append(parsed.experiment_name)
    if parsed.experiment_dir is not None:
        if parsed.experiment_dir.name:
            candidates.append(parsed.experiment_dir.name)
        if parsed.experiment_dir.parent.name:
            candidates.append(parsed.experiment_dir.parent.name)

    raw_name = next(
        (c for c in candidates if SEED_SUFFIX_PATTERN.search(c)),
        candidates[0] if candidates else f"model_{fallback_idx}",
    )
    return clean_experiment_name(raw_name)

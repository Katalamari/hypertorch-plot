from collections.abc import Iterator
import heapq
import os
from pathlib import Path
import re
from typing import Any
import warnings

import pandas as pd
from hypertorch.types import ParsedMetrics
from hypertorch.utils import validate_base_dir


class LogParser:
    """
    Find and parse experiment metric logs into tidy ParsedMetrics containers.

    Tracks directories and maps each directory to its associated CSV log paths.

    Args:
        base_logs_dir: Root directory path where experiment logs are stored.
            Defaults to "hypertorch_logs".

    Raises:
        FileNotFoundError: If base_logs_dir does not exist.
        NotADirectoryError: If base_logs_dir is not a directory.
    """

    COMPOSITE_METADATA_COLS: tuple[str, ...] = ("dataset", "model_name", "model_run")

    def __init__(self, base_logs_dir: str | Path = "hypertorch_logs") -> None:
        """
        Initialize the LogParser with a validated base logs directory.

        Args:
            base_logs_dir: Root directory path where experiment logs are stored.
                Defaults to "hypertorch_logs".

        Raises:
            FileNotFoundError: If base_logs_dir does not exist.
            NotADirectoryError: If base_logs_dir is not a directory.
        """
        self._base_logs_dir: Path = validate_base_dir(base_logs_dir)
        self._dir_to_csvs: dict[
            Path, list[Path]
        ] = {}  # Once explored, retrieving csv is an O(1) operation

    @staticmethod
    def _safe_mtime(entry: os.DirEntry) -> float:
        """
        Safely fetch the modification time from a filesystem DirEntry.

        Args:
            entry: Directory entry object from an active scandir iterator.

        Returns:
            mtime: Last modification timestamp in seconds since epoch, or 0.0 on error.
        """
        try:
            return entry.stat().st_mtime
        except OSError:
            return 0.0

    @classmethod
    def _iter_csvs(cls, root: str | Path, max_depth: int = 4) -> Iterator[Path]:
        """
        Explore directory depth-first yielding CSV files ordered newest to oldest.

        Prunes non-metric directories such as checkpoint and weight folders.

        Args:
            root: Root directory path to begin scanning.
            max_depth: Maximum recursion depth from root. Defaults to 4.

        Yields:
            csv_path: Paths to matching .csv files.
        """
        skip_dirs = {"comparison"}

        def _walk(current: str, depth: int) -> Iterator[Path]:
            if depth > max_depth:
                return
            try:
                with os.scandir(current) as it:
                    entries = list(it)
            except OSError:
                return

            entries.sort(key=cls._safe_mtime, reverse=True)

            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith(".csv"):
                    yield Path(entry.path)

            for entry in entries:
                if entry.is_dir() and entry.name.lower() not in skip_dirs:
                    yield from _walk(entry.path, depth + 1)

        yield from _walk(str(root), 1)

    @property
    def base_logs_dir(self) -> Path:
        """
        Root directory where experiment logs are located.

        Returns:
            path: Absolute Path to the base logs directory.
        """
        return self._base_logs_dir

    @property
    def directory_paths(self) -> list[Path]:
        """
        Queued directories containing CSV files ready for parsing.

        Returns:
            paths: List of directory Paths queued in memory.
        """
        return list(self._dir_to_csvs.keys())

    @property
    def dir_to_csvs(self) -> dict[Path, list[Path]]:
        """
        Mapping of queued directory paths to their linked CSV file paths.

        Returns:
            mapping: Shallow copy mapping of directory Paths to lists of linked CSV Paths.
        """
        return {d: list(csvs) for d, csvs in self._dir_to_csvs.items()}

    def move_base_dir(self, new_base_dir: str | Path) -> None:
        """
        Update the root search directory without clearing queued directories.

        Args:
            new_base_dir: New base directory path to search within.

        Raises:
            FileNotFoundError: If new_base_dir does not exist.
            NotADirectoryError: If new_base_dir is not a directory.
        """
        self._base_logs_dir = validate_base_dir(new_base_dir)

    def _normalize_path(self, path: str | Path) -> Path:
        """
        Resolve path against the working directory or fallback to base_logs_dir.

        Args:
            path: Target path to resolve.

        Returns:
            target: Absolute, normalized Path instance.
        """
        target = Path(path)
        if not target.is_absolute() and not target.exists():
            target = self._base_logs_dir / target
        return target.resolve()

    def _register_csv(self, csv_path: Path) -> None:
        """
        Link a CSV file path with its parent directory in the internal lookup cache.

        Args:
            csv_path: Path to the CSV file to link.
        """
        resolved_csv = csv_path.resolve()
        run_dir = resolved_csv.parent.resolve()
        if run_dir not in self._dir_to_csvs:
            self._dir_to_csvs[run_dir] = []
        if resolved_csv not in self._dir_to_csvs[run_dir]:
            self._dir_to_csvs[run_dir].append(resolved_csv)

    def get_csvs_for_directory(self, directory: str | Path) -> list[Path]:
        """
        Retrieve linked CSV paths for a directory, scanning disk only on cache miss.

        Args:
            directory: Directory path or folder name to retrieve linked CSVs for.

        Returns:
            matching_csvs: List of linked CSV Paths found for the directory.

        Raises:
            FileNotFoundError: If the directory does not exist or contains no CSV files.
            NotADirectoryError: If the target path is not a directory.
        """
        target_dir = self._normalize_path(directory)

        matching_csvs = [
            csv
            for run_dir, csvs in self._dir_to_csvs.items()
            if run_dir == target_dir or run_dir.is_relative_to(target_dir)
            for csv in csvs
        ]
        if matching_csvs:
            return matching_csvs

        if not target_dir.exists():
            raise FileNotFoundError(f"Directory '{target_dir}' does not exist.")
        if not target_dir.is_dir():
            raise NotADirectoryError(f"Path '{target_dir}' is not a directory.")

        for csv_path in self._iter_csvs(target_dir, max_depth=4):
            self._register_csv(csv_path)

        matching_csvs = [
            csv
            for run_dir, csvs in self._dir_to_csvs.items()
            if run_dir == target_dir or run_dir.is_relative_to(target_dir)
            for csv in csvs
        ]
        if not matching_csvs:
            raise FileNotFoundError(f"No CSV files found inside directory '{target_dir}'.")

        return matching_csvs

    def discover_from_latest_dir(self, num: int = 1) -> None:
        """
        Find the latest experiment directories and link all CSVs within them.

        Args:
            num: Number of recent experiment folders to inspect. Defaults to 1.

        Raises:
            ValueError: If num is less than 1.
            FileNotFoundError: If base_logs_dir has no experiment folders or no CSVs.
            OSError: If directory traversal fails.
        """
        if num < 1:
            raise ValueError(f"discover_latest() requires num >= 1, but got {num}.")

        validate_base_dir(self._base_logs_dir)

        try:
            with os.scandir(self._base_logs_dir) as it:
                latest_exp_dirs = heapq.nlargest(
                    num,
                    (entry for entry in it if entry.is_dir()),
                    key=self._safe_mtime,
                )
        except OSError as err:
            raise OSError(f"Failed to scan directory '{self._base_logs_dir}': {err}") from err

        if not latest_exp_dirs:
            raise FileNotFoundError(f"No experiment folders found inside '{self._base_logs_dir}'.")

        found_any = False
        for entry in latest_exp_dirs:
            for csv_path in self._iter_csvs(entry.path, max_depth=4):
                self._register_csv(csv_path)
                found_any = True

        if not found_any:
            raise FileNotFoundError(
                "No CSV metric files found inside any experiment folder in "
                f"'{self._base_logs_dir}'."
            )

    def discover_latest_metrics(self, num: int = 1) -> None:
        """
        Find the latest CSV metric files across experiment folders and link them.

        Scans top-level experiment folders newest-to-oldest and halts traversal
        as soon as num individual CSV files are discovered.

        Args:
            num: Number of recent metric CSV files to discover. Defaults to 1.

        Raises:
            ValueError: If num is less than 1.
            FileNotFoundError: If base_logs_dir has no experiment folders or no CSVs.
            OSError: If directory traversal fails.
        """
        if num < 1:
            raise ValueError(f"discover_latest_metrics() requires num >= 1, but got {num}.")

        validate_base_dir(self._base_logs_dir)

        try:
            with os.scandir(self._base_logs_dir) as it:
                top_dirs = [entry for entry in it if entry.is_dir()]
        except OSError as err:
            raise OSError(f"Failed to scan directory '{self._base_logs_dir}': {err}") from err

        if not top_dirs:
            raise FileNotFoundError(f"No experiment folders found inside '{self._base_logs_dir}'.")

        top_dirs.sort(key=self._safe_mtime, reverse=True)

        found_count = 0
        for entry in top_dirs:
            for csv_path in self._iter_csvs(entry.path, max_depth=4):
                self._register_csv(csv_path)
                found_count += 1
                if found_count >= num:
                    return

        if found_count == 0:
            raise FileNotFoundError(
                "No CSV metric files found inside any experiment folder in "
                f"'{self._base_logs_dir}'."
            )

    def discover_directory(self, directory_name: str | Path) -> None:
        """
        Scan a specific directory, linking all subdirectories and their CSVs.

        Args:
            directory_name: Folder name or relative/absolute path to search within.

        Raises:
            FileNotFoundError: If the directory does not exist or contains no CSV files.
            NotADirectoryError: If the target path is not a directory.
        """
        target_dir = self._normalize_path(directory_name)

        if not target_dir.exists():
            raise FileNotFoundError(f"Directory '{target_dir}' does not exist.")

        if not target_dir.is_dir():
            raise NotADirectoryError(f"Path '{target_dir}' is not a directory.")

        found_any = False
        for csv_path in self._iter_csvs(target_dir, max_depth=4):
            self._register_csv(csv_path)
            found_any = True

        if not found_any:
            raise FileNotFoundError(f"No CSV files found inside '{target_dir}'.")

    def parse_from_path(
        self,
        csv_or_dir_path: str | Path,
        experiment_name: str | None = None,
        model_name: str | None = None,
    ) -> ParsedMetrics:
        """
        Parse a single metric run from an explicit CSV file or run folder.

        If a directory is given, uses the newest linked CSV file found.

        Args:
            csv_or_dir_path: Path to a CSV file or directory containing one.
            experiment_name: Optional explicit experiment name override.
            model_name: Optional explicit model name override.

        Returns:
            parsed: Tidy ParsedMetrics container representing the run.

        Raises:
            FileNotFoundError: If the target path or CSV does not exist.
            ValueError: If the path does not point to a valid single-run CSV file.
        """
        path = self._normalize_path(csv_or_dir_path)

        if path.is_dir():
            csv_list = self.get_csvs_for_directory(path)
            target_csv = csv_list[0]
        else:
            target_csv = self._resolve_and_validate_path(path)

        parsed_runs = self._parse_file(
            target_csv,
            experiment_name=experiment_name,
            model_name=model_name,
        )
        if len(parsed_runs) != 1:
            raise ValueError(
                f"CSV file '{target_csv}' contains {len(parsed_runs)} runs (composite log). "
                "Use parse() or parse_all() instead."
            )
        return parsed_runs[0]

    def parse(
        self,
        *directories: str | Path,
        experiment_name: str | None = None,
        model_name: str | None = None,
    ) -> list[ParsedMetrics]:
        """
        Parse all CSV metrics linked to the specified directories or CSV file paths.

        Args:
            *directories: One or more directory paths, directory names, or CSV file paths.
            experiment_name: Optional explicit experiment name override.
            model_name: Optional explicit model name override.

        Returns:
            parsed_metrics: List of ParsedMetrics instances for all linked CSVs.

        Raises:
            ValueError: If no paths are provided.
        """
        if not directories:
            raise ValueError("No directory paths provided to parse().")

        parsed_metrics: list[ParsedMetrics] = []
        for d in directories:
            normalized = self._normalize_path(d)
            if normalized.is_file():
                target_csv = self._resolve_and_validate_path(normalized)
                parsed_metrics.extend(
                    self._parse_file(
                        target_csv,
                        experiment_name=experiment_name,
                        model_name=model_name,
                    )
                )
            else:
                csv_list = self.get_csvs_for_directory(d)
                for csv_file in csv_list:
                    parsed_metrics.extend(
                        self._parse_file(
                            csv_file,
                            experiment_name=experiment_name,
                            model_name=model_name,
                        )
                    )

        return parsed_metrics

    def parse_all(
        self,
        experiment_name: str | None = None,
        model_name: str | None = None,
    ) -> list[ParsedMetrics]:
        """
        Parse all CSV metrics across all queued directories in memory.

        Args:
            experiment_name: Optional explicit experiment name override.
            model_name: Optional explicit model name override.

        Returns:
            parsed_metrics: List of ParsedMetrics instances for all queued CSVs.

        Raises:
            ValueError: If no directories are currently queued in memory.
        """
        if not self._dir_to_csvs:
            raise ValueError(
                "No directories queued in LogParser. "
                "Call discover_latest() or discover_directory() first, "
                "or pass paths directly to parse()."
            )

        parsed_metrics: list[ParsedMetrics] = []
        for csv_list in self._dir_to_csvs.values():
            for csv_file in csv_list:
                parsed_metrics.extend(
                    self._parse_file(
                        csv_file,
                        experiment_name=experiment_name,
                        model_name=model_name,
                    )
                )

        return parsed_metrics

    def _resolve_location_metadata(
        self,
        resolved_path: Path,
        experiment_name: str | None = None,
        model_name: str | None = None,
    ) -> tuple[Path, str, str]:
        """
        Infer experiment directory, experiment_name, and model_name from a CSV path.

        If no explicit experiment_name is given, uses the ancestor directory matching
        'experiment_*' (or falls back to the top-level run directory). If no explicit
        model_name is given, uses the CSV parent directory's name, or 'Not-Specified'
        when the CSV sits directly inside the experiment directory.
        """
        exp_dir = next(
            (
                parent
                for parent in resolved_path.parents
                if parent.name.lower().startswith("experiment")
            ),
            None,
        )
        if exp_dir is None:
            if resolved_path.is_relative_to(self._base_logs_dir):
                rel_parts = resolved_path.relative_to(self._base_logs_dir).parts
                exp_dir = (
                    self._base_logs_dir / rel_parts[0]
                    if len(rel_parts) > 1
                    else resolved_path.parent
                )
            else:
                exp_dir = resolved_path.parent

        inferred_exp_name = exp_dir.name
        inferred_model_name = (
            "Not-Specified"
            if resolved_path.parent == exp_dir
            else resolved_path.parent.name
        )

        final_exp_name = experiment_name if experiment_name is not None else inferred_exp_name
        final_model_name = model_name if model_name is not None else inferred_model_name
        return exp_dir, final_exp_name, final_model_name

    @staticmethod
    def _normalize_run_id(raw_run: Any) -> int | str | None:
        """Normalize a raw model_run cell value into an int, str, or None."""
        if pd.isna(raw_run):
            return None
        if (
            isinstance(raw_run, (int, float))
            and not isinstance(raw_run, bool)
            and float(raw_run).is_integer()
        ):
            return int(raw_run)
        text = str(raw_run).strip()
        return text if text else None

    @staticmethod
    def _normalize_str_meta(raw_val: Any) -> str | None:
        """Normalize a raw string metadata cell value into a stripped str or None."""
        if pd.isna(raw_val):
            return None
        text = str(raw_val).strip()
        return text if text else None

    @staticmethod
    def _build_parsed_metrics(
        df: pd.DataFrame,
        x_col: str,
        metric_cols: list[str],
        variables: list[str],
        csv_path: Path,
        experiment_dir: Path,
        experiment_name: str,
        dataset: str | None = None,
        model_name: str | None = None,
        model_run: int | str | None = None,
    ) -> ParsedMetrics:
        """Melt metric columns for a single run DataFrame into a ParsedMetrics container."""
        parsed = ParsedMetrics(
            x_col=x_col,
            csv_path=csv_path,
            experiment_dir=experiment_dir,
            experiment_name=experiment_name,
            dataset=dataset,
            model_name=model_name,
            model_run=model_run,
        )

        for var_name in variables:
            matching_cols = [
                c
                for c in metric_cols
                if c == var_name or ("/" in c and c.split("/", 1)[1] == var_name)
            ]

            melted = df.melt(
                id_vars=[x_col],
                value_vars=matching_cols,
                var_name="split",
                value_name="value",
            ).dropna(subset=["value"])

            if melted.empty:
                continue

            melted["split"] = melted["split"].astype(str).str.split("/").str[0]
            parsed.add(var_name, melted)

        return parsed

    def _parse_file(
        self,
        csv_path: Path,
        experiment_name: str | None = None,
        model_name: str | None = None,
    ) -> list[ParsedMetrics]:
        """
        Validate, reshape, and load raw CSV data into tidy ParsedMetrics containers.

        Supports both single-run CSV logs and composite multi-experiment/model/run CSVs
        containing `dataset`, `model_name`, and/or `model_run` metadata columns.

        Args:
            csv_path: Path to the target CSV metric log file.
            experiment_name: Optional explicit experiment name override.
            model_name: Optional explicit model name override.

        Returns:
            parsed_runs: List of tidy ParsedMetrics containers holding split-indexed metrics.
        """
        raw_df, resolved_path = self._load_csv(csv_path)
        exp_dir, resolved_exp_name, resolved_model_name = self._resolve_location_metadata(
            resolved_path,
            experiment_name=experiment_name,
            model_name=model_name,
        )

        present_meta_cols = [c for c in self.COMPOSITE_METADATA_COLS if c in raw_df.columns]
        non_meta_cols = [c for c in raw_df.columns if c not in self.COMPOSITE_METADATA_COLS]
        fallback_col = non_meta_cols[0] if non_meta_cols else str(raw_df.columns[0])

        x_col = (
            "epoch"
            if "epoch" in raw_df.columns
            else ("step" if "step" in raw_df.columns else fallback_col)
        )

        tracking_cols = {"epoch", "step", x_col, *self.COMPOSITE_METADATA_COLS}
        metric_cols = [c for c in raw_df.columns if c not in tracking_cols]

        variables: list[str] = []
        for col in metric_cols:
            clean_var = col.split("/", 1)[1] if "/" in col else col
            if clean_var not in tracking_cols and clean_var not in variables:
                variables.append(clean_var)

        if not present_meta_cols:
            return [
                self._build_parsed_metrics(
                    df=raw_df,
                    x_col=x_col,
                    metric_cols=metric_cols,
                    variables=variables,
                    csv_path=resolved_path,
                    experiment_dir=exp_dir,
                    experiment_name=resolved_exp_name,
                    model_name=resolved_model_name,
                )
            ]

        parsed_runs: list[ParsedMetrics] = []
        for group_keys, group_df in raw_df.groupby(present_meta_cols, sort=False, dropna=False):
            key_tuple = group_keys if isinstance(group_keys, tuple) else (group_keys,)
            meta_map = dict(zip(present_meta_cols, key_tuple, strict=True))

            dataset_val = self._normalize_str_meta(meta_map.get("dataset"))
            model_val = self._normalize_str_meta(meta_map.get("model_name"))
            run_val = self._normalize_run_id(meta_map.get("model_run"))

            final_exp = (
                experiment_name
                if experiment_name is not None
                else (dataset_val if dataset_val is not None else resolved_exp_name)
            )
            final_model = (
                model_name
                if model_name is not None
                else (model_val if model_val is not None else resolved_model_name)
            )

            run_exp_dir = exp_dir
            if dataset_val is not None:
                candidate_dir = resolved_path.parent / dataset_val
                if candidate_dir.is_dir():
                    run_exp_dir = candidate_dir

            parsed_runs.append(
                self._build_parsed_metrics(
                    df=group_df,
                    x_col=x_col,
                    metric_cols=metric_cols,
                    variables=variables,
                    csv_path=resolved_path,
                    experiment_dir=run_exp_dir,
                    experiment_name=re.sub(r'[\/:*?"<>|]', "_", final_exp),
                    dataset=dataset_val,
                    model_name=final_model,
                    model_run=run_val,
                )
            )

        return parsed_runs

    def _resolve_and_validate_path(self, path: str | Path) -> Path:
        """
        Validate that a file exists and has a valid CSV extension.

        Args:
            path: Target file path to validate.

        Returns:
            target_path: Validated, absolute Path to the CSV file.

        Raises:
            ValueError: If the file does not have a .csv extension.
            FileNotFoundError: If the CSV file does not exist on disk.
        """
        target_path = self._normalize_path(path)

        if target_path.suffix.lower() != ".csv":
            raise ValueError(f"File '{target_path}' is not a CSV file.")

        if not target_path.is_file():
            raise FileNotFoundError(f"CSV file '{target_path}' does not exist.")

        return target_path

    def _load_csv(self, path: str | Path) -> tuple[pd.DataFrame, Path]:
        """
        Load raw CSV log data into a pandas DataFrame.

        Args:
            path: File path of the CSV log to read.

        Returns:
            result: Tuple of (raw_df, resolved_path).

        Raises:
            ValueError: If the CSV file is completely empty.
            FileNotFoundError: If the CSV file does not exist.
        """
        resolved_path = self._resolve_and_validate_path(path)
        try:
            raw_df = pd.read_csv(resolved_path)
        except pd.errors.EmptyDataError:
            raise ValueError(f"CSV file '{resolved_path}' is completely empty.") from None

        if raw_df.empty:
            warnings.warn(
                f"CSV file '{resolved_path}' contains headers but no data rows.",
                category=UserWarning,
                stacklevel=2,
            )

        return raw_df, resolved_path
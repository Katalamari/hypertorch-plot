from abc import ABC, abstractmethod
from collections.abc import Sequence
import importlib
import importlib.util
from pathlib import Path
from typing import Any, ClassVar

from hypertorch.types import ParsedMetrics


class Plotter(ABC):
    """Abstract Base Class (ABC) for all experiment plotters in HyperTorch.

    Establishes a common structure, inherited by classes that specialize
    in specific chart types (Line, Scatter, etc.).
    """

    colourblind_palette: ClassVar[list[str]] = [
        "#0173B2",
        "#DE8F05",
        "#007848",
        "#D55E00",
        "#CC78BC",
        "#A37D50",
        "#F2A9DC",
        "#949494",
        "#ECE133",
        "#56B4E9",
    ]

    marker_succession: ClassVar[list[str]] = [
        "o",
        "P",
        "*",
        "s",
        "X",
        "D",
    ]

    @staticmethod
    def _is_plotting_available() -> bool:
        """
        Check whether matplotlib is importable in the environment.

        Returns:
            available: True when matplotlib can be imported.
        """
        return importlib.util.find_spec("matplotlib") is not None

    @classmethod
    def _init_plotting(cls) -> Any:
        """
        Validate plotting dependencies and configure matplotlib backend.

        Returns:
            modules: matplotlib.pyplot

        Raises:
            ImportError: If matplotlib is not installed.
        """
        if not cls._is_plotting_available():
            raise ImportError(
                "Plotting dependencies are not available. "
                "Install them with `pip install hypertorch[plotting]`"
            )
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt = importlib.import_module("matplotlib.pyplot")
        plt.style.use("seaborn-v0_8-whitegrid")
        return plt

    @classmethod
    def _init_charting(cls) -> Any:
        """
        Validate plotting dependencies and configure matplotlib backend.

        Returns:
            modules: matplotlib.pyplot

        Raises:
            ImportError: If matplotlib is not installed.
        """
        if not cls._is_plotting_available():
            raise ImportError(
                "Plotting dependencies are not available. "
                "Install them with `pip install hypertorch[plotting]`"
            )
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt = importlib.import_module("matplotlib.pyplot")
        plt.style.use("seaborn-v0_8-white")
        return plt

    @abstractmethod
    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        """
        Render and save plot images from parsed metrics.

        Args:
            metrics: Single ParsedMetrics or sequence of metrics to plot.
            metric_names: Optional subset of metric variables to plot.
            output_dir: Optional destination path for plot outputs.
            create_subfolder: Whether to save inside a 'plots' subfolder.

        Returns:
            paths: List of file paths to generated plot images.
        """

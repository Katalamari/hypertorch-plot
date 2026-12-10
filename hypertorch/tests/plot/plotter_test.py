from collections.abc import Sequence
from pathlib import Path
from typing import Any
import pytest

from hypertorch.train.plot import Plotter
from hypertorch.types import ParsedMetrics


class DummyPlotter(Plotter):
    """Concrete implementation of Plotter for unit testing."""

    def plot(
        self,
        metrics: ParsedMetrics | Sequence[ParsedMetrics],
        metric_names: list[str] | None = None,
        output_dir: str | Path | None = None,
        create_subfolder: bool = True,
    ) -> list[Path]:
        return []


""" ABC Enforcement & Dependency Initialization Tests """


def test_plotter_cannot_instantiate_abc_directly() -> None:
    assert Plotter.__abstractmethods__ == {"plot"}
    plotter_cls: Any = Plotter
    with pytest.raises(TypeError):
        plotter_cls()

    dummy = DummyPlotter()
    assert dummy.plot(ParsedMetrics(x_col="epoch")) == []


def test_plotter_is_plotting_available_returns_bool() -> None:
    available = Plotter._is_plotting_available()
    assert isinstance(available, bool)


def test_plotter_is_plotting_available_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda _: None)
    assert Plotter._is_plotting_available() is False


def test_plotter_init_plotting_success() -> None:
    plt = Plotter._init_plotting()
    assert plt is not None


def test_plotter_init_charting_success() -> None:
    plt = Plotter._init_charting()
    assert plt is not None


def test_plotter_init_plotting_missing_raises_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Plotter, "_is_plotting_available", staticmethod(lambda: False))
    with pytest.raises(ImportError, match="Plotting dependencies are not available"):
        Plotter._init_plotting()


def test_plotter_init_charting_missing_raises_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Plotter, "_is_plotting_available", staticmethod(lambda: False))
    with pytest.raises(ImportError, match="Plotting dependencies are not available"):
        Plotter._init_charting()

"""Побудова графіків у пам'яті, без спільних файлів на диску."""

from __future__ import annotations

import io

from matplotlib.axes import Axes
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.figure import Figure

from ..domain import ForecastResult, PriceSeries


def _draw_grid(axes: Axes) -> None:
    """Горизонтальна сітка й підписи місяців, що не накладаються."""
    axes.grid(axis="y", color="#e3e6ea", linewidth=0.8)
    axes.xaxis.set_major_locator(MonthLocator())
    axes.xaxis.set_major_formatter(DateFormatter("%Y-%m"))


def forecast_svg(series: PriceSeries, result: ForecastResult, points: int = 90) -> str:
    """Історія цін, прогноз та інтервал у форматі SVG."""
    recent = series.tail(points)
    dates = result.dates.insert(0, recent.dates[-1])
    figure = Figure(figsize=(8.6, 3.6), layout="constrained")
    axes = figure.add_subplot()
    axes.plot(
        recent.dates,
        recent.close,
        color="#1f3a5f",
        linewidth=1.6,
        label="Ціна закриття",
    )
    axes.fill_between(
        dates,
        [recent.last_close, *result.lower],
        [recent.last_close, *result.upper],
        color="#d9822b",
        alpha=0.22,
        linewidth=0,
        label="Інтервал 80 %",
    )
    axes.plot(
        dates,
        [recent.last_close, *result.values],
        color="#d9822b",
        linewidth=2,
        label="Прогноз",
    )
    _draw_grid(axes)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="upper left", ncols=3)
    axes.margins(y=0.18)
    buffer = io.StringIO()
    figure.savefig(buffer, format="svg")
    svg = buffer.getvalue()
    return svg[svg.index("<svg") :]

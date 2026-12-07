"""Viser reward bars and term histories for the selected environment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional, Sequence

import numpy as np
import viser

COLORS = ("#52a9fa", "#78ce83", "#f2ab54", "#c99bf4", "#ea7888", "#62d4ce")


class RewardBarPanel:
    def __init__(self, gui, names: Sequence[str]):
        self.names = names
        self.samples: Deque = deque()
        self.handle = gui.add_html("")
        self.refresh()

    def append(self, timestamp: float, values: Dict[str, float]) -> None:
        self.samples.append((timestamp, values))
        while self.samples[0][0] < timestamp - 1.0:
            self.samples.popleft()

    def clear(self) -> None:
        self.samples.clear()

    def refresh(self) -> None:
        count = len(self.samples)
        means = [sum(row[name] for _, row in self.samples) / count if count else 0.0 for name in self.names]
        max_abs = max(map(abs, means)) or 1.0
        rows = []
        for name, value in zip(self.names, means):
            color = "#4caf50" if value >= 0 else "#f44336"
            rows.append(
                '<div style="display:grid;grid-template-columns:1fr auto;gap:2px 6px;margin:6px 0">'
                f'<span style="overflow-wrap:anywhere">{name}</span><code>{value:+.6f}</code>'
                '<div style="grid-column:span 2;background:#80808029;border-radius:3px;height:5px">'
                f'<div style="width:{abs(value) / max_abs:.1%};height:100%;background:{color}"></div></div></div>'
            )
        self.handle.content = '<b>Reward over the last second</b><br><small>Total and terms × 0.01</small>' + "".join(rows)


@dataclass
class Term:
    checkbox: viser.GuiInputHandle
    color: str
    history: Deque[float]
    plot: Optional[viser.GuiUplotHandle] = None


class ViserTermPlotter:
    def __init__(self, gui, names: Sequence[str], initially_selected: Sequence[str],
                 defer: Callable[[Callable[[], None]], None], history_length: int = 200):
        self.gui = gui
        self.history_length = history_length
        self.x = np.arange(1 - history_length, 1, dtype=np.float64)
        self.terms: Dict[str, Term] = {}
        self.available = set(names)
        self.query = ""
        with gui.add_folder("Select terms"):
            self.label = gui.add_markdown("Showing terms for environment #0")
            term_filter = gui.add_text("Filter", initial_value="")
            bulk = gui.add_button_group("Select", options=("All", "None"))

            @term_filter.on_update
            async def filter_terms(event):
                value = event.target.value
                defer(lambda: self.set_filter(value))

            @bulk.on_click
            async def select_bulk(event):
                selected = event.target.value == "All"
                defer(lambda: self.select_visible(selected))

            for index, name in enumerate(names):
                checkbox = gui.add_checkbox(name, initial_value=name in initially_selected)
                self.terms[name] = Term(checkbox, COLORS[index % len(COLORS)], deque(maxlen=history_length))

                @checkbox.on_update
                async def select_term(event):
                    if event.client is not None:
                        defer(self.sync)
        self.folder = gui.add_folder("Plots")
        self.sync()

    def set_filter(self, value: str) -> None:
        self.query = value.strip().lower()
        self.sync()

    def select_visible(self, selected: bool) -> None:
        for term in self.terms.values():
            if term.checkbox.visible:
                term.checkbox.value = selected
        self.sync()

    def set_available(self, names: Sequence[str]) -> None:
        self.available = set(names)
        self.sync()

    def sync(self) -> None:
        for name, term in self.terms.items():
            visible = name in self.available and self.query in name.lower()
            term.checkbox.visible = visible
            show = visible and term.checkbox.value
            if show and term.plot is None:
                with self.folder:
                    term.plot = self.gui.add_uplot(
                        data=self._data(term), title=name, aspect=2.0,
                        series=(viser.uplot.Series(label="Step"),
                                viser.uplot.Series(label=name, stroke=term.color, width=2)),
                        scales={"x": viser.uplot.Scale(time=False, auto=False, range=(1 - self.history_length, 0)),
                                "y": viser.uplot.Scale(auto=True)},
                    )
            elif not show and term.plot is not None:
                term.plot.remove()
                term.plot = None

    def _data(self, term: Term):
        y = np.fromiter(term.history, dtype=np.float64)
        return self.x[len(self.x) - len(y):], y

    def append(self, values: Dict[str, float]) -> None:
        for name, value in values.items():
            self.terms[name].history.append(value)

    def refresh(self) -> None:
        for term in self.terms.values():
            if term.plot is not None:
                term.plot.data = self._data(term)

    def clear(self, index: int) -> None:
        self.label.content = f"Showing terms for environment #{index}"
        for term in self.terms.values():
            term.history.clear()
        self.refresh()

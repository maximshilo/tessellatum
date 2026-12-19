"""The Analysis page of the sidebar: the page's facts, the page measured as the benchmark judges it, its issues, and
overlays to see them.

- **Page facts** (``core.page_facts``): how hard the page is to paint, from 1 to 10, with what makes it so; on paper,
  roughly how long it takes, a range of hours, and the paint it takes in all, and with mixed colors each paint's
  share. Worked out once a page off the GUI thread, and again at once from that when a page facts setting changes.
- **Measures**, on paper: the colors and regions, regions per cm², the smallest region and the narrowest one, the share
  of the page thinner than the brush (its corners' tips left out, as a painter fills those with the brush's point),
  the numbers written on leaders, cramped or smaller than the page's smallest size, and the regions with no number.
  They are ``core.measures.measure_page``'s, the benchmark's own functions (see ``benchmarks/bench_metrics.py``),
  measured in the background while this page is shown, once a page.
- **Issues**: the regions under each measure, largest first. Activate one (double-click, or Enter) to pick it on the
  canvas, centered, with the region inspector telling its measures.
- **Overlays**, off until asked for: the parts thinner than the brush, the small regions and the numbers on leaders,
  drawn in the canvas's diagnostics layer. Like every layer but the artwork, an export never sees them.
"""

from __future__ import annotations

from PySide6.QtCore import QT_TRANSLATE_NOOP, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from tessellatum.core import page_facts
from tessellatum.gui.i18n import number, term, translate

NARROW_PARTS, SMALL_REGIONS, LEADERS = "narrow", "small", "leaders"
OVERLAYS = (NARROW_PARTS, SMALL_REGIONS, LEADERS)
OVERLAY_LABELS = {
    NARROW_PARTS: QT_TRANSLATE_NOOP("analysis", "Parts thinner than the brush"),
    SMALL_REGIONS: QT_TRANSLATE_NOOP("analysis", "Small regions"),
    LEADERS: QT_TRANSLATE_NOOP("analysis", "Numbers on leader lines"),
}
ISSUES_LISTED = 500  # the regions listed under an issue, at most; its count says how many there are
REGION_ROLE = Qt.UserRole + 1


def _percent(fraction: float | None) -> str:
    return "–" if fraction is None else number(fraction * 100, 1) + "%"


def metric_rows(measures) -> list[tuple[str, str]]:
    """``measures`` (``core.measures.PageMeasures``) as the Analysis page lists them: (name, value) rows."""
    m = measures
    rows = [
        (translate("analysis", "Colors"), f"{m.colors}"),
        (translate("analysis", "Regions"), number(m.regions)),
        (translate("analysis", "Regions per cm²"), number(m.regions_per_cm2, 1)),
        (translate("analysis", "Smallest region"), translate("analysis", "{0:.1f} mm²").format(m.smallest_mm2)),
        (
            translate("analysis", "Narrowest region"),
            translate("analysis", "{0:.1f} mm across at most").format(m.narrowest_mm),
        ),
        (
            translate("analysis", "Thinner than the brush"),
            translate("analysis", "{0} of the page ({1:g} mm brush)").format(_percent(m.sliver_fraction), m.brush_mm),
        ),
        (translate("analysis", "Numbers on leaders"), number(m.leader_labels)),
        (translate("analysis", "Cramped numbers"), number(m.cramped_labels)),
        (
            translate("analysis", "Numbers under {0:g} pt").format(m.min_pt),
            _percent(m.small_label_fraction)
            + (
                ""
                if m.min_label_pt is None
                else " " + translate("analysis", "(smallest {0:.1f} pt)").format(m.min_label_pt)
            ),
        ),
        (
            translate("analysis", "Regions with no number"),
            translate("analysis", "{0:,} ({1} of the page)").format(
                m.unlabeled_regions, _percent(m.unlabeled_area_fraction)
            ),
        ),
    ]
    return rows


def facet_rows(facets, paint: bool = True) -> list[tuple[str, str, str]]:
    """``facets`` (``core.straight.Facets``), a page of straight edges' facts, as (name, value, tooltip) rows: its sides,
    and with ``paint`` (on paper, where tape is used) the masking tape along them."""
    rows = [(
        translate("analysis", "Straight sides"),
        translate("analysis", "{0:,} (the middle one {1:.1f} mm long)").format(facets.sides, facets.median_mm),
        translate("analysis", "The straight sides the page's boundaries make, and how long the middle one is on the "
                              "printed page: short ones are fiddly to mask with tape. Fewer regions (a lower "
                              "Difficulty, a larger Smallest region) make fewer, longer ones."),
    )]
    if paint:
        rows.append((
            translate("analysis", "Masking tape"),
            translate("analysis", "about {0:.1f} m").format(facets.tape_mm / 1000),
            translate("analysis", "Tape along every boundary once, as masking each facet to paint it would take, "
                                  "worked out on the printed page."),
        ))
    return rows


def glass_rows(glass, waste_pct: float) -> list[tuple[str, str, str]]:
    """``glass`` (``core.glass.GlassFacts``), a pattern of stained glass's facts, as (name, value, tooltip) rows: its pieces,
    the glass to buy and the lead."""
    return [
        (
            translate("analysis", "Pieces"),
            translate("analysis", "{0:,} in {1} glasses").format(glass.pieces, glass.glasses),
            translate("analysis", "The pieces to cut, and how many different glasses they are cut from: each is numbered "
                                  "by its place on the page, then its glass's letter."),
        ),
        (
            translate("analysis", "Glass to buy"),
            translate("analysis", "{0:,.0f} cm² ({1:,.0f} cm² of pieces and {2:g}% to spare)").format(
                glass.buy_cm2, glass.piece_cm2, waste_pct),
            translate("analysis", "The area of the pieces, and more for what the cuts leave; each glass's is beside "
                                  "its swatch in the legend. Set the allowance under Document > "
                                  "Advanced > Page facts."),
        ),
        (
            translate("analysis", "Lead"),
            translate("analysis", "about {0:.1f} m, the panel's edge too").format(glass.lead_mm / 1000),
            translate("analysis", "Lead came along every line once, and round the edge, worked out on the printed "
                                  "page."),
        ),
    ]


def yarn_rows(yarn, loop_mm: float, spare_pct: float) -> list[tuple[str, str, str]]:
    """``yarn`` (``core.yarn.YarnFacts``), a page for punch needle's facts, as (name, value, tooltip) rows: that it is worked
    from the back, and the yarn."""
    return [
        (
            translate("analysis", "Worked from"),
            translate("analysis", "the back: the printed pattern is mirrored"),
            translate("analysis", "A punch needle pushes the loops through from the back of the cloth, so the pattern is "
                                  "traced there reversed. The screen and the color guide show the front."),
        ),
        (
            translate("analysis", "Yarn"),
            translate("analysis", "about {0:,.0f} m in all ({1:,} loops {2:g} mm tall, {3:g}% to spare)").format(
                yarn.total_m, yarn.loops, loop_mm, spare_pct),
            translate("analysis", "The yarn each color's area takes, from the loops' height and how far apart they go; "
                                  "each color's is beside its swatch in the legend. Set the spacing and the spare under "
                                  "Document > Advanced > Page facts."),
        ),
    ]


def fact_rows(facts, paint: bool = True, glass: bool = False) -> list[tuple[str, str, str]]:
    """``facts`` (``core.page_facts.PageFacts``) as the Analysis page lists them: (name, value, tooltip) rows. Without
    ``paint`` (colored on a screen), the difficulty and the coloring time; for a pattern of ``glass`` or a page of yarn, the
    difficulty only (it has no paint to take or time to paint: see ``glass_rows`` and ``yarn_rows``)."""
    rows = [(
        translate("analysis", "Difficulty"),
        page_facts.difficulty_text(facts.difficulty, term),
        translate("analysis", "From 1 to 10, from the page's colors, how small its regions are on paper and how many "
                              "of its numbers are written beside their regions."),
    )]
    if glass:
        return rows
    settings_tip = translate("analysis", "Set what it is worked out from under Document > Advanced > Page facts.")
    hours = translate("analysis", "{0} (an estimate)").format(page_facts.hours_text(facts.hours, term))
    if not paint:
        rows.append((
            translate("analysis", "Coloring time"), hours,
            translate("analysis", "From a quick painter to a slow one, coloring each region with a brush, not a fill "
                                  "tool, from how many regions the page has.") + " " + settings_tip,
        ))
        return rows
    rows.append((
        translate("analysis", "Painting time"), hours,
        translate("analysis", "From a quick painter to a slow one, from the page on its sheet: its regions, the "
                              "length of their outlines and the area they paint, so a larger sheet takes longer. Fitted "
                              "to kit makers' stated hours.") + " " + settings_tip,
    ))
    rows.append((
        translate("analysis", "Paint"),
        translate("analysis", "{0} in all").format(page_facts.ml_text(facts.total_ml, term)),
        translate("analysis", "The paint the page's area takes in the coats set, with some to spare; each color's is "
                              "in the palette inspector.") + " " + settings_tip,
    ))
    if facts.paints:
        lines = [translate("analysis", "{name}: {amount}").format(name=name, amount=page_facts.ml_text(ml, term))
                 for name, ml in facts.paints]
        rows.append((
            translate("analysis", "Paints to have"),
            NEWLINE.join(lines),
            translate("analysis", "How much of each of your paints the page takes, as itself and in the colors mixed "
                                  "from it."),
        ))
    return rows


NEWLINE = chr(10)


def issue_groups(measures) -> list[tuple[str, str, list[int]]]:
    """The issues: (title, what it means, the region ids, largest first), each a measure's regions."""
    m = measures
    return [
        (
            translate("analysis", "Regions nowhere {0:g} mm wide").format(m.brush_mm),
            translate("analysis", "The brush can't fit in them anywhere."),
            m.narrow.tolist(),
        ),
        (
            translate("analysis", "Regions under {0:g} mm²").format(m.min_area_mm2),
            translate("analysis", "Smaller than a page of these settings keeps anywhere."),
            m.small.tolist(),
        ),
        (
            translate("analysis", "Regions with no number"),
            translate("analysis", "No number was written for them."),
            m.unlabeled.tolist(),
        ),
        (
            translate("analysis", "Cramped numbers"),
            translate("analysis", "Written where lines may run through them: no room was found."),
            m.cramped.tolist(),
        ),
        (
            translate("analysis", "Numbers under {0:g} pt").format(m.min_pt),
            translate("analysis", "Printed smaller than the page's smallest number."),
            m.small_numbers.tolist(),
        ),
        (
            translate("analysis", "Regions numbered on leader lines"),
            translate("analysis", "Too small for their number inside: it is written beside them."),
            m.on_leaders.tolist(),
        ),
        (
            translate("analysis", "Pieces that can't be cut"),
            translate("analysis", "A piece of glass with an inside curve deeper than it is wide, or a hole: it can't be cut "
                                  "from a sheet as it is. A merge or a recolor made it; cut it in two with a Split."),
            m.uncuttable.tolist(),
        ),
    ]


class AnalysisPanel(QWidget):
    """The Analysis page (see the module's docstring)."""

    region_activated = Signal(int)  # an issue's region, to pick and center
    issue_chosen = Signal(object)  # the region ids of the issue chosen (or of the region's issue), to highlight; None
    overlays_changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("analysisPanel")
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setProperty("role", "secondary")
        self.facts_box = QWidget()
        self.facts_box.setObjectName("pageFacts")
        self.facts_layout = QFormLayout(self.facts_box)
        self.facts_layout.setContentsMargins(0, 0, 0, 0)
        self.facts_layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.facts_note = QLabel(translate("analysis", "Colored on a screen: no paint is worked out."))
        self.facts_note.setWordWrap(True)
        self.facts_note.setProperty("role", "secondary")
        self.facts_heading = self._heading(translate("analysis", "Page facts"))
        self.metrics = QWidget()
        self.metrics_layout = QFormLayout(self.metrics)
        self.metrics_layout.setContentsMargins(0, 0, 0, 0)
        self.metrics_layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.issues = QTreeWidget()
        self.issues.setObjectName("issueList")
        self.issues.setHeaderHidden(True)
        self.issues.setAccessibleName(translate("analysis", "Issues"))
        self.issues.setMinimumHeight(180)
        self.overlay_checks: dict[str, QCheckBox] = {}
        overlays = QWidget()
        overlays_layout = QVBoxLayout(overlays)
        overlays_layout.setContentsMargins(0, 0, 0, 0)
        for key in OVERLAYS:
            check = QCheckBox(translate("analysis", OVERLAY_LABELS[key]))
            check.setToolTip(translate("analysis", "Shown on the canvas only: an export never includes it"))
            check.toggled.connect(lambda _on: self.overlays_changed.emit())
            self.overlay_checks[key] = check
            overlays_layout.addWidget(check)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.addWidget(self.facts_heading)
        layout.addWidget(self.facts_box)
        layout.addWidget(self.facts_note)
        layout.addWidget(self.status)
        layout.addWidget(self._heading(translate("analysis", "Measures")))
        layout.addWidget(self.metrics)
        layout.addWidget(self._heading(translate("analysis", "Show on the canvas")))
        layout.addWidget(overlays)
        layout.addWidget(self._heading(translate("analysis", "Issues")))
        layout.addWidget(self.issues, 1)
        self.issues.itemActivated.connect(self._activated)
        self.issues.currentItemChanged.connect(self._on_current)
        self._measures = None
        self._facts = None
        self.show_measures(None)
        self.show_facts(None)

    @staticmethod
    def _heading(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("detailTitle")
        return label

    def measures(self):
        return self._measures

    def facts(self):
        return self._facts

    def show_facts(self, facts, paint: bool = True, facets=None, glass=None, waste_pct: float = 0.0, yarn=None,
                   loop_mm: float = 0.0, spare_pct: float = 0.0) -> None:
        """Show ``facts`` (``core.page_facts.PageFacts``), the painting time and paint only with ``paint`` (on paper);
        None hides them, until a page is measured. A page of straight edges adds its ``facets``
        (``core.straight.Facets``); a pattern of stained glass, its ``glass`` facts (``core.glass.GlassFacts``, with its
        ``waste_pct``) or a page for punch needle its ``yarn`` (``core.yarn.YarnFacts``, of ``loop_mm`` loops with ``spare_pct``
        to spare) in place of the painting time and the paint."""
        self._facts = facts
        while self.facts_layout.rowCount():
            self.facts_layout.removeRow(0)
        shown = facts is not None
        for widget in (self.facts_heading, self.facts_box):
            widget.setVisible(shown)
        self.facts_note.setVisible(shown and not paint and glass is None and yarn is None)
        if not shown:
            return
        pieces = glass is not None or yarn is not None
        rows = fact_rows(facts, paint, pieces) + ([] if glass is None else glass_rows(glass, waste_pct))
        rows += [] if yarn is None else yarn_rows(yarn, loop_mm, spare_pct)
        for name, value, tip in rows + ([] if facets is None else facet_rows(facets, paint and not pieces)):
            text = QLabel(value)
            text.setWordWrap(True)
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            text.setToolTip(tip)
            text.setAccessibleName(translate("analysis", "{name}: {value}").format(name=name, value=value))
            text.setAccessibleDescription(tip)
            self.facts_layout.addRow(name, text)

    def overlays(self) -> set[str]:
        """The overlays asked for."""
        return {key for key, check in self.overlay_checks.items() if check.isChecked()}

    def set_measuring(self) -> None:
        self.status.setText(translate("analysis", "Measuring the page…"))
        self.status.show()

    def show_measures(self, measures, empty: str | None = None) -> None:
        """Show ``measures`` (``core.measures.PageMeasures``), or ``empty`` with none (by default, that a preview is
        to be made)."""
        if empty is None:
            empty = translate("analysis", "Generate a preview to analyze it here.")
        self._measures = measures
        while self.metrics_layout.rowCount():
            self.metrics_layout.removeRow(0)
        self.issues.clear()
        if measures is None:
            self.status.setText(empty)
            self.status.show()
            return
        self.status.hide()
        for name, value in metric_rows(measures):
            text = QLabel(value)
            text.setWordWrap(True)
            text.setAccessibleName(translate("analysis", "{name}: {value}").format(name=name, value=value))
            self.metrics_layout.addRow(name, text)
        for title, meaning, regions in issue_groups(measures):
            group = QTreeWidgetItem([f"{title}: {number(len(regions))}"])
            group.setToolTip(0, meaning)
            group.setFlags(group.flags() & ~Qt.ItemIsSelectable if not regions else group.flags())
            for region in regions[:ISSUES_LISTED]:
                child = QTreeWidgetItem([translate("analysis", "Region {region}").format(region=region)])
                child.setData(0, REGION_ROLE, int(region))
                group.addChild(child)
            if len(regions) > ISSUES_LISTED:
                hidden = len(regions) - ISSUES_LISTED
                more = QTreeWidgetItem([translate("analysis", "… and {0:,} more").format(hidden)])
                more.setFlags(Qt.ItemIsEnabled)
                group.addChild(more)
            self.issues.addTopLevelItem(group)

    def chosen_issue(self) -> list[int] | None:
        """The region ids of the issue chosen, or of the issue the region chosen is under; None."""
        item = self.issues.currentItem()
        if item is None or self._measures is None:
            return None
        group = item if item.parent() is None else item.parent()
        return issue_groups(self._measures)[self.issues.indexOfTopLevelItem(group)][2]

    def _on_current(self, current, _previous) -> None:
        self.issue_chosen.emit(self.chosen_issue())
        if current is not None:
            self._activated(current, 0)

    def _activated(self, item: QTreeWidgetItem, _column: int) -> None:
        region = item.data(0, REGION_ROLE)
        if region is not None:
            self.region_activated.emit(int(region))

"""T5a — dimension-label rendering per docs/DIMENSION_LABELS.md.

Row-dim labels resolve via `table.labels[dim.name]` (post-construction
override) falling back to `Dimension.label`, and render in the corner
cell of all three built-in renderers. Unlabeled tables keep a blank
corner — their previous output, unchanged.
"""

from __future__ import annotations

import pathlib

import pytest

import proctab as pt


@pytest.fixture
def labeled_freq(pandas_sample):
    return pt.freq(pandas_sample, "region",
                   label={"region": "Sales Region"})


# === Resolution rules (text renderer as the probe) =========================


class TestResolution:
    def test_label_kwarg_renders(self, labeled_freq):
        text = labeled_freq.to_text()
        assert "Sales Region" in text
        # Corner sits on the innermost (here: only) header line.
        assert text.splitlines()[0].startswith("Sales Region")

    def test_table_labels_overrides_dim_label(self, labeled_freq):
        labeled_freq.labels["region"] = "Override Region"
        text = labeled_freq.to_text()
        assert "Override Region" in text
        assert "Sales Region" not in text

    def test_table_labels_alone_suffices(self, pandas_sample):
        table = pt.freq(pandas_sample, "region")
        table.labels["region"] = "Sales Region"
        assert "Sales Region" in table.to_text()

    def test_unlabeled_corner_stays_blank(self, pandas_sample):
        table = pt.freq(pandas_sample, "region")
        header_line = table.to_text().splitlines()[0]
        # Blank gutter — the dim NAME is never shown uninvited.
        assert header_line.startswith(" ")
        assert "region" not in header_line

    def test_partial_labeling_includes_every_dim(self, pandas_sample):
        table = pt.tabulate(
            pandas_sample, rows=["region", "product"],
            values={"revenue": "sum"},
            label={"region": "Sales Region"},
        )
        assert "Sales Region / product" in table.to_text()


# === HTML corner ===========================================================


class TestHtmlCorner:
    def test_labeled_corner_is_scoped_header(self, labeled_freq):
        # Fragment mode may add an inline style= after the class, so
        # match the stable prefix and the cell text separately.
        html = pt.render_html(labeled_freq)
        assert '<th scope="col" class="proctab-corner"' in html
        assert ">Sales Region</th>" in html
        assert "aria-hidden" not in html

    def test_unlabeled_corner_unchanged(self, pandas_sample):
        html = pt.render_html(pt.freq(pandas_sample, "region"))
        assert 'class="proctab-corner" aria-hidden="true"' in html

    def test_corner_text_is_escaped(self, pandas_sample):
        table = pt.freq(pandas_sample, "region",
                        label={"region": "<Sales & Region>"})
        html = pt.render_html(table)
        assert "&lt;Sales &amp; Region&gt;" in html
        assert "<Sales & Region>" not in html


# === Excel corner ==========================================================


class TestExcelCorner:
    def _load(self, table, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        path = tmp_path / "corner.xlsx"
        pt.render_excel(table, path)
        return openpyxl.load_workbook(path).active

    def test_labeled_corner_written(
        self, labeled_freq, tmp_path: pathlib.Path
    ):
        # No title → header_start is row 1; one-way freq has H == 1,
        # so the bottom corner cell is A1.
        ws = self._load(labeled_freq, tmp_path)
        assert ws["A1"].value == "Sales Region"

    def test_unlabeled_corner_stays_blank(
        self, pandas_sample, tmp_path: pathlib.Path
    ):
        ws = self._load(pt.freq(pandas_sample, "region"), tmp_path)
        assert ws["A1"].value is None

    def test_corner_goes_through_formula_hardening(
        self, pandas_sample, tmp_path: pathlib.Path
    ):
        table = pt.freq(pandas_sample, "region",
                        label={"region": "=SUM(A1:A9)"})
        ws = self._load(table, tmp_path)
        assert ws["A1"].value == "=SUM(A1:A9)"
        assert ws["A1"].data_type != "f"

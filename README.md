# proctab

Executive-ready frequency tables and crosstabs from pandas and Polars data.

> **Release status:** proctab is preparing its first public alpha release. The
> implemented v0.1 surface is usable and extensively tested, but the API may
> still change before a stable 1.0 release.

`proctab` turns business data into structured tables with counts, percentages,
summary statistics, subtotals, and grand totals. Results are represented by a
`Table` object that can render to plain text, HTML, or Excel and export to a
long-format pandas or Polars DataFrame.

## Installation

Install the core package:

```bash
python -m pip install proctab
```

Excel export uses the optional `openpyxl` dependency:

```bash
python -m pip install "proctab[excel]"
```

Bring either pandas or Polars as the DataFrame backend used by your project.

## Quick start

```python
import pandas as pd
import proctab as pt

df = pd.DataFrame(
    {
        "region": ["West", "West", "East", "East"],
        "product": ["A", "B", "A", "B"],
        "revenue": [120.0, 80.0, 100.0, 70.0],
    }
)
```

Create a one-way frequency table:

```python
region_frequency = pt.freq(df, "region")
print(region_frequency.to_text())
```

Create a two-way crosstab with counts, row percentages, column percentages,
and total percentages:

```python
region_by_product = pt.freq(df, "region", "product")
```

Summarize numeric values:

```python
revenue_table = pt.tabulate(
    df,
    rows="region",
    cols="product",
    values={"revenue": ["sum", "mean"]},
)
```

Render or export any result:

```python
html = revenue_table.to_html()
revenue_table.to_excel("revenue.xlsx")
pandas_long = revenue_table.to_pandas()
```

The same `freq()` and `tabulate()` calls accept eager Polars DataFrames.

## v0.1 feature set

- One- and two-way frequency tables with counts, percentages, cumulative
  statistics, and marginal totals.
- Summary tables with one or two row dimensions, up to one column dimension,
  multiple metrics, and `sum`, `mean`, `count`, `min`, `max`, and `median`.
- Row subtotals and grand totals computed from source records, including for
  non-additive statistics.
- Explicit category ordering, unobserved levels, and missing-category control.
- pandas and Polars inputs through Narwhals.
- Plain-text, standalone/embeddable HTML, and Excel rendering.
- Long-format pandas and Polars export preserving values, missing reasons,
  row/column roles, and leaf identifiers.

Weighted statistics and statistical tests are intentionally reserved for a
later release and currently raise `NotImplementedError` when requested.

## Documentation

The design and API contracts are documented in:

- [`docs/FREQ_API.md`](docs/FREQ_API.md) — `freq()` behavior.
- [`docs/TABULATE_API.md`](docs/TABULATE_API.md) — `tabulate()` behavior.
- [`docs/TABLE_MODEL.md`](docs/TABLE_MODEL.md) — the structured `Table` model.
- [`docs/HTML_RENDERER.md`](docs/HTML_RENDERER.md) — HTML output.
- [`docs/EXCEL_RENDERER.md`](docs/EXCEL_RENDERER.md) — Excel output.
- [`ROADMAP.md`](ROADMAP.md) — shipped and planned work.

## Development

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

The test suite exercises pandas and Polars behavior, renderers, exports, and
edge cases on Python 3.10 through 3.14 in CI.

## License

MIT — see [`LICENSE`](LICENSE).

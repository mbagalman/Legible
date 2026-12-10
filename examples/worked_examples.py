"""Run from the repository root: python -X utf8 examples/worked_examples.py.

Writes text, HTML, Excel, and long-format CSV results to build/worked-examples.
Requires pandas and the proctab excel extra; see docs/WORKED_EXAMPLES.md.
"""

from pathlib import Path

import pandas as pd

import proctab as pt


def main() -> None:
    output = Path("build/worked-examples")
    output.mkdir(parents=True, exist_ok=True)

    # Each row is one response. Counts are records, not a numeric value column.
    responses = pd.DataFrame(
        {
            "region": ["West", "West", "West", "West", "East", "East"],
            "answer": ["Yes", "Yes", "Yes", "No", "Yes", "No"],
        }
    )
    answers = pt.freq(responses, "answer", levels={"answer": ["Yes", "No"]})
    by_region = pt.freq(
        responses,
        "region",
        "answer",
        levels={"region": ["West", "East"], "answer": ["Yes", "No"]},
    )
    answers.meta["title"] = "Survey answers"
    by_region.meta["title"] = "Survey answers by region"

    # Unequal group sizes make the source-based mean visible in the totals.
    sales = pd.DataFrame(
        {
            "region": ["West", "West", "West", "East", "East", "East"],
            "product": ["A", "A", "B", "A", "B", "B"],
            "revenue": [120.0, 180.0, 90.0, 200.0, 60.0, 150.0],
        }
    )
    revenue = pt.tabulate(
        sales,
        rows=["region", "product"],
        values={"revenue": ["sum", "mean", "count"]},
        subtotals="region",
        levels={"region": ["West", "East"], "product": ["A", "B"]},
    )
    revenue.meta["title"] = "Revenue by region and product"
    revenue.meta["source"] = "Six illustrative sales records; revenue in USD."

    for name, table in (
        ("answers", answers),
        ("answers_by_region", by_region),
        ("revenue", revenue),
    ):
        rendered = table.to_text()
        print(f"\n{name}\n{rendered}")
        (output / f"{name}.txt").write_text(rendered + "\n", encoding="utf-8")
        table.to_html(output / f"{name}.html")
        table.to_excel(output / f"{name}.xlsx", sheet="Results")
        table.to_pandas().to_csv(output / f"{name}.csv", index=False)

    print(f"\nSaved results to {output.resolve()}")


if __name__ == "__main__":
    main()

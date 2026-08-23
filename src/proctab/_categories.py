"""Shared category-resolution helpers used by `freq()` and `tabulate()`.

The same logic — resolve a grouping column's ordered category list from
a wrapped DataFrame, honoring observed/levels/dropna policies — is
needed by both `freq.aggregate_counts()` and `tabulate.aggregate_data_cells()`.
Extracted here so the implementations stay in sync.

Internal — not part of the public API.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from numbers import Real
from types import ModuleType
from typing import Any

import narwhals.stable.v1 as nw

from proctab.model import Category


# Lazy pandas reference for pd.NA / pd.NaT singleton checks. Pandas is a
# dev dep, not a runtime dep, but if a caller is using a pandas-flavored
# DataFrame they have pandas installed by definition.
_pd: ModuleType | None
try:
    import pandas

    _pd = pandas
except ImportError:  # pragma: no cover - pandas absent
    _pd = None


def _is_nan_value(value: Any) -> bool:
    """Return True for NaN scalars, excluding bools.

    Covers real-number NaNs and ``Decimal("NaN")`` / ``Decimal("sNaN")``.
    Decimal is not registered as ``numbers.Real``, but pandas treats a
    Decimal NaN as missing — without this branch such a grouping value
    becomes a phantom empty category whose records route to the null
    group and can't be matched back.
    """
    if isinstance(value, Decimal):
        return value.is_nan()
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isnan(value)
    )


def is_null(value: Any) -> bool:
    """Cross-engine null check.

    Recognizes every null form a narwhals-wrapped iter_rows can surface:

    - Python ``None`` (polars exposes nulls this way at the boundary)
    - float NaN (pandas exposes object-column nulls this way; also numpy.nan)
    - ``Decimal("NaN")`` (pandas treats it as missing in object columns)
    - pandas ``pd.NA`` singleton (nullable dtypes: Int64, Float64, string,
      BooleanDtype, etc.)
    - pandas ``pd.NaT`` singleton (datetime / timedelta nulls)

    Identity checks against the pandas singletons avoid the
    array-broadcasting hazard of ``pd.isna()`` on non-scalar inputs.
    """
    if value is None:
        return True
    if _is_nan_value(value):
        return True
    if _pd is not None and (value is _pd.NA or value is _pd.NaT):
        return True
    return False


def normalize(value: Any) -> Any:
    """Normalize all null forms (NaN, None) to None for consistent dict lookup."""
    return None if is_null(value) else value


_SIGNALING_NAN_MESSAGE = """\
Column {key!r} contains Decimal('sNaN') at row position {position}. A \
signaling NaN raises on any comparison, so pandas cannot group or \
aggregate the column. Replace it with Decimal('NaN') or None first, e.g.:

    df[{key!r}] = df[{key!r}].map(
        lambda v: None if isinstance(v, Decimal) and v.is_snan() else v
    )

Quiet Decimal('NaN') needs no change — it already counts as missing."""


def _find_signaling_nan(
    nw_df: nw.DataFrame, columns: Sequence[str],
) -> tuple[str, int] | None:
    """Locate the first ``Decimal("sNaN")`` among `columns`.

    Returns ``(column_name, row_position)``, or None if there is none.
    Only ever called after an operation has already failed, so the scan
    costs nothing on the happy path.

    Numeric columns are skipped: a Python ``Decimal`` object cannot
    survive in one, and skipping them keeps the error path cheap on wide
    numeric frames — where the exception being diagnosed is most likely
    unrelated to signaling NaN anyway. Only ``is_numeric()`` is used for
    the test; ``is_temporal()`` / ``is_boolean()`` do not exist on the
    narwhals floor pinned in pyproject.toml.
    """
    for key in columns:
        if key not in nw_df.columns:
            continue
        dtype = nw_df.schema.get(key)
        if dtype is not None and dtype.is_numeric():
            continue
        for position, value in enumerate(nw_df[key].to_list()):
            if isinstance(value, Decimal) and value.is_snan():
                return key, position
    return None


@contextmanager
def reject_signaling_nan(
    nw_df: nw.DataFrame, columns: Sequence[str],
) -> Iterator[None]:
    """Translate a signaling-NaN blowup into an actionable error.

    A signaling NaN raises the moment it is touched, so pandas fails on
    one from several different places — ``isna()`` (which compares
    ``val != val``) raises ``decimal.InvalidOperation`` from ``groupby``,
    ``factorize``, and our own null checks, while ``unique()`` raises
    ``TypeError`` out of the hashtable. Neither names a column, a row, or
    a remedy. Catch both, locate the value, and say what to do about it.

    The exception is only rewritten when a signaling NaN is actually
    found in `columns`; anything else — including every unrelated
    ``TypeError`` — propagates untouched.

    proctab does not silently coerce a signaling NaN to missing: that
    would defeat the one thing the value exists to do. Quiet
    ``Decimal("NaN")`` is unaffected and still counts as missing.
    """
    try:
        yield
    except (InvalidOperation, TypeError) as exc:
        found = _find_signaling_nan(nw_df, columns)
        if found is None:
            raise
        key, position = found
        raise ValueError(
            _SIGNALING_NAN_MESSAGE.format(key=key, position=position)
        ) from exc


def column_has_nulls(nw_df: nw.DataFrame, key: str) -> bool:
    """Engine-agnostic null check across the entire column.

    Vectorized: this runs over the full column, and materializing it as
    Python scalars costs ~300x more on million-row frames. ``is_null()``
    alone is not enough — polars treats a float NaN as a value rather
    than a null, so float columns also need an ``is_nan()`` pass to stay
    consistent with ``is_null()`` above.

    On a pandas column holding a signaling ``Decimal("sNaN")`` this
    raises ``decimal.InvalidOperation``, since pandas' ``isna()``
    compares ``val != val``. That is deliberate: such a column cannot be
    grouped by pandas at all, and the public entry points wrap this in
    `reject_signaling_nan()` to report it usefully.
    """
    series = nw_df[key]
    if bool(series.is_null().any()):
        return True
    if nw_df.schema.get(key) in (nw.Float32, nw.Float64):
        return bool(series.is_nan().any())
    return False


def column_needs_nan_predicate(nw_df: nw.DataFrame, key: str) -> bool:
    """Return True when filtering must explicitly match floating NaN.

    Narwhals' ``is_null()`` follows backend semantics. In polars, NaN is
    not null, so total-section filters that keep the Missing category need
    an additional ``is_nan()`` predicate. The predicate is gated on the
    column schema, not the values: only Float32/Float64 columns can carry
    a float NaN and support ``is_nan()`` — narwhals raises on other
    dtypes, e.g. an Object column holding ``Decimal("NaN")``. Non-float
    columns whose null-like values (``Decimal("NaN")``, ``None``) count
    as NaN under ``_is_nan_value`` are already covered by ``is_null()``.
    """
    if nw_df.schema.get(key) not in (nw.Float32, nw.Float64):
        return False
    return bool(nw_df[key].is_nan().any())


def resolve_categories(
    nw_df: nw.DataFrame,
    key: str,
    *,
    observed: bool,
    dropna: bool,
    levels: Mapping[str, Sequence[Any]] | None,
) -> tuple[Category, ...]:
    """Build the ordered category list for one grouping key.

    Priority: ``levels[key]`` if provided (user-supplied exact order),
    else sorted observed unique values. In both cases, a
    ``Category(None, label="Missing")`` is appended (last) when the
    column has nulls and ``dropna=False`` — unless the user has already
    included ``None`` in their ``levels=`` list, in which case their
    ``Category(None)`` is used as-is (no label override).

    Raises ``ValueError`` when ``observed=False`` and no ``levels[key]``
    is provided (Categorical/Enum dtype detection is planned for v0.2).
    """
    if levels and key in levels:
        levels_seq = list(levels[key])
        # Normalize null-like inputs (np.nan, pd.NA, pd.NaT) to None
        # so a user-supplied null routes data correctly — without
        # normalization, the resulting Category(np.nan) would never
        # match a null source row (which the engine surfaces as None).
        normalized = [normalize(v) for v in levels_seq]
        cats = [Category(v) for v in normalized]
        if (
            not dropna
            and None not in normalized
            and column_has_nulls(nw_df, key)
        ):
            cats.append(Category(None, label="Missing"))
        return tuple(cats)

    if not observed:
        raise ValueError(
            f"observed=False on column {key!r} requires explicit "
            f"levels= to specify the domain; Categorical/Enum dtype "
            f"detection is planned for v0.2."
        )

    unique_values = nw_df[key].unique().to_list()

    non_nulls: list[Any] = []
    has_nulls = False
    for v in unique_values:
        if is_null(v):
            has_nulls = True
        else:
            non_nulls.append(v)

    try:
        non_nulls.sort()
    except TypeError:
        # Mixed types in the column — fall back to observed order
        pass

    cats = [Category(v) for v in non_nulls]
    if has_nulls and not dropna:
        cats.append(Category(None, label="Missing"))
    return tuple(cats)

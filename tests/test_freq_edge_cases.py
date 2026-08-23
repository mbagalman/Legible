"""F8 — Edge-case integration tests through the public pt.freq() API.

Belt-and-braces coverage. Some scenarios are tested at lower layers
(F2 parser, F4a aggregation, F3 engine adapter); F8 verifies they
behave correctly all the way through the full pipeline and that
the resulting Table validates and renders.

Out of scope here — already covered exhaustively at the engine layer:
LazyFrame / Series rejection (test_engine.py); freq() inherits those
checks via wrap() automatically.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

import numpy as np
import pytest

import proctab as pt
from proctab.model import MissingReason


# === Empty DataFrame =======================================================


class TestEmptyDataFrame:
    @pytest.fixture(params=["pandas", "polars"])
    def empty_df(self, request):
        if request.param == "pandas":
            pd = pytest.importorskip("pandas")
            return pd.DataFrame({"region": pd.Series([], dtype="object")})
        pl = pytest.importorskip("polars")
        return pl.DataFrame(schema={"region": pl.String})

    def test_one_way_empty_yields_zero_row_leaves(self, empty_df):
        table = pt.freq(empty_df, "region")
        assert len(table.row_axis.leaves()) == 0

    def test_one_way_empty_keeps_stat_leaves(self, empty_df):
        # Col axis has the stat dim regardless of row data.
        table = pt.freq(empty_df, "region")
        assert len(table.col_axis.leaves()) == 4

    def test_one_way_empty_body_shape(self, empty_df):
        table = pt.freq(empty_df, "region")
        assert table.body.shape == (0, 4)

    def test_one_way_empty_axes_validate(self, empty_df):
        table = pt.freq(empty_df, "region")
        table.row_axis.validate()
        table.col_axis.validate()

    def test_one_way_empty_renders_to_text(self, empty_df):
        # No body rows, but headers still emit. Should not raise.
        text = pt.freq(empty_df, "region").to_text()
        assert "N" in text


# === Null handling end-to-end ==============================================


class TestNullHandlingPublic:
    @pytest.fixture(params=["pandas", "polars"])
    def df_partial_nulls(self, request):
        data = {"region": ["West", "West", None, "East"]}
        if request.param == "pandas":
            pd = pytest.importorskip("pandas")
            return pd.DataFrame(data)
        pl = pytest.importorskip("polars")
        return pl.DataFrame(data)

    def test_dropna_false_appends_missing(self, df_partial_nulls):
        table = pt.freq(df_partial_nulls, "region")
        leaves = table.row_axis.leaves()
        # Alphabetical East, West, then Missing, then Total
        data_leaves = [leaf for leaf in leaves if leaf.role == "data"]
        assert [leaf.path[0].value for leaf in data_leaves] == ["East", "West", None]
        # Last data leaf is the synthetic Missing
        assert data_leaves[-1].path[0].label == "Missing"
        # N values: East=1, West=2, Missing=1, Total=4
        np.testing.assert_array_equal(table.body[:, 0], [1, 2, 1, 4])

    def test_dropna_true_drops_nulls(self, df_partial_nulls):
        table = pt.freq(df_partial_nulls, "region", dropna=True)
        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        values = [leaf.path[0].value for leaf in data_leaves]
        assert None not in values
        # 3 records remain: East=1, West=2, Total=3
        np.testing.assert_array_equal(table.body[:, 0], [1, 2, 3])

    @pytest.fixture(params=["pandas", "polars"])
    def df_all_null(self, request):
        if request.param == "pandas":
            pd = pytest.importorskip("pandas")
            return pd.DataFrame({"region": pd.Series([None, None, None], dtype="object")})
        pl = pytest.importorskip("polars")
        return pl.DataFrame({"region": pl.Series([None, None, None], dtype=pl.String)})

    def test_all_null_dropna_false_yields_missing_only(self, df_all_null):
        table = pt.freq(df_all_null, "region")
        # Only the Missing category + Total
        leaves = table.row_axis.leaves()
        assert len(leaves) == 2
        # All 3 records counted under Missing
        np.testing.assert_array_equal(table.body[:, 0], [3, 3])

    def test_all_null_dropna_true_yields_empty(self, df_all_null):
        table = pt.freq(df_all_null, "region", dropna=True)
        assert len(table.row_axis.leaves()) == 0
        assert table.body.shape == (0, 4)


# === observed=False through the public API =================================


class TestObservedFalsePublic:
    def test_with_levels_includes_unobserved_categories(self, sample_df):
        # sample_df has region={East, South, West}; add "North" via levels=
        table = pt.freq(
            sample_df, "region", observed=False,
            levels={"region": ["West", "East", "South", "North"]},
        )
        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        assert [leaf.path[0].value for leaf in data_leaves] == \
            ["West", "East", "South", "North"]

    def test_unobserved_row_has_empty_n_and_pct_cells(self, sample_df):
        table = pt.freq(
            sample_df, "region", observed=False,
            levels={"region": ["West", "East", "South", "North"]},
        )
        # North is row 3. N (col 0) = 0 → EMPTY; Pct (col 1) numer=0 → EMPTY
        assert table.body[3, 0] == 0
        assert table.missing[3, 0] == MissingReason.EMPTY
        assert table.missing[3, 1] == MissingReason.EMPTY

    def test_observed_false_without_levels_raises(self, sample_df):
        with pytest.raises(ValueError, match="observed=False"):
            pt.freq(sample_df, "region", observed=False)


# === levels= behavior ======================================================


class TestLevelsBehaviorPublic:
    def test_subset_filters_to_listed_categories(self, sample_df):
        table = pt.freq(sample_df, "region", levels={"region": ["East"]})
        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        assert len(data_leaves) == 1
        assert data_leaves[0].path[0].value == "East"
        # sample_df has 2 East rows
        assert table.body[0, 0] == 2

    def test_extra_unobserved_category_yields_zero_count(self, sample_df):
        table = pt.freq(
            sample_df, "region",
            levels={"region": ["West", "East", "Mars"]},
        )
        # Mars row: count=0, EMPTY
        assert table.body[2, 0] == 0
        assert table.missing[2, 0] == MissingReason.EMPTY

    def test_levels_preserves_user_order(self, sample_df):
        table = pt.freq(
            sample_df, "region",
            levels={"region": ["South", "West", "East"]},
        )
        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        # User order preserved (not alphabetical)
        assert [leaf.path[0].value for leaf in data_leaves] == \
            ["South", "West", "East"]


class TestInternalAliasColumnNames:
    def test_grouping_column_named_internal_count_alias_works(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"__n__": ["a", "b", "a"]})

        table = pt.freq(df, "__n__")

        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        assert [leaf.path[0].value for leaf in data_leaves] == ["a", "b"]
        np.testing.assert_array_equal(table.body[:, 0], [2, 1, 3])


# === Exotic column types ===================================================


class TestExoticColumnTypes:
    def test_numeric_grouping_column(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"year": [2020, 2020, 2021, 2022, 2021]})
        table = pt.freq(df, "year")
        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        assert [leaf.path[0].value for leaf in data_leaves] == [2020, 2021, 2022]
        # Counts: 2020=2, 2021=2, 2022=1, Total=5
        np.testing.assert_array_equal(table.body[:, 0], [2, 2, 1, 5])

    def test_boolean_grouping_column(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"flag": [True, False, True, True]})
        table = pt.freq(df, "flag")
        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        # Sorted: False (0), True (1)
        assert [leaf.path[0].value for leaf in data_leaves] == [False, True]
        np.testing.assert_array_equal(table.body[:, 0], [1, 3, 4])


# === Single-row + extra-column edge cases =================================


class TestMinimalAndIgnoredColumns:
    def test_single_row_dataframe_works(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"region": ["West"]})
        table = pt.freq(df, "region")
        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        assert len(data_leaves) == 1
        assert table.body[0, 0] == 1  # N
        assert table.body[0, 1] == 100.0  # Pct
        # Total row
        assert table.body[1, 0] == 1
        assert table.body[1, 1] == 100.0

    def test_extra_columns_ignored(self, sample_df):
        # sample_df has region, product, revenue, units. freq(df, "region")
        # must produce the same counts as if only region existed.
        table = pt.freq(sample_df, "region")
        # 3 data categories + Total
        assert len(table.row_axis.leaves()) == 4
        # Counts: East=2, South=3, West=2, Total=7
        np.testing.assert_array_equal(table.body[:, 0], [2, 3, 2, 7])


# === Two-way edges =========================================================


class TestTwoWayEdges:
    def test_two_way_one_dim_has_single_value(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({
            "region": ["W", "W", "E", "E"],
            "product": ["A", "A", "A", "A"],  # only one value
        })
        table = pt.freq(df, "region", "product")
        # 1 product cat + Total col = 2 col groups × 4 stats = 8 col leaves
        # 2 regions + Total row = 3 row leaves
        assert table.body.shape == (3, 8)
        # Validates
        table.row_axis.validate()
        table.col_axis.validate()

    def test_two_way_with_dropna_drops_null_rows(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({
            "region": ["W", "W", None, "E"],
            "product": ["A", "B", "A", "B"],
        })
        # dropna=True drops the null-region row; 3 records remain
        table = pt.freq(df, "region", "product", dropna=True)
        data_row_leaves = [leaf for leaf in table.row_axis.leaves()
                           if leaf.role == "data"]
        cats = [leaf.path[0].value for leaf in data_row_leaves]
        assert None not in cats
        assert set(cats) == {"E", "W"}

    def test_two_way_empty_yields_empty_axes(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({
            "region": pd.Series([], dtype="object"),
            "product": pd.Series([], dtype="object"),
        })
        table = pt.freq(df, "region", "product")
        assert len(table.row_axis.leaves()) == 0
        assert len(table.col_axis.leaves()) == 0
        assert table.body.shape == (0, 0)


# === CR-02 regression: null-like values in levels= =========================


class TestNullInLevels:
    """CR-02: when a user puts `np.nan` or `pd.NA` in `levels=`, it
    should collapse to the same Missing bucket as actual nulls in the
    data. Without normalization, the resulting `Category(np.nan)` never
    matches null rows (which the engine surfaces as `None`), so the
    "Missing" slot ends up with a 0/EMPTY count even though the data
    has nulls.
    """

    @pytest.fixture
    def df_with_nulls(self):
        pd = pytest.importorskip("pandas")
        return pd.DataFrame({
            "region": ["W", "E", None, "W", None, "E", None],
        })

    def test_np_nan_in_levels_routes_null_rows(self, df_with_nulls):
        # 3 None values in the data — np.nan in levels should grab them.
        table = pt.freq(
            df_with_nulls, "region",
            observed=False, levels={"region": [np.nan, "W", "E"]},
        )
        df = table.to_pandas()
        null_n = df[
            df["region"].isna()
            & (df["_stat"] == "N")
            & (df["_row_role"] == "data")
        ]["_value"]
        assert list(null_n) == [3.0]

    def test_pd_na_in_levels_routes_null_rows(self, df_with_nulls):
        pd = pytest.importorskip("pandas")
        # pd.NA is a separate sentinel from np.nan; both should normalize.
        table = pt.freq(
            df_with_nulls, "region",
            observed=False, levels={"region": [pd.NA, "W", "E"]},
        )
        df = table.to_pandas()
        null_n = df[
            df["region"].isna()
            & (df["_stat"] == "N")
            & (df["_row_role"] == "data")
        ]["_value"]
        assert list(null_n) == [3.0]

    def test_none_in_levels_still_works(self, df_with_nulls):
        # Pre-existing behavior — explicit `None` in levels has always
        # routed nulls correctly; check it still does after the
        # normalization change.
        table = pt.freq(
            df_with_nulls, "region",
            observed=False, levels={"region": [None, "W", "E"]},
        )
        df = table.to_pandas()
        null_n = df[
            df["region"].isna()
            & (df["_stat"] == "N")
            & (df["_row_role"] == "data")
        ]["_value"]
        assert list(null_n) == [3.0]

    def test_no_extra_missing_appended_when_user_supplies_nan(
        self, df_with_nulls,
    ):
        # If the user includes a null-like value in levels=, the
        # auto-append of `Category(None, label="Missing")` MUST NOT
        # also fire — otherwise we'd get TWO null rows.
        table = pt.freq(
            df_with_nulls, "region",
            observed=False, levels={"region": [np.nan, "W", "E"]},
        )
        # Exactly 3 row leaves (np.nan, W, E) + 1 total — no duplicate
        # null bucket.
        n_leaves = len(table.row_axis.leaves())
        assert n_leaves == 4  # 3 categories + Total

    def test_polars_nan_with_levels_appends_missing_and_counts_it(self):
        pl = pytest.importorskip("polars")
        df = pl.DataFrame({
            "region": [1.0, float("nan")],
        })

        table = pt.freq(
            df, "region", observed=False,
            levels={"region": [1.0]},
        )

        data_leaves = [leaf for leaf in table.row_axis.leaves()
                       if leaf.role == "data"]
        assert [leaf.path[0].value for leaf in data_leaves] == [1.0, None]
        assert data_leaves[-1].path[0].label == "Missing"
        np.testing.assert_array_equal(table.body[:, 0], [1, 1, 2])


# === Decimal("NaN") grouping values ========================================


class TestDecimalNaNGrouping:
    """Decimal("NaN") is missing to pandas but was invisible to
    proctab's null detection (Decimal is not a numbers.Real), creating
    a phantom empty category instead of routing the record to the
    Missing category."""

    def _df(self):
        pd = pytest.importorskip("pandas")
        return pd.DataFrame({
            "amount": [Decimal("1"), Decimal("2"), Decimal("NaN")],
        })

    def test_routes_to_missing_category(self):
        table = pt.freq(self._df(), "amount", dropna=False, totals=False)
        cats = table.row_axis.dims[0].categories
        assert not any(
            isinstance(c.value, Decimal) and c.value.is_nan()
            for c in cats
        )
        assert cats[-1].value is None
        assert cats[-1].label == "Missing"
        # The Missing row holds the record: counts are [1, 1, 1].
        np.testing.assert_array_equal(table.body[:, 0], [1, 1, 1])

    def test_dropna_excludes_the_record(self):
        table = pt.freq(self._df(), "amount", dropna=True, totals=False)
        cats = table.row_axis.dims[0].categories
        assert len(cats) == 2
        np.testing.assert_array_equal(table.body[:, 0], [1, 1])

    def test_is_null_recognizes_decimal_nan(self):
        from proctab._categories import is_null, normalize
        assert is_null(Decimal("NaN"))
        assert is_null(Decimal("sNaN"))
        assert normalize(Decimal("NaN")) is None
        assert not is_null(Decimal("1.5"))


# === Decimal("sNaN") is rejected with an actionable error ==================


class TestSignalingNaNRejected:
    """A signaling NaN raises on any comparison, so pandas cannot group
    or aggregate a column holding one — `factorize`/`isna` blow up with a
    bare `decimal.InvalidOperation` naming nothing. proctab does not
    silently coerce it to missing (that would defeat the only thing the
    value exists to do); it reports which column and row to fix.
    """

    def _df(self, n_leading, key="k"):
        pd = pytest.importorskip("pandas")
        return pd.DataFrame({key: ["a"] * n_leading + [Decimal("sNaN")]})

    # n=1 lands in narwhals' Object inference, n=120 past its 100-value
    # sample window in String — both must be caught.
    @pytest.mark.parametrize("n_leading", [1, 120])
    def test_freq_raises_value_error_naming_column_and_row(self, n_leading):
        with pytest.raises(ValueError) as excinfo:
            pt.freq(self._df(n_leading), "k",
                    levels={"k": ["a"]}, dropna=False)
        msg = str(excinfo.value)
        assert "'k'" in msg
        assert f"row position {n_leading}" in msg
        assert "Decimal('sNaN')" in msg

    def test_error_chains_the_original_invalid_operation(self):
        with pytest.raises(ValueError) as excinfo:
            pt.freq(self._df(120), "k", levels={"k": ["a"]}, dropna=False)
        assert isinstance(excinfo.value.__cause__, InvalidOperation)

    def test_error_suggests_a_concrete_remedy(self):
        with pytest.raises(ValueError) as excinfo:
            pt.freq(self._df(120), "k", levels={"k": ["a"]}, dropna=False)
        msg = str(excinfo.value)
        assert "is_snan()" in msg
        assert "Decimal('NaN') or None" in msg

    def test_tabulate_catches_it_in_a_grouping_key(self):
        with pytest.raises(ValueError, match=r"contains Decimal\('sNaN'\)"):
            pt.tabulate(self._df(120), rows="k", values={"k": "count"})

    def test_tabulate_catches_it_in_a_metric_column(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({
            "g": ["a"] * 120 + ["b"],
            "v": [1.0] * 120 + [Decimal("sNaN")],
        })
        with pytest.raises(ValueError) as excinfo:
            pt.tabulate(df, rows="g", values={"v": "sum"})
        assert "'v'" in str(excinfo.value)

    # unique() raises TypeError out of the hashtable while isna() raises
    # InvalidOperation, so both are caught — but only rewritten when a
    # signaling NaN is actually present.
    @pytest.mark.parametrize("exc_type", [InvalidOperation, TypeError])
    def test_unrelated_exceptions_are_not_swallowed(self, exc_type):
        pd = pytest.importorskip("pandas")
        from proctab._categories import reject_signaling_nan
        from proctab._engine import wrap
        nw_df = wrap(pd.DataFrame({"k": ["a", "b"]}))
        with pytest.raises(exc_type, match="unrelated"):
            with reject_signaling_nan(nw_df, ["k"]):
                raise exc_type("unrelated failure")

    def test_diagnostic_scan_skips_numeric_columns(self):
        # A Python Decimal cannot live in a numeric column, so those are
        # skipped rather than materialized — this keeps the error path
        # cheap on wide numeric frames.
        pd = pytest.importorskip("pandas")
        from proctab._categories import _find_signaling_nan
        from proctab._engine import wrap
        nw_df = wrap(pd.DataFrame({
            "n": [1, 2],
            "f": [1.5, 2.5],
            "o": pd.Series([Decimal("sNaN"), Decimal("1")], dtype=object),
        }))
        assert _find_signaling_nan(nw_df, ["n", "f"]) is None
        assert _find_signaling_nan(nw_df, ["n", "o"]) == ("o", 0)

    def test_missing_columns_are_ignored_by_the_scan(self):
        pd = pytest.importorskip("pandas")
        from proctab._categories import _find_signaling_nan
        from proctab._engine import wrap
        nw_df = wrap(pd.DataFrame({"k": ["a", "b"]}))
        assert _find_signaling_nan(nw_df, ["nope"]) is None

    def test_quiet_decimal_nan_is_unaffected(self):
        # Only *signaling* NaN is rejected; quiet NaN still counts as
        # missing and routes to the Missing category as before.
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"k": [Decimal("1"), Decimal("2"), Decimal("NaN")]})
        table = pt.freq(df, "k", dropna=False, totals=False)
        cats = table.row_axis.dims[0].categories
        assert cats[-1].value is None
        assert cats[-1].label == "Missing"
        np.testing.assert_array_equal(table.body[:, 0], [1, 1, 1])


# === column_has_nulls: vectorized fast path must match the scalar rules ====


class TestColumnHasNulls:
    """`column_has_nulls` tests whole columns with backend expressions
    rather than materializing them as Python scalars. The vectorized
    path has to agree with `is_null()` on every null form, including the
    two the backends disagree about: a polars float NaN (a value, not a
    null, to `is_null()`) and a signaling `Decimal("sNaN")` (which makes
    pandas' own `isna()` raise, so Object columns keep the scalar path).
    """

    def _wrap(self, native):
        from proctab._engine import wrap
        return wrap(native)

    @pytest.mark.parametrize("values,expected", [
        ([1.0, 2.0], False),
        ([1.0, float("nan")], True),
        ([1.0, None], True),
    ])
    def test_polars_float_nan_counts_as_null(self, values, expected):
        pl = pytest.importorskip("polars")
        from proctab._categories import column_has_nulls
        df = self._wrap(pl.DataFrame({"a": values}))
        assert column_has_nulls(df, "a") is expected

    @pytest.mark.parametrize("dtype,values,expected", [
        ("Int64", [1, None], True),
        ("Int64", [1, 2], False),
        ("Float64", [1.0, None], True),
        ("string", ["x", None], True),
        ("boolean", [True, None], True),
    ])
    def test_pandas_nullable_dtypes(self, dtype, values, expected):
        pd = pytest.importorskip("pandas")
        from proctab._categories import column_has_nulls
        df = self._wrap(pd.DataFrame({"a": pd.array(values, dtype=dtype)}))
        assert column_has_nulls(df, "a") is expected

    def test_pandas_datetime_nat(self):
        pd = pytest.importorskip("pandas")
        from proctab._categories import column_has_nulls
        df = self._wrap(pd.DataFrame({"a": pd.to_datetime([None, "2020-01-01"])}))
        assert column_has_nulls(df, "a") is True

    @pytest.mark.parametrize("n_leading", [1, 120])
    def test_signaling_decimal_nan_raises_invalid_operation(self, n_leading):
        # pandas' vectorized isna() compares `val != val`, which raises on
        # a signaling NaN. column_has_nulls lets that through by design;
        # freq()/tabulate() translate it (see TestSignalingNaNRejected).
        # Both dtype-inference regimes are covered: narwhals samples the
        # first 100 values, so a long run of strings reports String while
        # a short column reports Object.
        pd = pytest.importorskip("pandas")
        from proctab._categories import column_has_nulls
        df = self._wrap(pd.DataFrame({
            "a": pd.Series(["x"] * n_leading + [Decimal("sNaN")],
                           dtype=object),
        }))
        with pytest.raises(InvalidOperation):
            column_has_nulls(df, "a")

    def test_object_column_without_nulls(self):
        pd = pytest.importorskip("pandas")
        from proctab._categories import column_has_nulls
        df = self._wrap(pd.DataFrame({
            "a": pd.Series([Decimal("1"), Decimal("2")], dtype=object),
        }))
        assert column_has_nulls(df, "a") is False

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_empty_column(self, engine):
        from proctab._categories import column_has_nulls
        mod = pytest.importorskip(engine)
        if engine == "pandas":
            native = mod.DataFrame({"a": mod.Series([], dtype="float64")})
        else:
            native = mod.DataFrame({"a": mod.Series([], dtype=mod.Float64)})
        assert column_has_nulls(self._wrap(native), "a") is False


# === observed= must reach the Dimension model ==============================


class TestObservedMetadata:
    """Tables built with observed=False previously reported
    dimension.observed == True (the dataclass default was never
    overridden), making structured metadata unreliable."""

    def test_observed_false_reaches_dimensions(self, sample_df):
        table = pt.freq(
            sample_df, "region", "product", observed=False,
            levels={
                "region": ["West", "East", "South", "North"],
                "product": ["A", "B", "C"],
            },
        )
        assert table.row_axis.dims[0].observed is False
        assert table.col_axis.dims[0].observed is False

    def test_observed_true_by_default(self, sample_df):
        table = pt.freq(sample_df, "region")
        assert table.row_axis.dims[0].observed is True

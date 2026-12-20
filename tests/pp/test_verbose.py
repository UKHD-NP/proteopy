import re

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from proteopy.pp._verbose import (
    _format_filter_summary,
    _print_filter_summary,
    _validate_filter_summary_input,
)


def _make_protein_adata() -> AnnData:
    """3 obs × 4 proteins."""
    obs_names = [f"s{i}" for i in range(3)]
    var_names = [f"P{i}" for i in range(4)]
    obs = pd.DataFrame({"sample_id": obs_names}, index=obs_names)
    var = pd.DataFrame({"protein_id": var_names}, index=var_names)
    return AnnData(X=np.ones((3, 4)), obs=obs, var=var)


def _make_peptide_adata() -> AnnData:
    """2 obs × 5 peptides across 3 proteins."""
    obs_names = ["s0", "s1"]
    var_names = [f"pep{i}" for i in range(5)]
    obs = pd.DataFrame({"sample_id": obs_names}, index=obs_names)
    var = pd.DataFrame(
        {
            "peptide_id": var_names,
            "protein_id": ["P1", "P1", "P2", "P2", "P3"],
        },
        index=var_names,
    )
    return AnnData(X=np.ones((2, 5)), obs=obs, var=var)


def _column_ends(line: str, pattern: str) -> list[int]:
    return [m.end() for m in re.finditer(pattern, line)]


_BOOL_MASKS = {
    "list": [True, False, True, True],
    "tuple": (True, False, True, True),
    "ndarray": np.array([True, False, True, True]),
    "series": pd.Series([True, False, True, True]),
    "nullable_series": pd.Series(
        [True, False, True, True],
        dtype="boolean",
    ),
    "index": pd.Index([True, False, True, True]),
}

_NON_BOOL_MASKS = {
    "dict": {"P0": True, "P1": False, "P2": True, "P3": True},
    "strings": ["True", "False", "True", "True"],
    "int_positions": [0, 2, 3, 1],
    "int_zeros_ones": [1, 0, 1, 1],
    "series_with_none": pd.Series([True, None, True, True]),
    "nullable_with_na": pd.Series(
        [True, pd.NA, True, True],
        dtype="boolean",
    ),
    "floats_with_nan": np.array([1.0, np.nan, 1.0, 1.0]),
}


class TestFormatFilterSummary:

    def test_exact_two_columns(self):
        out = _format_filter_summary(
            {"peptides": 50000, "proteins": 5000},
            {"peptides": 49000, "proteins": 4900},
        )
        expected = (
            "          peptides           proteins\n"
            "Before:     50,000              5,000\n"
            "Removed:     1,000  (2.00%)       100  (2.00%)\n"
            "After:      49,000              4,900"
        )
        assert out == expected

    def test_exact_single_column(self):
        out = _format_filter_summary({"samples": 12}, {"samples": 9})
        expected = (
            "          samples\n"
            "Before:        12\n"
            "Removed:        3  (25.00%)\n"
            "After:          9"
        )
        assert out == expected

    def test_numbers_right_aligned_with_headers(self):
        out = _format_filter_summary(
            {"peptides": 1234567, "proteins": 8},
            {"peptides": 7, "proteins": 8},
        )
        header, *rows = out.split("\n")
        header_ends = _column_ends(header, r"[a-z]+")
        for row in rows:
            # counts only: digit groups followed by whitespace or line end
            assert _column_ends(row, r"[\d,]+(?=\s|$)") == header_ends

    def test_thousands_separator(self):
        out = _format_filter_summary(
            {"proteins": 1234567},
            {"proteins": 0},
        )
        assert "1,234,567" in out
        assert "(100.00%)" in out

    def test_zero_before_no_division_error(self):
        out = _format_filter_summary({"proteins": 0}, {"proteins": 0})
        assert "(0.00%)" in out

    def test_nothing_removed(self):
        out = _format_filter_summary({"samples": 4}, {"samples": 4})
        assert out.split("\n")[2].split() == ["Removed:", "0", "(0.00%)"]

    def test_mismatched_keys_raises(self):
        with pytest.raises(ValueError, match="same entities"):
            _format_filter_summary({"peptides": 1}, {"proteins": 1})


class TestValidateFilterSummaryInput:

    @pytest.mark.parametrize("kind", list(_BOOL_MASKS))
    def test_bool_sequences_return_bool_ndarray(self, kind):
        adata = _make_protein_adata()
        mask = _validate_filter_summary_input(
            adata,
            _BOOL_MASKS[kind],
            "var",
        )
        assert isinstance(mask, np.ndarray)
        assert mask.dtype == bool
        assert mask.tolist() == [True, False, True, True]

    @pytest.mark.parametrize("kind", list(_NON_BOOL_MASKS))
    def test_non_bool_mask_raises(self, kind):
        adata = _make_protein_adata()
        with pytest.raises(TypeError, match="boolean dtype"):
            _validate_filter_summary_input(
                adata,
                _NON_BOOL_MASKS[kind],
                "var",
            )

    def test_invalid_axis_raises(self):
        adata = _make_protein_adata()
        with pytest.raises(ValueError, match="`axis` must be"):
            _validate_filter_summary_input(adata, [True] * 4, 1)

    @pytest.mark.parametrize(
        "axis, mask",
        [
            ("var", [True] * 3),
            ("obs", [True] * 4),
            ("var", [[True] * 4]),
        ],
    )
    def test_wrong_mask_shape_raises(self, axis, mask):
        adata = _make_protein_adata()
        with pytest.raises(ValueError, match="`mask` must be"):
            _validate_filter_summary_input(adata, mask, axis)


class TestPrintFilterSummary:

    def test_obs_axis_counts_samples(self, capsys):
        adata = _make_protein_adata()
        _print_filter_summary(
            before=adata,
            mask=[True, False, True],
            axis="obs",
        )
        assert (
            capsys.readouterr().out
            == _format_filter_summary(
                {"samples": 3},
                {"samples": 2},
            )
            + "\n"
        )

    def test_var_axis_protein_level(self, capsys):
        adata = _make_protein_adata()
        _print_filter_summary(
            before=adata,
            mask=[True, True, False, False],
            axis="var",
        )
        assert (
            capsys.readouterr().out
            == _format_filter_summary(
                {"proteins": 4},
                {"proteins": 2},
            )
            + "\n"
        )

    def test_var_axis_peptide_level(self, capsys):
        adata = _make_peptide_adata()
        # drop pep0 (P1 keeps pep1) and pep4 (P3 disappears)
        mask = np.array([False, True, True, True, False])
        _print_filter_summary(before=adata, mask=mask, axis="var")
        assert (
            capsys.readouterr().out
            == _format_filter_summary(
                {"peptides": 5, "proteins": 3},
                {"peptides": 3, "proteins": 2},
            )
            + "\n"
        )

    @pytest.mark.parametrize("kind", list(_BOOL_MASKS))
    def test_accepts_bool_sequences(self, kind, capsys):
        adata = _make_protein_adata()
        _print_filter_summary(
            before=adata,
            mask=_BOOL_MASKS[kind],
            axis="var",
        )
        assert (
            capsys.readouterr().out
            == _format_filter_summary(
                {"proteins": 4},
                {"proteins": 3},
            )
            + "\n"
        )

    def test_series_mask_read_by_position(self, capsys):
        # proteins: pep0, pep1 -> P1; pep2, pep3 -> P2; pep4 -> P3
        adata = _make_peptide_adata()
        # reversed index: by position the mask keeps pep0, pep1 (1
        # protein); aligned by index it would keep pep4, pep3 (2)
        mask = pd.Series(
            [True, True, False, False, False],
            index=adata.var_names[::-1],
        )
        _print_filter_summary(before=adata, mask=mask, axis="var")
        assert (
            capsys.readouterr().out
            == _format_filter_summary(
                {"peptides": 5, "proteins": 3},
                {"peptides": 2, "proteins": 1},
            )
            + "\n"
        )

    def test_does_not_modify_adata(self):
        adata = _make_peptide_adata()
        _print_filter_summary(
            before=adata,
            mask=[False] * 5,
            axis="var",
        )
        assert adata.n_vars == 5

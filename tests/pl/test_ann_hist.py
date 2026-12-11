"""Tests for the annotation histogram wrapper.

1. Annotation selection, forwarding, and level reduction.
2. Missing-value preparation and categorical ordering.
3. Reference lines, axes reuse, and wrapper validation.

Seaborn's histogram calculations are outside this suite's scope.
"""

from unittest.mock import Mock

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import pytest

import proteopy as pr

plt.switch_backend("Agg")


class TestAnnHist:
    # ------------------------------------------------------------------
    # Fixtures
    # ------------------------------------------------------------------

    @pytest.fixture
    def adata(self):
        """Return a small peptide dataset with obs and var annotations."""
        samples = ["s2", "s1", "s3"]
        peptides = ["pep2", "pep1", "pep4", "pep3"]
        return ad.AnnData(
            X=np.arange(12, dtype=float).reshape(3, 4),
            obs=pd.DataFrame(
                {
                    "sample_id": samples,
                    "value": [0.0, np.nan, 2.0],
                    "other": [4.0, 5.0, 6.0],
                    "condition": ["B", "A", "B"],
                    "weight": [0.0, 2.0, 3.0],
                    "shared": [10.0, 20.0, 30.0],
                },
                index=samples,
            ),
            var=pd.DataFrame(
                {
                    "peptide_id": peptides,
                    "protein_id": ["P2", "P1", "P2", "P1"],
                    "score": [8.0, 4.0, 8.0, 4.0],
                    "charge": [2, 2, 3, 2],
                    "shared": [1.0, 2.0, 3.0, 4.0],
                },
                index=peptides,
            ),
        )

    @pytest.fixture
    def histplot(self, monkeypatch):
        """Capture seaborn arguments without drawing a histogram."""
        plot = Mock()
        monkeypatch.setattr("seaborn.histplot", plot)
        return plot

    @pytest.fixture(autouse=True)
    def close_figures(self):
        """Close only the figures created by each test."""
        before = set(plt.get_fignums())
        yield
        for number in set(plt.get_fignums()) - before:
            plt.close(number)

    # ── A. Annotation data and level reduction ──────────────────────────

    def test_infers_annotation_frame_and_forwards_x_and_y(
        self, adata, histplot
    ):
        for frame, x, y in [
            (adata.obs, "value", "other"),
            (adata.var, "score", "charge"),
        ]:
            for axes in [{"x": x}, {"y": y}, {"x": x, "y": y}]:
                pr.pl.ann_hist(adata, show=False, **axes)
                call = histplot.call_args.kwargs
                pd.testing.assert_frame_equal(
                    call["data"], frame[list(axes.values())]
                )
                assert call["x"] == axes.get("x")
                assert call["y"] == axes.get("y")

    def test_forwards_hue_weights_and_seaborn_kwargs(self, adata, histplot):
        palette = {"A": "blue", "B": "red"}
        pr.pl.ann_hist(
            adata,
            x="value",
            hue="condition",
            weights="weight",
            bins=3,
            stat="density",
            palette=palette,
            show=False,
        )
        call = histplot.call_args.kwargs
        assert call["hue"] == "condition"
        assert call["weights"] == "weight"
        assert call["bins"] == 3
        assert call["stat"] == "density"
        assert call["palette"] is palette
        np.testing.assert_array_equal(call["data"]["weight"], [0, 2, 3])
        assert call["data"]["condition"].tolist() == ["B", "A", "B"]

    def test_explicit_axis_disambiguates_columns(self, adata, histplot):
        for axis in ["obs", "var"]:
            pr.pl.ann_hist(adata, x="shared", axis=axis, show=False)
            pd.testing.assert_frame_equal(
                histplot.call_args.kwargs["data"],
                getattr(adata, axis)[["shared"]],
            )

    def test_level_key_contributes_one_row_per_group(self, adata, histplot):
        cases = {
            "protein_id": [8.0, 4.0],
            ("protein_id", "charge"): [8.0, 4.0, 8.0],
        }
        for key, expected in cases.items():
            level_key = list(key) if isinstance(key, tuple) else key
            pr.pl.ann_hist(adata, x="score", level_key=level_key, show=False)
            np.testing.assert_array_equal(
                histplot.call_args.kwargs["data"]["score"], expected
            )

    # ── B. Missing-value preparation ────────────────────────────────────

    def test_zero_to_na_only_changes_numeric_plot_values(
        self, adata, histplot
    ):
        pr.pl.ann_hist(
            adata,
            x="value",
            weights="weight",
            zero_to_na=True,
            show=False,
        )
        frame = histplot.call_args.kwargs["data"]
        np.testing.assert_allclose(frame["value"], [np.nan, np.nan, 2.0])
        np.testing.assert_array_equal(frame["weight"], [0.0, 2.0, 3.0])

    def test_fill_na_replaces_numeric_missing_values(self, adata, histplot):
        cases = {
            None: [0.0, np.nan, 2.0],
            0: [0.0, 0.0, 2.0],
            -1.5: [0.0, -1.5, 2.0],
        }
        for fill_na, expected in cases.items():
            pr.pl.ann_hist(adata, x="value", fill_na=fill_na, show=False)
            np.testing.assert_allclose(
                histplot.call_args.kwargs["data"]["value"], expected
            )

    def test_fill_na_adds_an_observed_category(self, adata):
        adata.obs["label"] = pd.Categorical(
            ["B", None, "A"], categories=["B", "unused", "A"]
        )
        ax = pr.pl.ann_hist(adata, x="label", fill_na="Missing", show=False)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "B",
            "A",
            "Missing",
        ]

    def test_zero_conversion_precedes_fill_on_a_copy(self, adata, histplot):
        original = adata.copy()
        pr.pl.ann_hist(
            adata, x="value", zero_to_na=True, fill_na=-1, show=False
        )
        np.testing.assert_array_equal(
            histplot.call_args.kwargs["data"]["value"], [-1, -1, 2]
        )
        pd.testing.assert_frame_equal(adata.obs, original.obs)
        pd.testing.assert_frame_equal(adata.var, original.var)
        np.testing.assert_array_equal(adata.X, original.X)

    # ── C. Labels and ordering ──────────────────────────────────────────

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_strings_use_lexicographic_labels(self, adata, axis):
        adata.obs["label"] = ["F2", None, "F10"]
        ax = pr.pl.ann_hist(adata, **{axis: "label"}, show=False)
        ticks = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
        assert [tick.get_text() for tick in ticks] == ["F10", "F2"]
        assert (ax.get_xlabel() if axis == "x" else ax.get_ylabel()) == (
            "label"
        )

    @pytest.mark.parametrize(
        "axis, values, categories, ordered, expected",
        [
            (
                "x",
                ["F10", None, "F2"],
                ["F2", "unused", "F10"],
                True,
                ["F2", "F10"],
            ),
            (
                "y",
                ["F10", None, "F2"],
                ["F2", "unused", "F10"],
                False,
                ["F2", "F10"],
            ),
            ("x", [1, None, 3], [3, 2, 1], True, ["3", "1"]),
            ("y", [1, None, 3], [3, 2, 1], False, ["3", "1"]),
        ],
    )
    def test_categorical_labels_use_observed_category_order(
        self, adata, axis, values, categories, ordered, expected
    ):
        adata.var["label"] = pd.Categorical(
            values + [categories[1]], categories=categories, ordered=ordered
        )
        adata = adata[:, [2, 1, 0]].copy()
        ax = pr.pl.ann_hist(adata, **{axis: "label"}, show=False)
        ticks = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
        assert [tick.get_text() for tick in ticks] == expected

    def test_hue_order_uses_observed_labels_and_allows_override(
        self, adata, histplot
    ):
        for labels, expected in [
            (["B", "A", "B"], ["A", "B"]),
            (
                pd.Categorical(["B", "A", "B"], categories=["B", "C", "A"]),
                ["B", "A"],
            ),
        ]:
            adata.obs["condition"] = labels
            pr.pl.ann_hist(adata, x="other", hue="condition", show=False)
            assert histplot.call_args.kwargs["hue_order"] == expected

        order = ["A", "B"]
        palette = {"A": "blue", "B": "red"}
        pr.pl.ann_hist(
            adata,
            x="other",
            hue="condition",
            hue_order=order,
            palette=palette,
            show=False,
        )
        assert histplot.call_args.kwargs["hue_order"] is order
        assert histplot.call_args.kwargs["palette"] is palette

    def test_numeric_categories_preserve_hue_and_weight_values(self, adata):
        adata.obs["label"] = pd.Categorical([1, 3, 1], categories=[3, 2, 1])
        original = adata.obs.copy(deep=True)
        ax = pr.pl.ann_hist(
            adata,
            x="label",
            hue="label",
            weights="weight",
            palette={3: "red", 1: "blue"},
            show=False,
        )
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["3", "1"]
        assert [text.get_text() for text in ax.get_legend().get_texts()] == [
            "3",
            "1",
        ]
        pd.testing.assert_frame_equal(adata.obs, original)

    # ── D. Reference lines and axes lifecycle ───────────────────────────

    def test_reference_lines_use_positions_styles_and_legend_text(self, adata):
        ax = pr.pl.ann_hist(
            adata,
            x="other",
            vline={"value": 4.5, "text": "Cutoff"},
            hline=[
                {"value": 1},
                {
                    "value": 2,
                    "color": "blue",
                    "linestyle": ":",
                    "text": "Target",
                },
            ],
            show=False,
        )
        vertical, horizontal, custom = ax.lines
        np.testing.assert_array_equal(vertical.get_xdata(), [4.5, 4.5])
        np.testing.assert_array_equal(horizontal.get_ydata(), [1, 1])
        np.testing.assert_array_equal(custom.get_ydata(), [2, 2])
        assert vertical.get_color() == horizontal.get_color() == "red"
        assert vertical.get_linestyle() == horizontal.get_linestyle() == "--"
        assert custom.get_color() == "blue"
        assert custom.get_linestyle() == ":"
        assert [text.get_text() for text in ax.get_legend().get_texts()] == [
            "Cutoff",
            "Target",
        ]

    def test_creates_and_returns_new_axes(self, adata):
        before = set(plt.get_fignums())
        ax = pr.pl.ann_hist(adata, x="other", show=False)
        assert isinstance(ax, Axes)
        assert set(plt.get_fignums()) - before == {ax.figure.number}
        assert ax.patches

    def test_reuses_axes_when_showing_and_saving(
        self, adata, monkeypatch, tmp_path
    ):
        fig, ax = plt.subplots()
        (existing,) = ax.plot([0, 1], [0, 1])
        before = set(plt.get_fignums())
        show = Mock()
        monkeypatch.setattr(plt, "show", show)
        path = tmp_path / "histogram.png"
        result = pr.pl.ann_hist(adata, x="other", ax=ax, save=path)
        assert result is ax
        assert existing in ax.lines
        assert ax.patches
        assert set(plt.get_fignums()) == before
        assert fig is ax.figure
        show.assert_called_once_with()
        assert path.is_file()
        assert path.stat().st_size > 0

    # ── E. Wrapper validation ───────────────────────────────────────────

    def test_rejects_invalid_proteodata(self, adata):
        del adata.var["protein_id"]
        with pytest.raises(ValueError, match="protein_id"):
            pr.pl.ann_hist(adata, x="other", show=False)

    def test_validates_annotation_selection(self, adata):
        cases = [
            ({}, ValueError, "At least one"),
            ({"x": "value", "axis": "wrong"}, ValueError, "`axis`"),
            ({"x": "absent"}, KeyError, "absent"),
            ({"x": "shared"}, ValueError, "ambiguous"),
            ({"x": "value", "y": "score"}, ValueError, "same annotation"),
            ({"x": "value", "hue": "absent"}, KeyError, "absent"),
            ({"x": "value", "weights": "absent"}, KeyError, "absent"),
        ]
        for kwargs, error, message in cases:
            with pytest.raises(error, match=message):
                pr.pl.ann_hist(adata, show=False, **kwargs)

    def test_rejects_unsupported_column_dtypes(self, adata):
        for values, message in [
            ([True, False, True], "boolean"),
            (pd.date_range("2020-01-01", periods=3), "unsupported dtype"),
        ]:
            adata.obs["unsupported"] = values
            with pytest.raises(TypeError, match=message):
                pr.pl.ann_hist(adata, x="unsupported", show=False)

    def test_rejects_data_override(self, adata):
        with pytest.raises(TypeError, match="`data`.*cannot be passed"):
            pr.pl.ann_hist(adata, x="value", data=adata.obs, show=False)

    def test_validates_reference_line_specifications(self, adata):
        for name in ["vline", "hline"]:
            for specification, error, message in [
                (1, TypeError, "dict or a list"),
                ({"value": 1, "unknown": True}, ValueError, "Unknown"),
                ({}, ValueError, "finite numeric"),
                ({"value": np.inf}, ValueError, "finite numeric"),
            ]:
                with pytest.raises(error, match=message):
                    pr.pl.ann_hist(
                        adata, x="other", show=False, **{name: specification}
                    )

    def test_validates_level_key_groups(self, adata):
        adata.var["group"] = adata.var["protein_id"]
        for level_key, error, message in [
            ("absent", KeyError, "level_key.*not found"),
            ("score", ValueError, "also plotted columns"),
        ]:
            with pytest.raises(error, match=message):
                pr.pl.ann_hist(
                    adata, x="score", level_key=level_key, show=False
                )

        adata.var.loc["pep2", "group"] = None
        with pytest.raises(
            ValueError, match="level_key.*must not contain NaN"
        ):
            pr.pl.ann_hist(adata, x="score", level_key="group", show=False)

        adata.var.loc["pep2", "score"] = 9
        with pytest.raises(ValueError, match="score.*not constant"):
            pr.pl.ann_hist(
                adata, x="score", level_key="protein_id", show=False
            )

    def test_zero_to_na_requires_a_numeric_plot_column(self, adata):
        with pytest.raises(ValueError, match="requires at least one numeric"):
            pr.pl.ann_hist(adata, x="condition", zero_to_na=True, show=False)

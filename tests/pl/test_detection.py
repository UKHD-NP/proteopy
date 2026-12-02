"""Tests of sample-detection counting and its plotted representation."""

# Pylint treats partial_with_docsig's keyword-only level as positional.
# pylint: disable=too-many-function-args

import inspect

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import proteopy as pr

plt.switch_backend("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


def _adata(groups: dict, proteins=None) -> ad.AnnData:
    """Build data from group sizes and per-ID detection frequencies."""
    matrices = []
    group_values = []
    for group, (size, frequencies) in groups.items():
        detected = np.arange(size)[:, None] < np.asarray(frequencies)[None, :]
        matrices.append(np.where(detected, 1.0, np.nan))
        group_values.extend([group] * size)
    matrix = np.concatenate(matrices)
    samples = [f"s{i}" for i in range(len(matrix))]
    ids = [f"id{i}" for i in range(matrix.shape[1])]
    var = pd.DataFrame({"protein_id": ids}, index=ids)
    if proteins is not None:
        var["peptide_id"] = ids
        var["protein_id"] = proteins
    return ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(
            {"sample_id": samples, "condition": group_values},
            index=samples,
        ),
        var=var,
    )


@pytest.fixture
def adata():
    return _adata({"B": (2, [2, 1, 0, 1]), "A": (3, [3, 2, 1, 0])})


def _heights(ax) -> np.ndarray:
    return np.asarray(
        [
            [bar.get_height() for bar in container]
            for container in ax.containers
        ]
    )


def _legend(ax) -> list:
    legend = ax.get_legend()
    return [] if legend is None else [text.get_text() for text in legend.texts]


def test_exact_counts_and_descending_stack(adata):
    ax = pr.pl.n_var_per_group(adata, "condition", show=False)
    np.testing.assert_array_equal(_heights(ax), [[1, 0], [1, 1], [1, 2]])
    np.testing.assert_array_equal(
        [bar.get_y() for bar in ax.containers[-1]],
        [2, 1],
    )
    assert _legend(ax) == [
        "Detected in 3 samples",
        "Detected in 2 samples",
        "Detected in 1 sample",
    ]
    assert [text.get_text() for text in ax.get_xticklabels()] == [
        "A\n(n=3)",
        "B\n(n=2)",
    ]
    assert ax.get_title() == ""
    assert ax.figure._suptitle is None
    assert ax.get_ylabel() == "Number of detected proteins"


def test_integer_upper_bounds():
    data = _adata({"A": (5, [1, 2, 3, 4, 5, 0])})
    cases = {
        (1, 3, 4, 5): [1, 1, 2, 1],
        (2, 5): [3, 2],
        (5,): [5],
    }
    for bins, expected in cases.items():
        ax = pr.pl.n_var_per_group(data, "condition", bins=bins, show=False)
        np.testing.assert_array_equal(_heights(ax)[:, 0], expected)
    assert _legend(
        pr.pl.n_var_per_group(
            data,
            "condition",
            bins=(1, 3, 4, 5),
            show=False,
        )
    ) == [
        "Detected in 5 samples",
        "Detected in 4 samples",
        "Detected in 2\N{EN DASH}3 samples",
        "Detected in 1 sample",
    ]


def test_percent_boundaries_and_normalization():
    data = _adata({"A": (5, [1, 2, 3, 4, 5, 0])})
    cases = {
        (0, 0.25, 0.5, 0.75, 1): [40, 20, 20, 20],
        (0, 0.2, 0.5, 0.7, 1): [40, 20, 20, 20],
        (0, 0.5, 1): [60, 40],
        (0, 1): [100],
    }
    for bins, expected in cases.items():
        ax = pr.pl.n_var_per_group(
            data,
            "condition",
            stat="percent",
            bins=bins,
            show=False,
        )
        np.testing.assert_allclose(_heights(ax)[:, 0], expected)
        assert _heights(ax).sum() == pytest.approx(100)
    default_ax = pr.pl.n_var_per_group(
        data,
        "condition",
        stat="percent",
        show=False,
    )
    np.testing.assert_allclose(_heights(default_ax)[:, 0], [40, 20, 20, 20])
    assert (
        _legend(default_ax)[0] == "Detected in >75\N{EN DASH}100% of samples"
    )
    assert default_ax.yaxis.get_major_formatter()(100) == "100%"


def test_percent_bins_resolved_per_group_and_floor_rounding():
    data = _adata({"A": (5, [1, 2, 3, 4, 5]), "B": (3, [1, 2, 3, 0, 0])})
    ax = pr.pl.n_var_per_group(data, "condition", stat="percent", show=False)
    np.testing.assert_allclose(
        _heights(ax),
        [[40, 100 / 3], [20, 100 / 3], [20, 100 / 3], [20, 0]],
    )
    np.testing.assert_allclose(_heights(ax).sum(axis=0), [100, 100])


@pytest.mark.parametrize("bar_mode", ["stacked", "grouped"])
def test_grouped_bars_align_descending_bins_and_preserve_gaps(bar_mode):
    data = _adata({"A": (4, [1, 4]), "B": (4, [4, 4])})
    ax = pr.pl.n_var_per_group(
        data,
        "condition",
        bar_mode=bar_mode,
        stat="percent",
        show=False,
        color_scheme=["red", "orange", "green", "blue"],
    )
    np.testing.assert_allclose(
        _heights(ax), [[50, 100], [0, 0], [0, 0], [50, 0]]
    )
    assert len(_legend(ax)) == 2
    assert ax.containers[0][0].get_facecolor() == (1, 0, 0, 1)
    assert ax.containers[-1][0].get_facecolor() == (0, 0, 1, 1)
    for container in ax.containers:
        assert container[0].get_facecolor() == container[1].get_facecolor()
    if bar_mode == "grouped":
        np.testing.assert_allclose(
            [container[0].get_x() for container in ax.containers],
            [-0.4, -0.2, 0, 0.2],
            atol=1e-15,
        )
        assert all(bar.get_y() == 0 for c in ax.containers for bar in c)


def test_zero_and_negative_values():
    data = _adata({"A": (3, [0, 0, 0])})
    data.X = np.array(
        [[0, np.nan, -1], [np.nan, 0, np.nan], [np.nan, 1, np.nan]]
    )
    expected = {False: [0, 1, 2], True: [0, 0, 2]}
    for zero_to_na, heights in expected.items():
        ax = pr.pl.n_var_per_group(
            data,
            "condition",
            zero_to_na=zero_to_na,
            show=False,
        )
        np.testing.assert_array_equal(_heights(ax)[:, 0], heights)


def test_native_peptide_level_and_protein_counts():
    data = _adata(
        {"B": (2, [2, 1, 0, 1]), "A": (3, [3, 2, 1, 0])},
        proteins=["P1", "P1", "P2", "P3"],
    )
    native = pr.pl.n_var_per_group(data, "condition", show=False)
    np.testing.assert_array_equal(_heights(native), [[1, 0], [1, 1], [1, 2]])
    assert native.get_ylabel() == "Number of detected peptides"
    protein = pr.pl.n_proteins_per_group(data, "condition", show=False)
    np.testing.assert_array_equal(_heights(protein), [[1, 0], [0, 1], [1, 1]])


def test_different_peptides_can_supply_protein_evidence():
    data = _adata({"A": (3, [1, 1, 1])}, proteins=["P1"] * 3)
    data.X = np.where(np.eye(3, dtype=bool), 1.0, np.nan)
    ax = pr.pl.n_proteins_per_group(data, "condition", show=False)
    np.testing.assert_array_equal(_heights(ax)[:, 0], [1, 0, 0])
    peptides = pr.pl.n_peptides_per_group(data, "condition", show=False)
    np.testing.assert_array_equal(_heights(peptides)[:, 0], [0, 0, 3])


def test_plain_string_group_order_is_lexicographic(adata):
    ax = pr.pl.n_var_per_group(
        adata,
        "condition",
        show_n_samples=False,
        show=False,
    )
    assert [text.get_text() for text in ax.get_xticklabels()] == ["A", "B"]


@pytest.mark.parametrize("ordered", [True, False])
def test_categorical_group_order_and_unused_categories(adata, ordered):
    adata.obs["condition"] = pd.Categorical(
        adata.obs["condition"],
        categories=["unused", "B", "A"],
        ordered=ordered,
    )
    ax = pr.pl.n_var_per_group(
        adata,
        "condition",
        show_n_samples=False,
        show=False,
    )
    assert [text.get_text() for text in ax.get_xticklabels()] == ["B", "A"]


def test_explicit_order_subsets_and_preserves_full_color_scale(adata):
    full = pr.pl.n_var_per_group(
        adata,
        "condition",
        color_scheme="viridis",
        show=False,
    )
    subset = pr.pl.n_var_per_group(
        adata,
        "condition",
        order="B",
        color_scheme="viridis",
        show=False,
    )
    np.testing.assert_array_equal(_heights(subset)[:, 0], [0, 1, 2])
    assert len(_legend(subset)) == 2
    for full_bin, sub_bin in zip(full.containers, subset.containers):
        assert full_bin[0].get_facecolor() == sub_bin[0].get_facecolor()
    reversed_ax = pr.pl.n_var_per_group(
        adata,
        "condition",
        order=["B", "A"],
        show_n_samples=False,
        show=False,
    )
    assert [text.get_text() for text in reversed_ax.get_xticklabels()] == [
        "B",
        "A",
    ]


def test_numeric_group_values_are_preserved_and_sorted_by_string():
    data = _adata({2: (1, [1]), 10: (1, [1]), 1: (1, [1])})
    ax = pr.pl.n_var_per_group(
        data,
        "condition",
        show_n_samples=False,
        show=False,
    )
    assert [text.get_text() for text in ax.get_xticklabels()] == [
        "1",
        "10",
        "2",
    ]
    subset = pr.pl.n_var_per_group(
        data,
        "condition",
        order=[2, 1],
        show_n_samples=False,
        show=False,
    )
    assert [text.get_text() for text in subset.get_xticklabels()] == ["2", "1"]


def test_missing_group_labels_are_excluded():
    data = _adata({"B": (1, [1, 0]), "A": (1, [0, 1])})
    data.obs["condition"] = pd.Series(
        [pd.NA, "A"],
        index=data.obs.index,
        dtype="string",
    )
    ax = pr.pl.n_var_per_group(data, "condition", show=False)
    assert [text.get_text() for text in ax.get_xticklabels()] == ["A\n(n=1)"]
    np.testing.assert_array_equal(_heights(ax), [[1]])


@pytest.mark.parametrize("stat", ["count", "percent"])
@pytest.mark.parametrize("bar_mode", ["stacked", "grouped"])
def test_empty_detections_and_single_sample_groups(stat, bar_mode):
    data = _adata({"A": (1, [1, 1]), "B": (1, [0, 0])})
    ax = pr.pl.n_var_per_group(
        data,
        "condition",
        stat=stat,
        bar_mode=bar_mode,
        show=False,
    )
    assert _heights(ax).sum(axis=0)[0] == (2 if stat == "count" else 100)
    assert _heights(ax).sum(axis=0)[1] == 0
    data.X[:] = np.nan
    empty = pr.pl.n_var_per_group(
        data,
        "condition",
        stat=stat,
        bar_mode=bar_mode,
        show=False,
    )
    assert not _heights(empty).any()
    assert _legend(empty) == []
    assert np.isfinite(empty.get_ylim()).all()


@pytest.mark.parametrize("matrix_type", [sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("zero_to_na", [True, False])
def test_sparse_warns_at_caller_and_matches_dense(
    adata, matrix_type, zero_to_na
):
    adata.X[0, 0] = 0
    dense = pr.pl.n_var_per_group(
        adata,
        "condition",
        zero_to_na=zero_to_na,
        show=False,
    )
    adata.X = matrix_type(adata.X)
    original = adata.X.copy()
    with pytest.warns(UserWarning, match="densified") as caught:
        result = pr.pl.n_var_per_group(
            adata,
            "condition",
            zero_to_na=zero_to_na,
            show=False,
        )
    assert caught[0].filename == __file__
    np.testing.assert_array_equal(_heights(result), _heights(dense))
    assert sparse.issparse(adata.X)
    np.testing.assert_array_equal(adata.X.toarray(), original.toarray())


def test_input_and_layers_remain_unchanged(adata):
    adata.layers["untouched"] = adata.X.copy()
    adata.uns["marker"] = "unchanged"
    original = adata.copy()
    pr.pl.n_var_per_group(adata, "condition", zero_to_na=True, show=False)
    np.testing.assert_array_equal(adata.X, original.X)
    np.testing.assert_array_equal(
        adata.layers["untouched"], original.layers["untouched"]
    )
    pd.testing.assert_frame_equal(adata.obs, original.obs)
    pd.testing.assert_frame_equal(adata.var, original.var)
    assert adata.uns == original.uns


def test_supplied_axes_and_user_decoration_are_preserved(
    adata, tmp_path, monkeypatch
):
    fig, (ax, other) = plt.subplots(1, 2)
    (line,) = ax.plot([0, 1], [0, 1])
    (other_line,) = other.plot([0, 1], [1, 0])
    ax.set_title("User title")
    before = set(plt.get_fignums())
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))
    path = tmp_path / "detections.png"
    result = pr.pl.n_var_per_group(
        adata,
        "condition",
        ax=ax,
        save=path,
        show=True,
        figsize=(20, 20),
        ylabel="Custom label",
        xlabel_rotation=0,
    )
    assert result is ax
    assert ax.figure is fig
    assert set(plt.get_fignums()) == before
    assert line in ax.lines and other_line in other.lines
    assert ax.get_title() == "User title"
    assert ax.get_ylabel() == "Custom label"
    assert path.stat().st_size > 0
    assert shown == [True]
    assert all(tick.get_rotation() == 0 for tick in ax.get_xticklabels())


def test_statistics_verbose_and_silent_default(adata, capsys, tmp_path):
    pr.pl.n_var_per_group(adata, "condition", show=False)
    assert capsys.readouterr().out == ""
    pr.pl.n_var_per_group(
        adata,
        "condition",
        show=False,
        print_stats=True,
        verbose=True,
        save=tmp_path / "stats.png",
    )
    output = capsys.readouterr().out
    for text in [
        "Global:",
        "Per condition:",
        "Bins:",
        "mean",
        "std",
        "median",
        "min",
        "max",
        "detected_samples",
        "fraction_samples_detected",
        "n_ids",
        "percent",
        "adata.X",
        "protein",
        "Saved figure to",
    ]:
        assert text in output
    assert "completeness" not in output.lower()


def test_zero_height_bars_keep_existing_data_visible(adata):
    adata.X[:] = np.nan
    _, ax = plt.subplots()
    (line,) = ax.plot([0, 1], [10, 20])
    pr.pl.n_var_per_group(adata, "condition", ax=ax, show=False)
    assert line in ax.lines
    assert ax.get_ylim()[1] >= 20


def test_empty_statistics(adata, capsys):
    adata.X[:] = np.nan
    pr.pl.n_var_per_group(adata, "condition", print_stats=True, show=False)
    assert "Global:" in capsys.readouterr().out


def test_wrapper_signatures_and_default_level(adata):
    for wrapper in [pr.pl.n_proteins_per_group, pr.pl.n_peptides_per_group]:
        assert "level" not in inspect.signature(wrapper).parameters
        assert "group_key" in inspect.signature(wrapper).parameters
    generic = pr.pl.n_var_per_group(adata, "condition", show=False)
    protein = pr.pl.n_proteins_per_group(adata, "condition", show=False)
    np.testing.assert_array_equal(_heights(generic), _heights(protein))
    with pytest.raises(ValueError, match="Cannot count peptides"):
        pr.pl.n_peptides_per_group(adata, "condition", show=False)
    parameters = inspect.signature(pr.pl.n_var_per_group).parameters
    assert parameters["group_key"].default is inspect.Parameter.empty
    assert parameters["level"].default is None
    for removed in ["title", "layer", "ascending", "percentage", "color_by"]:
        assert removed not in parameters


@pytest.mark.parametrize(
    "options, error, match",
    [
        ({"bins": []}, ValueError, "empty"),
        ({"bins": (0, 3)}, ValueError, "positive"),
        ({"bins": (1, 1, 3)}, ValueError, "increasing"),
        ({"bins": (3, 1)}, ValueError, "cover|increasing"),
        ({"bins": (1, 2)}, ValueError, "cover"),
        ({"bins": (1.0, 3.0)}, TypeError, "integers"),
        ({"bins": (True, 3)}, TypeError, "integers"),
        ({"bins": "1,3"}, TypeError, "string"),
        ({"bins": [[1, 3]]}, TypeError, "integers"),
        ({"stat": "percent", "bins": (0.2, 1)}, ValueError, "start"),
        ({"stat": "percent", "bins": (0, 0.5)}, ValueError, "end"),
        ({"stat": "percent", "bins": (0, np.nan, 1)}, ValueError, "finite"),
        ({"stat": "percent", "bins": (0, np.inf, 1)}, ValueError, "finite"),
        ({"stat": "percent", "bins": (0, -0.1, 1)}, ValueError, "finite"),
        (
            {"stat": "percent", "bins": (0, 0.5, 0.5, 1)},
            ValueError,
            "increasing",
        ),
        ({"stat": "percent", "bins": (0, True, 1)}, TypeError, "numeric"),
        ({"order": []}, ValueError, "empty"),
        ({"order": ["A", "A"]}, ValueError, "duplicate"),
        ({"order": ["missing"]}, ValueError, "Unknown"),
        ({"order": [None]}, ValueError, "Unknown"),
        ({"bar_mode": "other"}, ValueError, "bar_mode"),
        ({"stat": "proportion"}, ValueError, "stat"),
        ({"level": "precursor"}, ValueError, "level"),
        ({"zero_to_na": 1}, TypeError, "zero_to_na"),
        ({"show_n_samples": "yes"}, TypeError, "show_n_samples"),
        ({"show": None}, TypeError, "show"),
        ({"figsize": (0, 4)}, ValueError, "figsize"),
        ({"xlabel_rotation": np.nan}, ValueError, "xlabel_rotation"),
        ({"save": True}, TypeError, "save"),
        ({"ax": False}, TypeError, "ax"),
        ({"ylabel": 4}, TypeError, "ylabel"),
        ({"color_scheme": "not-a-color"}, ValueError, "RGBA"),
    ],
)
def test_invalid_options_fail_before_creating_figures(
    adata, options, error, match
):
    before = set(plt.get_fignums())
    with pytest.raises(error, match=match):
        pr.pl.n_var_per_group(adata, "condition", **options)
    assert set(plt.get_fignums()) == before


def test_group_and_proteodata_validation(adata):
    with pytest.raises(KeyError, match="not found"):
        pr.pl.n_var_per_group(adata, "unknown", show=False)
    with pytest.raises(TypeError, match="group_key"):
        pr.pl.n_var_per_group(adata, None, show=False)
    adata.obs["condition"] = None
    with pytest.raises(ValueError, match="non-missing"):
        pr.pl.n_var_per_group(adata, "condition", show=False)
    adata.obs = adata.obs.drop(columns="sample_id")
    with pytest.raises(ValueError, match="sample_id"):
        pr.pl.n_var_per_group(adata, "condition", show=False)


def test_infinite_input_is_rejected(adata):
    adata.X[0, 0] = np.inf
    with pytest.raises(ValueError, match="inf"):
        pr.pl.n_var_per_group(adata, "condition", show=False)


def test_empty_axes_are_rejected(adata):
    for empty in [adata[:0].copy(), adata[:, :0].copy()]:
        with pytest.raises(ValueError, match="empty"):
            pr.pl.n_var_per_group(empty, "condition", show=False)


def test_explicit_bins_only_need_to_cover_displayed_groups(adata):
    ax = pr.pl.n_var_per_group(
        adata,
        "condition",
        order=["B"],
        bins=(1, 2),
        show=False,
    )
    np.testing.assert_array_equal(_heights(ax)[:, 0], [1, 2])


def test_dictionary_colors_use_bin_upper_bounds(adata):
    ax = pr.pl.n_var_per_group(
        adata,
        "condition",
        color_scheme={1: "blue", 2: "green", 3: "red"},
        show=False,
    )
    assert ax.containers[0][0].get_facecolor() == (1, 0, 0, 1)
    assert ax.containers[-1][0].get_facecolor() == (0, 0, 1, 1)
    percent = pr.pl.n_var_per_group(
        adata,
        "condition",
        stat="percent",
        bins=(0, 0.5, 1),
        color_scheme={0.5: "blue", 1: "red"},
        show=False,
    )
    assert percent.containers[0][0].get_facecolor() == (1, 0, 0, 1)
    assert percent.containers[-1][0].get_facecolor() == (0, 0, 1, 1)

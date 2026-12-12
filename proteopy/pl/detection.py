"""Plots of the number of samples detecting each peptide or protein."""

import warnings
from collections.abc import Callable, Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, to_rgba
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy import sparse

from proteopy._parameter_resolvers import _resolve_min_fraction
from proteopy.pl._resolvers import _default_label_order
from proteopy.utils.anndata import check_proteodata
from proteopy.utils.functools import partial_with_docsig
from proteopy.utils.matplotlib import _resolve_color_scheme


def _as_list(value, name: str) -> list:
    """Accept one-dimensional sequences, including numpy/pandas ones."""
    if not isinstance(value, (Sequence, np.ndarray, pd.Index, pd.Series)):
        raise TypeError(f"`{name}` must be a sequence.")
    if isinstance(value, (str, bytes)):
        raise TypeError(f"`{name}` must be a sequence, not a string.")
    if getattr(value, "ndim", 1) != 1:
        raise ValueError(f"`{name}` must be one-dimensional.")
    result = list(value)
    if not result:
        raise ValueError(f"`{name}` must not be empty.")
    return result


def _validate_options(
    group_key,
    level,
    bar_mode,
    stat,
    flags,
    figsize,
    ylabel,
    xlabel_rotation,
    save,
    ax,
) -> None:
    """Validate plotting options before creating any artists."""
    if not isinstance(group_key, str):
        raise TypeError("`group_key` must be a string.")
    if not group_key:
        raise ValueError("`group_key` must not be empty.")
    for name, value, choices in (
        ("level", level, (None, "peptide", "protein")),
        ("bar_mode", bar_mode, ("stacked", "grouped")),
        ("stat", stat, ("count", "percent")),
    ):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"`{name}` must be a string or None.")
        if value not in choices:
            raise ValueError(f"`{name}` must be one of {choices}.")
    for name, value in flags.items():
        if not isinstance(value, bool):
            raise TypeError(f"`{name}` must be a bool.")
    dimensions = _as_list(figsize, "figsize")
    if len(dimensions) != 2 or any(
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
        for value in dimensions
    ):
        raise ValueError("`figsize` must contain two positive finite numbers.")
    if (
        isinstance(xlabel_rotation, bool)
        or not isinstance(xlabel_rotation, Real)
        or not np.isfinite(xlabel_rotation)
    ):
        raise ValueError("`xlabel_rotation` must be a finite number.")
    if ylabel is not None and not isinstance(ylabel, str):
        raise TypeError("`ylabel` must be a string or None.")
    if save is not None and not isinstance(save, (str, Path)):
        raise TypeError("`save` must be a string, Path or None.")
    if ax is not None and not isinstance(ax, Axes):
        raise TypeError("`ax` must be a Matplotlib Axes or None.")


def _resolve_groups(series: pd.Series, order) -> tuple[list, list, int]:
    """Resolve observed groups, masks, and the full-data sample scale."""
    available = _default_label_order(series)
    if not available:
        raise ValueError("`group_key` must have a non-missing group label.")
    masks = [
        series.eq(group).fillna(False).to_numpy(dtype=bool)
        for group in available
    ]
    max_size = max(int(mask.sum()) for mask in masks)
    if order is None:
        return available, masks, max_size
    selected = [order] if isinstance(order, str) else _as_list(order, "order")
    index = pd.Index(selected)
    if not index.is_unique:
        raise ValueError("`order` must not contain duplicate groups.")
    positions = pd.Index(available).get_indexer(index)
    if (positions < 0).any():
        unknown = index[positions < 0].tolist()
        raise ValueError(f"Unknown group(s) in `order`: {unknown}.")
    return selected, [masks[i] for i in positions], max_size


def _resolve_bins(bins, stat: str, max_size: int, shown_size: int) -> list:
    """Return ascending edges, including the implicit count-mode zero."""
    if bins is None:
        return (
            list(range(max_size + 1))
            if stat == "count"
            else [0, 0.25, 0.5, 0.75, 1]
        )
    values = _as_list(bins, "bins")
    if stat == "count":
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            for value in values
        ):
            raise TypeError("Count `bins` must contain positive integers.")
        values = [int(value) for value in values]
        if values[0] <= 0:
            raise ValueError("Count `bins` must contain positive integers.")
        if values[-1] < shown_size:
            raise ValueError(
                "Count `bins` must cover the largest displayed group "
                f"({shown_size} samples)."
            )
        values = [0, *values]
    else:
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            for value in values
        ):
            raise TypeError("Percent `bins` must contain numeric fractions.")
        values = [float(value) for value in values]
        if not all(np.isfinite(value) and 0 <= value <= 1 for value in values):
            raise ValueError("Percent `bins` must be finite and in [0, 1].")
        if values[0] != 0 or values[-1] != 1:
            raise ValueError("Percent `bins` must start at 0 and end at 1.")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError("`bins` must be strictly increasing.")
    return values


def _bin_labels(edges: list, stat: str) -> list[str]:
    """Label bins from highest to lowest sample detection."""
    labels = []
    for lower, upper in zip(edges, edges[1:]):
        if stat == "percent":
            label = (
                f"Detected in >{100 * lower:g}\N{EN DASH}"
                f"{100 * upper:g}% of samples"
            )
        elif upper == lower + 1:
            unit = "sample" if upper == 1 else "samples"
            label = f"Detected in {upper} {unit}"
        else:
            label = f"Detected in {lower + 1}\N{EN DASH}{upper} samples"
        labels.append(label)
    return labels[::-1]


def _protein_detections(
    detected: np.ndarray, proteins: pd.Series
) -> np.ndarray:
    """OR peptide detections within each protein and sample."""
    codes, labels = pd.factorize(proteins, sort=False)
    result = np.zeros((detected.shape[0], len(labels)), dtype=bool)
    np.logical_or.at(result, (slice(None), codes), detected)
    return result


def _count_bins(
    detected: np.ndarray,
    masks: list,
    edges: list,
    stat: str,
) -> tuple[np.ndarray, list, np.ndarray]:
    """Count positive ID detections in right-closed bins per group."""
    sizes = np.asarray([int(mask.sum()) for mask in masks])
    counts = []
    positives = []
    for mask, size in zip(masks, sizes):
        frequencies = detected[mask].sum(axis=0)
        frequencies = frequencies[frequencies > 0]
        positives.append(frequencies)
        bounds = (
            [_resolve_min_fraction(float(edge), int(size)) for edge in edges]
            if stat == "percent"
            else edges
        )
        counts.append(
            [
                np.count_nonzero(
                    (frequencies > lower) & (frequencies <= upper)
                )
                for lower, upper in zip(bounds, bounds[1:])
            ][::-1]
        )
    return np.asarray(counts, dtype=int), positives, sizes


def _percentages(counts: np.ndarray) -> np.ndarray:
    """Normalize bin counts within each group, keeping empty groups zero."""
    totals = counts.sum(axis=1, keepdims=True)
    return 100 * np.divide(
        counts,
        totals,
        out=np.zeros_like(counts, dtype=float),
        where=totals > 0,
    )


def _summary_rows(frequencies: np.ndarray, fractions: np.ndarray) -> list:
    """Summarize sample detections among positive group-ID pairs."""
    rows = []
    for name, values in (
        ("detected_samples", frequencies),
        ("fraction_samples_detected", fractions),
    ):
        stats = pd.Series(values, dtype=float).agg(
            ["count", "mean", "std", "median", "min", "max"]
        )
        rows.append({"metric": name, **stats.to_dict()})
    return rows


def _print_detection_stats(
    groups: list,
    sizes: np.ndarray,
    positives: list,
    counts: np.ndarray,
    labels: list,
    group_key: str,
) -> None:
    """Print global, per-group, and bin tables without transforming input."""
    fractions = [values / size for values, size in zip(positives, sizes)]
    global_rows = _summary_rows(
        np.concatenate(positives),
        np.concatenate(fractions),
    )
    group_rows = []
    for group, size, values, fracs in zip(groups, sizes, positives, fractions):
        group_rows.extend(
            {"group": group, "n_samples": size, **row}
            for row in _summary_rows(values, fracs)
        )
    percentages = _percentages(counts)
    bin_rows = [
        {"group": group, "bin": label, "n_ids": count, "percent": percent}
        for group, values, percents in zip(groups, counts, percentages)
        for label, count, percent in zip(labels, values, percents)
    ]
    for heading, rows in (
        ("Global:", global_rows),
        (f"\nPer {group_key}:", group_rows),
        ("\nBins:", bin_rows),
    ):
        print(heading)
        print(pd.DataFrame(rows).to_string(index=False, float_format="%.1f"))


def _draw_bars(
    ax: Axes,
    counts: np.ndarray,
    stat: str,
    bar_mode: str,
    labels: list,
    colors: list,
) -> None:
    """Draw every configured bin, reserving empty grouped positions."""
    had_data = ax.has_data()
    values = _percentages(counts) if stat == "percent" else counts
    x = np.arange(len(counts))
    bottom = np.zeros(len(counts))
    width = 0.8 if bar_mode == "stacked" else 0.8 / len(labels)
    handles = []
    legend_labels = []
    for index, (label, color) in enumerate(zip(labels, colors)):
        positions = (
            x if bar_mode == "stacked" else x - 0.4 + width * (index + 0.5)
        )
        bars = ax.bar(
            positions,
            values[:, index],
            width=width,
            color=color,
            bottom=bottom if bar_mode == "stacked" else None,
        )
        if counts[:, index].any():
            handles.append(bars)
            legend_labels.append(label)
        if bar_mode == "stacked":
            bottom += values[:, index]
    if handles:
        ax.legend(
            handles, legend_labels, loc="upper left", bbox_to_anchor=(1, 1)
        )
    if stat == "percent":
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if not counts.any() and not had_data:
        ax.set_ylim(0, 100 if stat == "percent" else 1)


def n_var_per_group(
    adata: ad.AnnData,
    group_key: str,
    *,
    level: str | None = None,
    bar_mode: str = "stacked",
    stat: str = "count",
    bins: Sequence[int | float] | None = None,
    zero_to_na: bool = False,
    show_n_samples: bool = True,
    order: Sequence[Any] | str | None = None,
    color_scheme: str | dict | Sequence | Colormap | Callable | None = None,
    print_stats: bool = False,
    verbose: bool = False,
    figsize: tuple[float, float] = (6, 4),
    ylabel: str | None = None,
    xlabel_rotation: float = 90,
    show: bool = True,
    save: str | Path | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot IDs by the number or fraction of samples detecting them.

    Each group contains distinct peptide or protein IDs partitioned by
    how many samples detect them. IDs detected in no samples of a group
    are excluded. Bins run from highest to lowest detection: bottom to
    top for stacked bars, left to right for grouped bars.

    Parameters
    ----------
    adata : AnnData
        Proteodata containing sample-by-variable values in ``.X``.
    group_key : str
        Required column in ``adata.obs`` defining sample groups.
        Missing group labels and unused categories are excluded.
    level : {None, 'peptide', 'protein'}
        Counting level. None uses peptides for peptide-level data and
        proteins for protein-level data. Protein counting from peptides
        detects a protein when any of its peptides is detected in that
        sample, even if different peptides supply evidence in different
        samples. Peptides cannot be counted from protein-level data.
    bar_mode : {'stacked', 'grouped'}
        Stack detection bins or draw them side by side within each group.
    stat : {'count', 'percent'}
        Count distinct IDs, or show percentages of each group's total
        detected IDs. Percentages across bins sum to 100 for a nonempty
        group, also when bars are grouped. Groups without detections
        retain zero-height bars.
    bins : sequence of int or float or None
        With ``stat='count'``, positive integer upper bounds with an
        implicit lower bound of zero. For example, ``(1, 3, 4, 5)`` means
        1, 2-3, 4, and 5 detected samples. Bounds must cover the largest
        displayed group's sample count. None uses every count up to the
        largest observed group size, before ``order`` subsetting.

        With ``stat='percent'``, strictly increasing fractional edges
        spanning 0 to 1. None uses ``(0, 0.25, 0.5, 0.75, 1)``. Each edge
        is resolved to ``floor(edge * n_samples)`` separately per group;
        the denominator includes every sample in that group, including
        samples without detections. Intervals are lower-exclusive and
        upper-inclusive. Exactly 1 belongs to the last interval. Bounds
        rounding to zero do not include undetected IDs: zero detections
        are always excluded. Repeated resolved edges produce empty bins.
    zero_to_na : bool
        Treat zeros as missing for detection counting. Otherwise every
        non-missing value, including zero or a negative value, is a
        detection. The input matrix is never changed.
    show_n_samples : bool
        Append the sample count of each group to its tick label.
    order : sequence or str or None
        Exact ordering and subsetting of observed group labels. A string
        selects one group. Duplicates and unknown groups are rejected.
        Otherwise, the annotation's observed category order is used,
        or lexicographic order of string-coerced labels. Store the column
        as an ordered Categorical to control its default order.
    color_scheme : str, dict, sequence, Colormap, callable or None
        Colors resolved over all configured bin upper bounds in descending
        order, including empty bins. Dictionary keys are upper bounds:
        integers for counts, fractions for percentages. None uses the
        Matplotlib color cycle. Empty bins retain their colors and grouped
        positions, but globally empty bins are omitted from the legend.
    print_stats : bool
        Print global and per-group summaries of positive sample-detection
        counts and fractions, followed by bin counts and percentages.
        Global summaries pool group-ID pairs; an ID can occur in several
        groups. Standard deviations use the sample definition (ddof=1).
    verbose : bool
        Report the matrix, resolved counting level, grouping column, and
        save destination.
    figsize : tuple of float
        Figure width and height in inches when creating new axes.
    ylabel : str or None
        Override the descriptive y-axis label.
    xlabel_rotation : float
        Rotation in degrees applied to sample-group tick labels.
    show : bool
        Call ``plt.show()`` after plotting.
    save : str or Path or None
        Save the axes' figure to this path.
    ax : Axes or None
        Draw on this exact axes without clearing existing artists, or
        create a new figure and axes when None.

    Returns
    -------
    Axes
        The axes used, including when showing or saving. Add titles and
        other styling through this object.

    Warns
    -----
    UserWarning
        If sparse ``.X`` is densified for computation.

    Examples
    --------
    Create peptide-level data with two sample groups. The first two
    peptides map to the same protein, and NaN marks a missing value.

    >>> import anndata as ad
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import pandas as pd
    >>> import proteopy as pr
    >>> samples = ["s1", "s2", "s3", "s4", "s5"]
    >>> peptides = ["pep1", "pep2", "pep3"]
    >>> obs = pd.DataFrame(
    ...     {
    ...         "sample_id": samples,
    ...         "condition": ["Control"] * 2 + ["Treatment"] * 3,
    ...     },
    ...     index=samples,
    ... )
    >>> var = pd.DataFrame(
    ...     {"peptide_id": peptides, "protein_id": ["P1", "P1", "P2"]},
    ...     index=peptides,
    ... )
    >>> adata = ad.AnnData(
    ...     X=np.array([
    ...         [8, np.nan, 3],
    ...         [np.nan, 7, np.nan],
    ...         [9, np.nan, 4],
    ...         [6, 5, 5],
    ...         [np.nan, 4, 6],
    ...     ]),
    ...     obs=obs,
    ...     var=var,
    ... )

    The generic function uses the input level. The peptide shortcut
    selects that level explicitly.

    >>> ax = pr.pl.n_var_per_group(adata, "condition", show=False)
    >>> ax.get_ylabel()
    'Number of detected peptides'
    >>> plt.close(ax.figure)
    >>> ax = pr.pl.n_peptides_per_group(adata, "condition", show=False)
    >>> ax.get_ylabel()
    'Number of detected peptides'
    >>> plt.close(ax.figure)

    Compare percentages of detected proteins using fractional bins:

    >>> ax = pr.pl.n_proteins_per_group(
    ...     adata,
    ...     "condition",
    ...     bar_mode="grouped",
    ...     stat="percent",
    ...     bins=(0, 0.5, 1),
    ...     show=False,
    ... )
    >>> ax.get_ylabel()
    'Detected proteins within group (%)'
    >>> plt.close(ax.figure)
    """
    valid, data_level = check_proteodata(adata)
    _validate_options(
        group_key,
        level,
        bar_mode,
        stat,
        {
            "zero_to_na": zero_to_na,
            "show_n_samples": show_n_samples,
            "print_stats": print_stats,
            "verbose": verbose,
            "show": show,
        },
        figsize,
        ylabel,
        xlabel_rotation,
        save,
        ax,
    )
    if not valid or adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("Cannot plot an empty observation or variable axis.")
    if group_key not in adata.obs.columns:
        raise KeyError(f"Column '{group_key}' not found in adata.obs.")
    if level == "peptide" and data_level == "protein":
        raise ValueError("Cannot count peptides from protein-level data.")
    level = data_level if level is None else level
    groups, masks, max_size = _resolve_groups(adata.obs[group_key], order)
    edges = _resolve_bins(
        bins,
        stat,
        max_size,
        max(int(mask.sum()) for mask in masks),
    )
    labels = _bin_labels(edges, stat)
    upper_bounds = edges[1:][::-1]
    bin_order = _default_label_order(
        pd.Series(
            pd.Categorical(
                upper_bounds,
                categories=upper_bounds,
                ordered=True,
            )
        )
    )
    colors = _resolve_color_scheme(color_scheme, bin_order)
    colors = (
        [to_rgba(color) for color in colors]
        if colors
        else ["0.5"] * len(labels)
    )

    # -- Compute detections on a dense matrix without changing AnnData
    matrix = adata.X
    if sparse.issparse(matrix):
        warnings.warn(
            "Sparse `adata.X` is being densified for "
            "sample-detection counting.",
            UserWarning,
            stacklevel=2,
        )
        matrix = matrix.toarray()
    values = np.asarray(matrix)
    detected = ~np.isnan(values)
    if zero_to_na:
        detected &= values != 0
    if level == "protein" and data_level == "peptide":
        detected = _protein_detections(detected, adata.var["protein_id"])
    counts, positives, sizes = _count_bins(detected, masks, edges, stat)
    if verbose:
        print(
            f"Using adata.X to count {level} IDs by adata.obs['{group_key}'] "
            f"across {len(groups)} groups."
        )
    if print_stats:
        _print_detection_stats(
            groups, sizes, positives, counts, labels, group_key
        )

    # -- Draw on the requested axes
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    _draw_bars(ax, counts, stat, bar_mode, labels, colors)
    tick_labels = [
        f"{group}\n(n={size})" if show_n_samples else str(group)
        for group, size in zip(groups, sizes)
    ]
    ax.set_xticks(
        np.arange(len(groups)), tick_labels, rotation=xlabel_rotation
    )
    ax.set_xlabel(group_key)
    if ylabel is None:
        ylabel = (
            f"Number of detected {level}s"
            if stat == "count"
            else f"Detected {level}s within group (%)"
        )
    ax.set_ylabel(ylabel)
    if save is not None:
        ax.figure.savefig(save, dpi=300, bbox_inches="tight")
        if verbose:
            print(f"Saved figure to {save}.")
    if show:
        plt.show()
    return ax


n_peptides_per_group = partial_with_docsig(
    n_var_per_group,
    level="peptide",
    docstr_header="""\
Plot distinct peptides by the samples detecting them within each group.

Requires peptide-level proteodata. Bins are drawn in descending sample
detection order, stacked or grouped.""",
)

n_proteins_per_group = partial_with_docsig(
    n_var_per_group,
    level="protein",
    docstr_header="""\
Plot distinct proteins by the samples detecting them within each group.

Accepts protein- or peptide-level proteodata. For peptide data, any
detected peptide makes its protein detected in that sample. Bins are
drawn in descending sample detection order, stacked or grouped.""",
)

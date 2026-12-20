"""Shared verbose output for ``pp`` filtering functions."""

import numpy as np
from anndata import AnnData

from proteopy.utils.anndata import is_proteodata


_ROW_LABELS = ("Before:", "Removed:", "After:")


def _count_entities(
    adata: AnnData,
    mask: np.ndarray | None,
    axis: str,
) -> dict[str, int]:
    """Count samples, peptides or proteins, optionally within ``mask``."""
    if axis == "obs":
        n_obs = adata.n_obs if mask is None else int(mask.sum())
        return {"samples": n_obs}

    var = adata.var if mask is None else adata.var.loc[mask]
    level = is_proteodata(adata)[1]
    if level == "peptide":
        return {
            "peptides": len(var),
            "proteins": int(var["protein_id"].nunique()),
        }
    if level == "protein":
        return {"proteins": len(var)}
    return {"variables": len(var)}


def _format_filter_summary(
    before: dict[str, int],
    after: dict[str, int],
) -> str:
    """
    Format entity counts as an aligned Before/Removed/After table.

    Parameters
    ----------
    before : dict[str, int]
        Entity name to count before filtering. The dict order sets
        the column order.
    after : dict[str, int]
        Entity name to count after filtering. Must have the same keys
        as ``before``.

    Returns
    -------
    str
        Multi-line table. Counts are right-aligned with thousands
        separators; the removed percentage follows the removed count in
        its own field so that all count columns stay aligned.
    """
    if list(before) != list(after):
        raise ValueError(
            "`before` and `after` must have the same entities in the "
            f"same order, got {list(before)} and {list(after)}."
        )

    label_width = max(len(label) for label in _ROW_LABELS)
    header = [" " * label_width]
    rows = [[label.ljust(label_width)] for label in _ROW_LABELS]

    for name in before:
        n_before = before[name]
        n_after = after[name]
        n_removed = n_before - n_after
        pct = 100 * n_removed / n_before if n_before else 0.0

        numbers = [f"{n:,}" for n in (n_before, n_removed, n_after)]
        pcts = ["", f"  ({pct:.2f}%)", ""]
        num_width = max(len(name), *(len(n) for n in numbers))
        pct_width = max(len(p) for p in pcts)

        header.append(name.rjust(num_width) + " " * pct_width)
        for row, number, pct_str in zip(rows, numbers, pcts):
            row.append(number.rjust(num_width) + pct_str.ljust(pct_width))

    lines = [header] + rows
    return "\n".join("  ".join(cells).rstrip() for cells in lines)


def _validate_filter_summary_input(
    before: AnnData,
    mask,
    axis: str,
) -> np.ndarray:
    """
    Validate ``_print_filter_summary`` inputs and return the mask as a
    1-D boolean ``np.ndarray``.
    """
    if axis not in ("obs", "var"):
        raise ValueError(f"`axis` must be 'obs' or 'var', got {axis!r}.")
    mask = np.asarray(mask)
    if mask.dtype != bool:
        raise TypeError(f"`mask` must have a boolean dtype, got {mask.dtype}.")
    n_axis_attr = "n_obs" if axis == "obs" else "n_vars"
    expected = getattr(before, n_axis_attr)
    if mask.ndim != 1 or mask.shape[0] != expected:
        raise ValueError(
            f"`mask` must be 1-dimensional with length {expected} "
            f"(adata.{n_axis_attr}), got shape {mask.shape}."
        )
    return mask


def _print_filter_summary(
    before: AnnData,
    mask,
    axis: str,
) -> None:
    """
    Print a Before/Removed/After summary for a filtering step.

    Call it before subsetting, so the result is the same whether the
    filter runs in place or returns a copy.

    Parameters
    ----------
    before : AnnData
        The AnnData before filtering.
    mask : array-like of bool
        Entries along ``axis`` that are kept, as a 1-D sequence with a
        boolean dtype (list, tuple, ``np.ndarray``, ``pd.Series``,
        ``pd.Index``). It is read by position; a Series index is
        ignored.
    axis : {"obs", "var"}
        Axis that is filtered. ``"obs"`` reports samples. ``"var"``
        reports peptides and proteins for peptide-level data and
        proteins for protein-level data.

    Examples
    --------
    >>> _print_filter_summary(before=adata, mask=keep_mask, axis="var")
             peptides            proteins
    Before:    50,000               5,000
    Removed:    1,000  (2.00%)        100  (2.00%)
    After:     49,000               4,900
    """
    mask = _validate_filter_summary_input(before, mask, axis)

    counts_before = _count_entities(before, None, axis)
    counts_after = _count_entities(before, mask, axis)
    print(_format_filter_summary(counts_before, counts_after))

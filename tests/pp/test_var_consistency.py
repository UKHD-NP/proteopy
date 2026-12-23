import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from proteopy.pp.var_consistency import filter_by_var_consistency
from proteopy.pp._verbose import _format_filter_summary


def _make_scored_adata() -> AnnData:
    """2 obs × 4 proteins with a consistency score; one score is NaN."""
    obs_names = ["s0", "s1"]
    var_names = [f"P{i}" for i in range(4)]
    obs = pd.DataFrame({"sample_id": obs_names}, index=obs_names)
    var = pd.DataFrame(
        {
            "protein_id": var_names,
            "replicate_corr_min": [0.9, 0.1, np.nan, 0.5],
        },
        index=var_names,
    )
    return AnnData(X=np.ones((2, 4)), obs=obs, var=var)


@pytest.mark.parametrize(
    "remove_na, n_after",
    [(True, 2), (False, 3)],
)
def test_filter_by_var_consistency_verbose(remove_na, n_after, capsys):
    adata = _make_scored_adata()
    filter_by_var_consistency(
        adata,
        threshold=0.5,
        remove_na=remove_na,
        verbose=True,
    )
    assert (
        capsys.readouterr().out
        == _format_filter_summary(
            {"proteins": 4},
            {"proteins": n_after},
        )
        + "\n"
    )


def test_filter_by_var_consistency_verbose_false(capsys):
    adata = _make_scored_adata()
    filter_by_var_consistency(adata, threshold=0.5)
    assert capsys.readouterr().out == ""

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import proteopy as pr

NAN = np.nan


def _make_adata(X, groups=None, level="protein", dtype=float):
    X = np.asarray(X, dtype=dtype)
    n_obs, n_var = X.shape
    obs_names = [f"S{i}" for i in range(n_obs)]
    var_names = [f"F{i}" for i in range(n_var)]
    obs = pd.DataFrame({"sample_id": obs_names}, index=obs_names)
    if groups is not None:
        obs["patient_id"] = groups
    var = pd.DataFrame({"protein_id": var_names}, index=var_names)
    if level == "peptide":
        var["peptide_id"] = var_names
        var["protein_id"] = ["P1"] * (n_var - 1) + ["P2"]
    return ad.AnnData(X=X, obs=obs, var=var)


def _example():
    X = [[20, 30], [22, 28], [30, 20], [32, 18]]
    return _make_adata(X, ["P1", "P1", "P2", "P2"])


def test_manual_example():
    adata = _example()
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    expected = np.array([[-1, 1], [1, -1], [-1, 1], [1, -1]], dtype=float)
    np.testing.assert_allclose(adata.X, expected)


def test_group_by_none_centers_globally():
    adata = _example()
    pr.pp.normalize_center_vars(adata)

    np.testing.assert_allclose(adata.X.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(
        adata.X[:, 0], [-6, -4, 4, 6]
    )


def test_zero_mean_within_groups_ignoring_nan():
    X = [[1, NAN, 5], [3, 4, NAN], [10, 7, 2], [12, NAN, 4], [20, 1, 1]]
    groups = ["a", "a", "b", "b", "b"]
    adata = _make_adata(X, groups)
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    df = pd.DataFrame(adata.X).groupby(groups).mean()
    np.testing.assert_allclose(df.to_numpy(), 0, atol=1e-12)


def test_preserves_within_group_differences_and_mask():
    rng = np.random.default_rng(0)
    X = rng.normal(20, 3, size=(6, 4))
    X[1, 2] = NAN
    X[4, 0] = NAN
    groups = ["a", "a", "a", "b", "b", "b"]
    adata = _make_adata(X, groups)
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    np.testing.assert_array_equal(np.isnan(adata.X), np.isnan(X))
    np.testing.assert_allclose(
        adata.X[0] - adata.X[2], X[0] - X[2], equal_nan=True
    )
    np.testing.assert_allclose(
        adata.X[3] - adata.X[5], X[3] - X[5], equal_nan=True
    )


def test_invariant_to_group_feature_constants():
    rng = np.random.default_rng(1)
    X = rng.normal(20, 3, size=(6, 3))
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    shifted = X.copy()
    shifted[groups == "b"] += np.array([5.0, -3.0, 11.0])

    res = []
    for mat in (X, shifted):
        adata = _make_adata(mat, groups)
        pr.pp.normalize_center_vars(adata, group_by="patient_id")
        res.append(adata.X)

    np.testing.assert_allclose(res[0], res[1])


def test_missing_feature_group_combinations_stay_nan():
    X = [[1, NAN, NAN], [3, NAN, 2], [10, 7, NAN], [12, 9, NAN]]
    adata = _make_adata(X, ["a", "a", "b", "b"])
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    assert np.isnan(adata.X[:2, 1]).all()
    assert np.isnan(adata.X[2:, 2]).all()
    offsets = adata.uns["centering_factors"]["offsets"]
    assert np.isnan(offsets.loc["a", "F1"])
    assert np.isnan(offsets.loc["b", "F2"])


def test_all_missing_feature_stays_nan_without_warning():
    adata = _make_adata(
        [[1, NAN], [3, NAN], [10, NAN], [12, NAN]], ["a", "a", "b", "b"]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pr.pp.normalize_center_vars(adata, group_by="patient_id")

    assert np.isnan(adata.X[:, 1]).all()


def test_singleton_group_and_single_observed_value_become_zero():
    X = [[5, 1], [9, NAN], [10, 7], [12, 9]]
    adata = _make_adata(X, ["solo", "solo2", "b", "b"])
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    np.testing.assert_allclose(adata.X[0], [0, 0])
    assert adata.X[1, 0] == 0 and np.isnan(adata.X[1, 1])


def test_constant_feature_and_unequal_group_sizes():
    X = [[7, 1], [7, 2], [7, 6], [7, 9], [7, 10]]
    adata = _make_adata(X, ["a", "a", "b", "b", "b"])
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    np.testing.assert_allclose(adata.X[:, 0], 0)
    np.testing.assert_allclose(
        adata.X[:, 1], [-0.5, 0.5, 6 - 25 / 3, 9 - 25 / 3, 10 - 25 / 3]
    )


def test_integer_input_gives_float_and_keeps_zeros():
    adata = _make_adata([[0, 4], [2, 6], [1, 1], [3, 3]],
                        ["a", "a", "b", "b"], dtype=int)
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    assert adata.X.dtype.kind == "f"
    np.testing.assert_allclose(
        adata.X, [[-1, -1], [1, 1], [-1, -1], [1, 1]]
    )

    # a genuine zero is a value, not a missing entry
    adata = _make_adata([[0.0, 1.0], [4.0, 3.0]], ["a", "a"])
    pr.pp.normalize_center_vars(adata, group_by="patient_id")
    np.testing.assert_allclose(adata.X, [[-2, -1], [2, 1]])


def test_global_mean_target():
    adata = _example()
    pr.pp.normalize_center_vars(
        adata, group_by="patient_id", target="global_mean"
    )

    # sample-weighted global mean is 26 / 24 for the two features
    np.testing.assert_allclose(
        adata.X, [[25, 25], [27, 23], [25, 25], [27, 23]]
    )
    factors = adata.uns["centering_factors"]
    np.testing.assert_allclose(factors["global_mean"], [26, 24])
    np.testing.assert_allclose(
        factors["offsets"].loc["P1"], [21 - 26, 29 - 24]
    )


def test_global_mean_is_sample_weighted_with_nan():
    X = [[10, 1], [12, 3], [20, NAN], [30, NAN], [40, NAN]]
    adata = _make_adata(X, ["a", "a", "b", "b", "b"])
    pr.pp.normalize_center_vars(
        adata, group_by="patient_id", target="global_mean"
    )

    np.testing.assert_allclose(
        adata.uns["centering_factors"]["global_mean"], [22.4, 2.0]
    )


@pytest.mark.parametrize("bad", ["patient", "other"])
def test_invalid_group_by_column(bad):
    adata = _example()
    with pytest.raises(KeyError, match=bad):
        pr.pp.normalize_center_vars(adata, group_by=bad)


def test_missing_group_labels_raise():
    adata = _example()
    adata.obs["patient_id"] = [np.nan if i == 0 else "P" for i in range(4)]
    with pytest.raises(ValueError, match="NaN"):
        pr.pp.normalize_center_vars(adata, group_by="patient_id")


def test_invalid_target_and_key_added():
    adata = _example()
    with pytest.raises(ValueError, match="target"):
        pr.pp.normalize_center_vars(adata, target="median")
    with pytest.raises(ValueError, match="key_added"):
        pr.pp.normalize_center_vars(adata, key_added="")


def test_linear_scale_requires_force():
    adata = _make_adata(
        [[1e6, 5e5], [2e6, 4e5], [3e6, 9e5], [1e5, 2e6]],
        ["a", "a", "b", "b"],
    )
    with pytest.raises(ValueError, match="log-transformed"):
        pr.pp.normalize_center_vars(adata, group_by="patient_id")

    pr.pp.normalize_center_vars(adata, group_by="patient_id", force=True)
    np.testing.assert_allclose(adata.X[:2].mean(axis=0), 0, atol=1e-6)


def test_inplace_and_copy_behaviour():
    adata = _example()
    X_orig = adata.X.copy()
    out, offsets = pr.pp.normalize_center_vars(
        adata, group_by="patient_id", inplace=False
    )

    np.testing.assert_array_equal(adata.X, X_orig)
    assert "centering_factors" not in adata.uns
    np.testing.assert_allclose(out.X[0], [-1, 1])
    pd.testing.assert_frame_equal(
        offsets, out.uns["centering_factors"]["offsets"]
    )

    assert pr.pp.normalize_center_vars(adata, group_by="patient_id") is None
    np.testing.assert_allclose(adata.X, out.X)


def test_preserves_order_and_metadata():
    adata = _example()
    adata.obs["batch"] = ["x", "y", "x", "y"]
    adata.var["note"] = ["n1", "n2"]
    adata.uns["other"] = {"keep": 1}
    obs, var = adata.obs.copy(), adata.var.copy()
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    pd.testing.assert_frame_equal(adata.obs, obs)
    pd.testing.assert_frame_equal(adata.var, var)
    assert adata.uns["other"] == {"keep": 1}


def test_peptide_level_data():
    adata = _make_adata(
        [[20, 30, 1], [22, 28, 3], [30, 20, 5], [32, 18, 9]],
        ["P1", "P1", "P2", "P2"],
        level="peptide",
    )
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    np.testing.assert_allclose(
        adata.X, [[-1, 1, -1], [1, -1, 1], [-1, 1, -2], [1, -1, 2]]
    )


def test_does_not_overwrite_normalize_median_factors():
    adata = _make_adata(
        [[20, 30, 25], [22, 28, 26], [30, 20, 21], [32, 18, 24]],
        ["P1", "P1", "P2", "P2"],
    )
    pr.pp.normalize_median(adata, group_by="patient_id")
    pr.pp.normalize_center_vars(adata, group_by="patient_id")

    assert isinstance(adata.uns["normalization_factors"], pd.DataFrame)
    assert isinstance(adata.uns["centering_factors"], dict)


def test_sparse_input_warns_and_matches_dense():
    dense = _example()
    pr.pp.normalize_center_vars(dense, group_by="patient_id")

    sp = _example()
    sp.X = sparse.csr_matrix(sp.X)
    with pytest.warns(UserWarning, match="densified"):
        pr.pp.normalize_center_vars(sp, group_by="patient_id")

    assert not sparse.issparse(sp.X)
    np.testing.assert_allclose(sp.X, dense.X)


@pytest.mark.parametrize("target", ["zero", "global_mean"])
def test_factors_survive_h5ad_roundtrip(tmp_path, target):
    adata = _example()
    pr.pp.normalize_center_vars(adata, group_by="patient_id", target=target)
    path = tmp_path / "centered.h5ad"
    adata.write_h5ad(path)
    back = ad.read_h5ad(path)

    factors = back.uns["centering_factors"]
    pd.testing.assert_frame_equal(
        factors["offsets"],
        adata.uns["centering_factors"]["offsets"],
        check_names=False,
    )
    assert factors["target"] == target
    assert factors["group_by"] == "patient_id"
    assert ("global_mean" in factors) == (target == "global_mean")


def test_verbose_output(capsys):
    pr.pp.normalize_center_vars(
        _example(), group_by="patient_id", verbose=True
    )
    out = capsys.readouterr().out
    assert "2 group(s)" in out
    assert "centering_factors" in out

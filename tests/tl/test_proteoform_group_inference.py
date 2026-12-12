"""Tests for ``pr.tl.proteoform_group_inference``.

The function is a thin dispatcher over the currently recommended
proteoform inference method. These tests check that it:

- validates its input
- selects the right method
- gives exactly the same result as running that method's individual
  ``pr.tl`` steps by hand (for ``"copf"``: correlations, dendrograms,
  clusters, scores)
- honours the shared ``inplace`` / ``verbose`` conventions
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import proteopy as pr

N_OBS = 12


# --------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------


@pytest.fixture
def peptide_adata():
    """Peptide-level data with one proteoform and one uniform protein.

    PROT_A carries two groups of three peptides with opposite profiles;
    PROT_B has six peptides sharing one profile. Peptide IDs are
    sequence-like because `pairwise_peptide_correlations` splits peptide
    pairs on underscores.
    """
    rng = np.random.default_rng(0)
    base = np.linspace(1.0, 10.0, N_OBS)
    profiles = {
        "PROT_A": [base] * 3 + [base[::-1]] * 3,
        "PROT_B": [base] * 6,
    }

    columns, var_rows = [], []
    for protein, protein_profiles in profiles.items():
        for i, profile in enumerate(protein_profiles):
            columns.append(profile + rng.normal(0, 0.3, N_OBS) + 20)
            var_rows.append(
                {
                    "peptide_id": f"{protein[-1]}PEPTIDE{'ACDEFG'[i]}K",
                    "protein_id": protein,
                }
            )

    var = pd.DataFrame(var_rows)
    var.index = var["peptide_id"].to_numpy()
    obs = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(N_OBS)],
            "batch": ["b1"] * (N_OBS // 2) + ["b2"] * (N_OBS // 2),
        }
    )
    obs.index = obs["sample_id"].to_numpy()
    return ad.AnnData(X=np.column_stack(columns), obs=obs, var=var)


def run_copf_steps(adata, batch_key=None, min_score=0.1, min_adj_pval=0.1):
    pr.tl.pairwise_peptide_correlations(adata, batch_key=batch_key)
    pr.tl.peptide_dendograms_by_correlation(
        adata, method="agglomerative-hierarchical-clustering"
    )
    pr.tl.peptide_clusters_from_dendograms(
        adata, n_clusters=2, min_peptides_per_cluster=2
    )
    pr.tl.proteoform_scores(
        adata,
        min_score=min_score,
        min_pval_adj=min_adj_pval,
        batch_key=batch_key,
    )


# --------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------


def test_protein_level_raises(peptide_adata):
    protein = peptide_adata[:, :1].copy()
    protein.var = pd.DataFrame({"protein_id": ["PROT_A"]}, index=["PROT_A"])
    with pytest.raises(ValueError, match="peptide-level"):
        pr.tl.proteoform_group_inference(protein)


def test_unknown_method_raises(peptide_adata):
    with pytest.raises(ValueError, match="Unknown method"):
        pr.tl.proteoform_group_inference(peptide_adata, method="foo")


def test_missing_batch_key_raises(peptide_adata):
    with pytest.raises(KeyError, match="batch_key"):
        pr.tl.proteoform_group_inference(peptide_adata, batch_key="missing")


@pytest.mark.parametrize("arg", ["min_score", "min_adj_pval"])
def test_non_numeric_threshold_raises(peptide_adata, arg):
    with pytest.raises(TypeError, match=arg):
        pr.tl.proteoform_group_inference(peptide_adata, **{arg: "0.1"})


@pytest.mark.parametrize("min_adj_pval", [0, -0.1, 1.5])
def test_min_adj_pval_out_of_range_raises(peptide_adata, min_adj_pval):
    with pytest.raises(ValueError, match="min_adj_pval"):
        pr.tl.proteoform_group_inference(
            peptide_adata,
            min_adj_pval=min_adj_pval,
        )


# --------------------------------------------------------------------
# Method dispatch
# --------------------------------------------------------------------


def test_default_method_is_copf(peptide_adata):
    expected = peptide_adata.copy()
    pr.tl.proteoform_group_inference(expected, method="copf")

    pr.tl.proteoform_group_inference(peptide_adata)

    pd.testing.assert_frame_equal(peptide_adata.var, expected.var)


# --------------------------------------------------------------------
# COPF integration: parity with the individual pr.tl steps
# --------------------------------------------------------------------


@pytest.mark.parametrize("batch_key", [None, "batch"])
def test_copf_matches_individual_steps(peptide_adata, batch_key):
    expected = peptide_adata.copy()
    run_copf_steps(expected, batch_key=batch_key)

    pr.tl.proteoform_group_inference(
        peptide_adata, method="copf", batch_key=batch_key
    )

    pd.testing.assert_frame_equal(peptide_adata.var, expected.var)
    pd.testing.assert_frame_equal(
        peptide_adata.uns["pairwise_peptide_correlations"],
        expected.uns["pairwise_peptide_correlations"],
    )
    assert ("pairwise_peptide_correlations_by_batch" in peptide_adata.uns) == (
        batch_key is not None
    )


def test_batch_specific_artefact_not_called_with_batch_key():
    """A split that exists in one batch only is not called when batches are
    modelled, whereas a split consistent across batches is."""
    rng = np.random.default_rng(1)
    n_per_batch, batches = 60, ["b1", "b2", "b3", "b4"]
    n_obs = n_per_batch * len(batches)
    batch = np.repeat(batches, n_per_batch)

    def noisy(latent):
        return latent + rng.normal(0, 0.3, n_obs) + 20

    latent1, latent2 = rng.normal(size=n_obs), rng.normal(size=n_obs)
    consistent = [noisy(lat) for lat in (latent1,) * 3 + (latent2,) * 3]
    artefact_split = np.where(batch == "b1", latent2, latent1)
    artefact = [noisy(lat) for lat in (latent1,) * 3 + (artefact_split,) * 3]

    columns, var_rows = [], []
    for protein, profiles in (("PROT_A", consistent), ("PROT_B", artefact)):
        for i, profile in enumerate(profiles):
            columns.append(profile + rng.normal(0, 0.3, n_obs))
            var_rows.append(
                {
                    "peptide_id": f"{protein[-1]}PEPTIDE{'ACDEFG'[i]}K",
                    "protein_id": protein,
                }
            )
    var = pd.DataFrame(var_rows)
    var.index = var["peptide_id"].to_numpy()
    obs = pd.DataFrame(
        {"sample_id": [f"s{i}" for i in range(n_obs)], "batch": batch}
    )
    obs.index = obs["sample_id"].to_numpy()
    adata = ad.AnnData(X=np.column_stack(columns), obs=obs, var=var)

    pr.tl.proteoform_group_inference(adata, batch_key="batch")

    is_pf = adata.var.groupby("protein_id")["is_proteoform"].first()
    assert is_pf["PROT_A"] == 1
    assert is_pf["PROT_B"] != 1


def _batch_effect_by_hand(adata, protein, batch_key):
    """Naive oracle for the batch-aware score of a two-cluster protein:
    per batch, mean within (smaller cluster mean) and across Pearson r on
    the COPF clusters; DerSimonian-Laird weights; back-transformed score."""
    var = adata.var[adata.var["protein_id"] == protein]
    clusters = var["cluster_id"]
    cluster_ids = sorted(c for c in clusters.unique() if c != 1000000)
    assert len(cluster_ids) == 2
    members = [list(clusters.index[clusters == c]) for c in cluster_ids]
    z_within, z_across, n_batch = [], [], []
    for batch in sorted(adata.obs[batch_key].unique()):
        sub = adata[adata.obs[batch_key] == batch, var.index]
        corr = pd.DataFrame(
            np.corrcoef(np.asarray(sub.X).T),
            index=var.index,
            columns=var.index,
        )
        within = []
        for peptides in members:
            values = []
            for i, a in enumerate(peptides):
                for b in peptides[i + 1 :]:
                    values.append(corr.loc[a, b])
            within.append(np.mean(values))
        across = []
        for a in members[0]:
            for b in members[1]:
                across.append(corr.loc[a, b])
        z_within.append(np.arctanh(min(within)))
        z_across.append(np.arctanh(np.mean(across)))
        n_batch.append(sub.n_obs)
    z_within, z_across = np.array(z_within), np.array(z_across)
    y = z_within - z_across
    w = np.array([(n - 3) / 2 for n in n_batch])
    k = len(y)
    y_fe = (w * y).sum() / w.sum()
    q = (w * (y - y_fe) ** 2).sum()
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    w_re = 1 / (1 / w + tau2)
    mu = (w_re * y).sum() / w_re.sum()
    se = 1 / np.sqrt(w_re.sum())
    zw = (w_re * z_within).sum() / w_re.sum()
    za = (w_re * z_across).sum() / w_re.sum()
    return {
        "proteoform_score": np.tanh(zw) - np.tanh(za),
        "proteoform_score_z": mu,
        "proteoform_score_se": se,
        "proteoform_score_dz": mu / se,
        "proteoform_score_tau2": tau2,
        "proteoform_score_k_batches": k,
    }


def test_batch_score_is_the_tested_effect(peptide_adata):
    """With batch_key, the reported score is the random-effects effect that
    the p-value tests (checked against a naive oracle); the pooled-matrix
    score is kept as a description."""
    pr.tl.proteoform_group_inference(peptide_adata, batch_key="batch")
    per_protein = peptide_adata.var.groupby("protein_id").first()
    row = per_protein.loc["PROT_A"]
    expected = _batch_effect_by_hand(peptide_adata, "PROT_A", "batch")
    for column, value in expected.items():
        assert np.isclose(row[column], value), column
    assert np.isclose(
        row["proteoform_score_dz"],
        row["proteoform_score_z"] / row["proteoform_score_se"],
    )
    assert {"proteoform_score_pooled", "proteoform_score_z_pooled"} <= set(
        peptide_adata.var.columns
    )


def _pooled_correlations_by_hand(adata, protein, batch_key):
    """Naive oracle for the batch-pooled correlations: per batch Pearson r,
    Fisher z, fixed-effects mean with weights n_b - 3, back-transformed."""
    var = adata.var[adata.var["protein_id"] == protein]
    peptides = sorted(var.index)
    expected = {}
    for i, a in enumerate(peptides):
        for b in peptides[i + 1 :]:
            z, w = [], []
            for batch in sorted(adata.obs[batch_key].unique()):
                sub = adata[adata.obs[batch_key] == batch]
                x = np.asarray(sub[:, a].X).ravel()
                y = np.asarray(sub[:, b].X).ravel()
                z.append(np.arctanh(np.corrcoef(x, y)[0, 1]))
                w.append(sub.n_obs - 3)
            z, w = np.array(z), np.array(w, dtype=float)
            z_fe = (w * z).sum() / w.sum()
            expected[(a, b)] = (
                np.tanh(z_fe),
                (w * (z - z_fe) ** 2).sum() / w.sum(),
            )
    return expected


def test_pooled_correlations_are_fixed_effects_mean(peptide_adata):
    """With batch_key, the pooled PCC is the back-transformed fixed-effects
    mean of the per-batch Fisher z (no heterogeneity penalty). Unequal
    batch sizes so that the weights matter."""
    peptide_adata.obs["batch"] = ["b1"] * 4 + ["b2"] * (N_OBS - 4)
    pr.tl.pairwise_peptide_correlations(peptide_adata, batch_key="batch")
    pooled = peptide_adata.uns["pairwise_peptide_correlations"]
    for protein in ["PROT_A", "PROT_B"]:
        expected = _pooled_correlations_by_hand(
            peptide_adata,
            protein,
            "batch",
        )
        observed = pooled.loc[[protein]]
        assert len(observed) == len(expected)
        for _, row in observed.iterrows():
            pcc, var_z_between = expected[(row["pepA"], row["pepB"])]
            assert np.isclose(row["PCC"], pcc)
            assert np.isclose(row["var_z_between"], var_z_between)


def test_no_batch_columns_without_batch_key(peptide_adata):
    pr.tl.proteoform_group_inference(peptide_adata)
    assert "proteoform_score_pooled" not in peptide_adata.var.columns
    assert "proteoform_score_se" not in peptide_adata.var.columns


def test_thresholds_are_forwarded(peptide_adata):
    expected = peptide_adata.copy()
    run_copf_steps(expected, min_score=0.5, min_adj_pval=0.01)

    pr.tl.proteoform_group_inference(
        peptide_adata, method="copf", min_score=0.5, min_adj_pval=0.01
    )

    pd.testing.assert_series_equal(
        peptide_adata.var["is_proteoform"], expected.var["is_proteoform"]
    )


def test_detects_proteoform(peptide_adata):
    pr.tl.proteoform_group_inference(peptide_adata, method="copf")

    is_pf = peptide_adata.var.groupby("protein_id")["is_proteoform"].first()
    assert is_pf["PROT_A"] == 1
    assert is_pf["PROT_B"] != 1


# --------------------------------------------------------------------
# Output: return value, in-place modification and verbosity
# --------------------------------------------------------------------


def test_inplace_true_returns_none(peptide_adata):
    assert pr.tl.proteoform_group_inference(peptide_adata) is None
    assert "is_proteoform" in peptide_adata.var.columns


def test_inplace_false_returns_copy(peptide_adata):
    original_var = peptide_adata.var.copy()

    out = pr.tl.proteoform_group_inference(
        peptide_adata, method="copf", inplace=False
    )

    assert isinstance(out, ad.AnnData)
    assert "is_proteoform" in out.var.columns
    pd.testing.assert_frame_equal(peptide_adata.var, original_var)
    assert "pairwise_peptide_correlations" not in peptide_adata.uns


def test_verbose_prints(peptide_adata, capsys):
    pr.tl.proteoform_group_inference(peptide_adata, verbose=True)
    out = capsys.readouterr().out
    assert "copf" in out
    assert "called as having proteoforms" in out

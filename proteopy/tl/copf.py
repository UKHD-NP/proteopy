import itertools
import copy as copym
import numpy as np
import pandas as pd
import anndata as ad
from scipy import stats
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from proteopy.utils._matrix_wrangling import (
    reconstruct_symmetric_matrix_from_long,
)
from proteopy.utils.data_structures import BinaryClusterTree

NOISE = 1e6


def pairwise_peptide_correlations_(
    df,
    sample_column="filename",
    peptide_column="peptide_id",
    value_column="intensity",
):
    """
    Calculate pairwise peptide correlations.
    Only outputs unique (non-symmetrical) correlations.

    Parameters:
    - df (pandas.DataFrame): The input DataFrame containing the data.
    - sample_column (str): The name of the column in `df` representing the samples.
    - peptide_column (str): The name of the column in `df` representing the peptides.
    - value_column (str): The name of the column in `df` representing the values.

    Returns:
    - result (pandas.DataFrame): A DataFrame containing the pairwise peptide
        correlations. Columns: 'pepA', 'pepB', 'PCC' (Pearson correlation coefficient).
        Only outputs unique (non-symmetrical) correlations (AB, not AB, B-A, AA, BB).
    """

    # TODO: modify df input to be obs x vars. Here we have redundant steps with
    # AnnDataTrces pairwise_peptide_correlations()
    df = df[[sample_column, peptide_column, value_column]]

    pivot_df = df.pivot_table(
        index=sample_column, columns=peptide_column, values=value_column
    )
    columns = pivot_df.columns.tolist()

    corr_dict = {}

    for col_a, col_b in itertools.combinations(columns, 2):

        pivot_col_a = pivot_df.loc[:, col_a]
        pivot_col_b = pivot_df.loc[:, col_b]
        corr_dict[col_a + "_" + col_b] = stats.pearsonr(
            pivot_col_a, pivot_col_b
        )

    corr_df = pd.DataFrame.from_dict(corr_dict, orient="index")
    corr_df.columns = ["PCC", "p-value"]
    corr_df["peptide_pair"] = corr_df.index
    corr_df[["pepA", "pepB"]] = corr_df["peptide_pair"].str.split(
        "_", expand=True
    )
    corr_df = corr_df[["pepA", "pepB", "PCC"]]
    corr_df = corr_df.reset_index(drop=True)

    return corr_df


def pairwise_peptide_correlations(
    adata,
    protein_id="protein_id",
    inplace=True,
    copy=False,
    batch_key: str | None = None,  # per-batch if provided → always pooled
    min_contrib_batches: int = 1,  # pooling threshold
    min_wsum: float = 0.0,  # pooling threshold on sum(n_b-3)
):
    """
    Pairwise Pearson correlations of the peptides of each protein.

    Without ``batch_key``, one correlation per peptide pair over all
    samples is stored in ``.uns['pairwise_peptide_correlations']``.

    With ``batch_key``, the correlations are computed within each batch
    (stored in ``.uns['pairwise_peptide_correlations_by_batch']``) and
    pooled per peptide pair as the fixed-effects mean of the Fisher z
    values, back-transformed:

        z_b = atanh(r_b),  w_b = n_b - 3,
        PCC = tanh(sum_b w_b z_b / sum_b w_b)

    Batches with ``n_b <= 3`` get weight 0 and are skipped. The weighted
    between-batch variance ``Q / sum_b w_b`` (``Q = sum_b w_b (z_b -
    zbar)^2``) is reported as ``var_z_between`` but does not change
    ``PCC``.
    """

    if inplace and copy:
        raise ValueError("Arguments raise and copy are mutually exclusive")

    if protein_id not in adata.var.columns:
        raise ValueError(f"protein_id: {protein_id} not in .var.columns")

    STORE_KEY = "pairwise_peptide_correlations"
    PER_BATCH_STORE_KEY = "pairwise_peptide_correlations_by_batch"

    def _finalize(out, per_batch=None):
        if copy:
            adata_new = adata.copy()
            adata_new.uns[STORE_KEY] = out
            if per_batch is not None:
                adata_new.uns[PER_BATCH_STORE_KEY] = per_batch
            return adata_new
        if inplace:
            adata.uns[STORE_KEY] = out
            if per_batch is not None:
                adata.uns[PER_BATCH_STORE_KEY] = per_batch
            return
        return out

    def compute_corrs(df):
        corrs = pairwise_peptide_correlations_(
            df,
            sample_column="obs_id",
            peptide_column="var_id",
            value_column="intensity",
        )

        return corrs

    anns = adata.var[["protein_id"]].rename_axis("var_id").reset_index()
    traces_df = adata.to_df().T.rename_axis("var_id").reset_index()
    traces_df = traces_df.merge(anns, on="var_id")

    # TODO: remove unnecessary step of melting which gets unmelted
    #   in protein-level function

    traces_df = pd.melt(
        traces_df,
        id_vars=["protein_id", "var_id"],
        var_name="obs_id",
        value_name="intensity",
    )

    if batch_key is None:
        corrs = traces_df.groupby("protein_id", observed=True).apply(
            compute_corrs, include_groups=False
        )
        corrs = corrs.droplevel(1, axis=0)
        corrs = corrs.sort_values(["pepA", "pepB"]).sort_index()
        return _finalize(corrs)

    if batch_key not in adata.obs.columns:
        raise ValueError(f"batch_key '{batch_key}' not found in .obs.columns")

    batches = (
        adata.obs[batch_key]
        .rename("batch_id")
        .rename_axis("obs_id")
        .reset_index()
    )
    long = traces_df.merge(batches, on="obs_id", how="left")

    batch_sizes = adata.obs[batch_key].value_counts().to_dict()
    batch_weights = {b: max(n - 3.0, 0.0) for b, n in batch_sizes.items()}

    per_batch = long.groupby([protein_id, "batch_id"], observed=True).apply(
        compute_corrs, include_groups=False
    )

    if per_batch.empty:
        per_batch_df = pd.DataFrame(columns=["pepA", "pepB", "PCC"])
        per_batch_df.index = pd.MultiIndex.from_tuples(
            [], names=[protein_id, "batch_id"]
        )
    else:
        per_batch_df = (
            per_batch.reset_index(level=2, drop=True)
            .sort_values(["pepA", "pepB"])
            .sort_index()
        )

    # Fisher pooling across batches
    rows = []
    for prot, gprot in per_batch_df.reset_index().groupby(
        protein_id, observed=True, sort=False
    ):
        for (pa, pb), gp in gprot.groupby(
            ["pepA", "pepB"], observed=True, sort=False
        ):
            r = gp["PCC"].to_numpy(dtype=float)
            bids = gp["batch_id"].to_numpy()
            r = np.clip(r, -0.999999, 0.999999)
            z = np.arctanh(r)
            w = np.array(
                [batch_weights.get(b, 0.0) for b in bids], dtype=float
            )
            mask = w > 0
            if not np.any(mask):
                continue
            w = w[mask]
            z = z[mask]
            wsum = float(w.sum())
            if (mask.sum() >= min_contrib_batches) and (wsum >= min_wsum):
                # Fixed-effects mean (zbar_fe) and weighted between-batch variance (var_z_between)
                zbar_fe = float((w * z).sum() / wsum)
                Q = float((w * (z - zbar_fe) ** 2).sum())
                var_z_between = Q / wsum

                rhat = float(np.tanh(zbar_fe))

                rows.append((prot, pa, pb, rhat, var_z_between))

    if rows:
        pooled_df = (
            pd.DataFrame(
                rows,
                columns=[protein_id, "pepA", "pepB", "PCC", "var_z_between"],
            )
            .set_index(protein_id)
            .sort_values(["pepA", "pepB"])
            .sort_index()
        )
    else:
        pooled_df = pd.DataFrame(
            columns=["pepA", "pepB", "PCC", "var_z_between"]
        )
        pooled_df.index.name = protein_id

    return _finalize(pooled_df, per_batch=per_batch_df)


def peptide_dendograms_by_correlation_(
    df,
    method: str = "agglomerative-hierarchical-clustering",
):
    """
    Perform peptide clustering grouped by protein annotation.


    Parameters:
    ----------
    df : pandas.DataFrame
        Data frame with pairwise correlations annotated with the protein they belong to.]

    method : str
        Which clustering method to apply.

    Returns:
    -------
    dict
        Dictionary with clustering method output.
        - 'agglomerative-hierarchical-clustering'
            => {protein_id: {'labels': list, 'height': list, 'merge': list(list)}}
            - labels: list of peptides
            - merge: steps in which different peptides are merged.
                     n_steps == n_samples - 1
                     The two ids included for every step represent the index of the peptide in 'labels'.
            - heights: The height of each merging step in 'merge'.
                       The idx of the height corresponds to the index of the step in 'merge'.
    """

    assert all(df.index == df.columns)

    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=0,
        compute_distances=True,
    )

    model.fit(df)

    # pylint: disable=no-member
    dendogram = {
        "type": "sklearn_agglomerative_clustering",
        "labels": model.feature_names_in_.tolist(),
        "heights": model.distances_.tolist(),
        "merge": model.children_.tolist(),
    }
    # pylint: enable=no-member

    return dendogram


def peptide_dendograms_by_correlation(
    adata,
    method="agglomerative-hierarchical-clustering",
    inplace=True,
    copy=False,
):

    if inplace and copy:
        raise ValueError("Arguments raise and copy are mutually exclusive")

    if "pairwise_peptide_correlations" not in adata.uns:
        raise ValueError(f"pairwise_peptide_correlations not in .uns")

    corrs = adata.uns["pairwise_peptide_correlations"].copy()

    dends = {}

    for protein_id, df in corrs.groupby("protein_id", observed=True):

        corr_sym = reconstruct_symmetric_matrix_from_long(
            df, var_a_col="pepA", var_b_col="pepB", value_col="PCC"
        )

        corr_dists = 1 - corr_sym

        dends[protein_id] = peptide_dendograms_by_correlation_(
            corr_dists, method="agglomerative-hierarchical-clustering"
        )

    if inplace:
        adata.uns["dendograms"] = dends

    elif copy:
        adata_new = adata.copy()
        adata_new.uns["dendograms"] = dends
        return adata_new

    else:
        return dends


def peptide_clusters_from_dendograms_(
    dendogram,
    n_clusters=2,
    min_peptides_per_cluster=2,
    noise=1e6,
):
    """
    Cut clusters from cluster_peptides into N clusters with more than 1 peptide.
    """
    n_peptides = len(dendogram["labels"])
    n_real_clusters = 0
    k = n_clusters
    cluster_tree = BinaryClusterTree(constructor=dendogram)

    while n_real_clusters < n_clusters:
        clusters = cluster_tree.cut(k, use_labels=True)
        n_per_cluster = clusters.value_counts()
        is_multipep = n_per_cluster >= min_peptides_per_cluster
        n_real_clusters = is_multipep.sum()
        k += 1

        single_pep_clusters = n_per_cluster[~is_multipep].index
        clusters[clusters.isin(single_pep_clusters)] = noise

        if k >= n_peptides:
            clusters[:] = noise
            break

    # Rename cluster_ids to systematic format
    max_cluster = clusters.max()
    cats = clusters.astype("category").cat.categories
    n_clusters = len(cats)

    if max_cluster != n_clusters:
        for i in range(n_clusters):
            clusters[clusters == cats[i]] = i

    if noise in cats:
        clusters[clusters == max(clusters)] = noise

    return clusters


def peptide_clusters_from_dendograms(
    adata,
    n_clusters=2,
    min_peptides_per_cluster=2,
    noise=NOISE,
    inplace=True,
    copy=False,
):

    if inplace and copy:
        raise ValueError("Arguments raise and copy are mutually exclusive")

    if "dendograms" not in adata.uns:
        raise ValueError(f"dendograms not in .uns")

    var = adata.var.copy()
    var["cluster_id"] = np.nan

    clusters_ann = {}

    dends = adata.uns["dendograms"]
    for prot, dend in dends.items():
        dend_upd = copym.deepcopy(dend)
        dend_upd["type"] = "sklearn_agglomerative_clustering"

        clusters = peptide_clusters_from_dendograms_(
            dend_upd, n_clusters=2, min_peptides_per_cluster=2, noise=noise
        )

        mask = (var["protein_id"] == prot) & (var.index.isin(clusters.index))
        var.loc[mask, "cluster_id"] = clusters.reindex(var.index[mask])

        clusters_ann[prot] = clusters

    assert not any((var["cluster_id"] == -1).tolist())

    var["proteoform_id"] = (
        var["protein_id"].astype(str)
        + "_"
        + var["cluster_id"].astype(int).astype(str)
    )

    if inplace:
        adata.uns["clusters"] = clusters_ann
        adata.var = var

    elif copy:
        adata_new = adata.copy()
        adata_new.uns["clusters"] = clusters_ann
        return adata_new

    else:
        return clusters_ann


def proteoform_scores_(
    corrs,
    clusters,
    n_fractions,
    summary_func=np.mean,
    noise=NOISE,
    return_components=False,
):
    """
    Calculates a score for proteoforms based on the difference of within
    cluster distances and between cluster distances.

    IMPORTANT: currently only implemented properly for n_clusters = 2

    Args:
        corrs (pd.DataFrame): correlation between peptides.
            In symmetrical matrix form (index == columns)
        clusters (pd.Series | pd.DataFrame): vector of cluster_ids with indexes
            corresponding to the peptides for a specific protein.
        n_fractions (int): Number of samples.
        summary_func (Callable): Summary function to apply to intra- and inter-
            cluster correlation coefficients.
        return_components (bool): If True (two clusters only), also return
            the within- and between-cluster summary correlations:
            ``(scores, stat_within, stat_across)``.
    """

    def replace_upper_triangle(df, replacement, k=0):
        arr = df.to_numpy().astype(float)
        rows, cols = np.triu_indices_from(arr, k=k)
        arr[rows, cols] = replacement

        new_df = pd.DataFrame(arr, columns=df.columns, index=df.index)

        return new_df

    if isinstance(clusters, pd.DataFrame):
        clusters = clusters["cluster"]

    if np.issubdtype(clusters.dtype, np.floating):
        clusters = clusters.astype(int)

    assert any(corrs.index == corrs.columns)
    assert all([i in clusters.index for i in corrs.index]), (
        f"clusters.index = {clusters.index}" f"\ncorrs_index = {corrs.index}"
    )

    if (clusters == noise).all().all():
        return np.array([0, np.nan, np.nan, np.nan])

    cluster_ids = clusters.unique()
    cluster_ids = cluster_ids[cluster_ids != noise].tolist()

    if len(cluster_ids) > 2:

        raise ValueError(
            "Functionality with n_clusters > 2 not implemented yet."
        )

        mat = corrs.copy(deep=True)
        stat_v = []

        for c in cluster_ids:
            cluster_ids_inv = cluster_ids[cluster_ids != c]
            clust1_ids = clusters[clusters == cluster_ids_inv[0]]
            clust2_ids = clusters[clusters == cluster_ids_inv[1]]
            clust_ids_ord = clust1_ids + clust2_ids
            mat_inv = corrs.loc[clust_ids_ord, clust_ids_ord]

            cross = mat_inv.loc[
                clust1_ids, clust2_ids
            ]  # QUESTION: why no diagonal removal as below?
            values = cross.to_numpy().flatten()
            values = values[~np.isnan(values)]
            stat_across = np.apply_along_axis(summary_func, 0, cross)

            rows, cols = np.triu_indices_from(
                mat_inv, k=0
            )  # k=1 excludes diagonal
            mat_inv.to_numpy()[rows, cols] = np.nan

            within_c1 = mat_inv.loc[clust1_ids, clust1_ids]
            values = within_c1.to_numpy().flatten()
            values = values[~np.isnan(values)]
            stat_within_c1 = np.apply_along_axis(summary_func, 0, values)

            within_c2 = mat_inv.loc[clust2_ids, clust2_ids]
            values = within_c2.to_numpy().flatten()
            values = values[~np.isnan(values)]
            stat_within_c2 = np.apply_along_axis(summary_func, 0, values)

            stat_within = min([stat_within_c1, stat_within_c2])

            diff_stat = stat_within - stat_across

            z_stat_within = np.atanh(stat_within)
            z_stat_across = np.atanh(stat_across)
            z_diff_stat = z_stat_within - z_stat_across

            dz = z_diff_stat / (
                np.sqrt((1 / (n_fractions - 3)) + (1 / (n_fractions - 3)))
            )
            pval = 2 * (1 - norm.cdf(np.abs(dz)))

            stat_v.append([diff_stat, z_diff_stat, dz, pval])

        diff_stats = [i[0] for i in stat_v]
        sel_min_diff = np.which(diff_stats == diff_stats.min(skip_na=True))[0]

        return stat_v[sel_min_diff]

    else:
        clust1_ids = clusters[clusters == cluster_ids[0]].index.to_list()
        clust2_ids = clusters[clusters == cluster_ids[1]].index.to_list()
        clust_ids_ord = clust1_ids + clust2_ids
        mat = corrs.loc[clust_ids_ord, clust_ids_ord]

        # Cross-cluster statistic
        cross = corrs.loc[clust1_ids, clust2_ids]
        values = cross.to_numpy().flatten()
        stat_across = np.apply_along_axis(summary_func, 0, values)

        mat = replace_upper_triangle(mat, np.nan, k=0)

        # Within cluster statistic
        within_c1 = mat.loc[clust1_ids, clust1_ids]
        wc1_values = within_c1.to_numpy().flatten()
        wc1_values = wc1_values[~np.isnan(wc1_values)]
        stat_within_c1 = np.apply_along_axis(summary_func, 0, wc1_values)

        within_c2 = mat.loc[clust2_ids, clust2_ids]
        wc2_values = within_c2.to_numpy().flatten()
        wc2_values = wc2_values[~np.isnan(wc2_values)]
        stat_within_c2 = np.apply_along_axis(summary_func, 0, wc2_values)

        stat_within = min([stat_within_c1, stat_within_c2])

        diff_stat = stat_within - stat_across

        # Fisher's z-transformation to norm distr. and rationally scaled values
        z_stat_within = np.atanh(stat_within)
        z_stat_across = np.atanh(stat_across)
        z_diff_stat = z_stat_within - z_stat_across

        # T-test: intra-cluster peptide correlations are significantly different
        #   from cross-cluster peptide correlations
        dz = z_diff_stat / np.sqrt(
            (1 / (n_fractions - 3)) + (1 / (n_fractions - 3))
        )
        pval = 2 * (1 - norm.cdf(np.abs(dz)))

        scores = np.array([diff_stat, z_diff_stat, dz, pval])
        if return_components:
            return scores, stat_within, stat_across
        return scores


META_COLUMNS = [
    "proteoform_score",
    "proteoform_score_z",
    "proteoform_score_dz",
    "proteoform_score_pval",
    "proteoform_score_se",
    "proteoform_score_tau2",
    "proteoform_score_k_batches",
]


def _batch_meta_test(corrs_batches, clusters, batch_sizes, summary_func):
    """
    Random-effects meta-analysis of per-batch proteoform scores.

    The proteoform score (Fisher-z difference between within- and
    between-cluster correlations) is computed in every batch with the
    clusters derived from the pooled correlations. The per-batch effects
    are combined with a DerSimonian-Laird random-effects model, so that
    effects that are inconsistent across batches (batch-specific
    artefacts) inflate the standard error, whereas consistent effects
    profit from all batches.

    The reported score is the tested effect. With random-effects weights
    w_b, z_within = sum(w_b * atanh(r_within_b)) / sum(w_b) and z_across
    likewise; the tested effect is mu = z_within - z_across (the
    weighted mean of the per-batch Fisher-z differences), and the score
    on the correlation scale is tanh(z_within) - tanh(z_across), as
    r_within - r_across is the score of naive COPF.

    Returns:
        dict: META_COLUMNS -> value; score, z, dz, pval, se and tau2 are
        nan if fewer than two batches contribute.
    """
    effects, variances, z_withins, z_acrosses = [], [], [], []
    for batch_id, corrs_b in corrs_batches.groupby("batch_id", observed=True):
        n_b = batch_sizes.get(batch_id, 0)
        if n_b <= 3:
            continue
        try:
            mat = reconstruct_symmetric_matrix_from_long(
                corrs_b, var_a_col="pepA", var_b_col="pepB", value_col="PCC"
            )
            scores_b, stat_within, stat_across = proteoform_scores_(
                mat,
                clusters,
                n_b,
                summary_func=summary_func,
                return_components=True,
            )
        except (AssertionError, KeyError, ValueError, IndexError):
            continue
        z_diff = scores_b[1]
        if np.isfinite(z_diff):
            z_within = np.atanh(stat_within)
            z_across = np.atanh(stat_across)
            assert np.isclose(z_within - z_across, z_diff)
            effects.append(z_diff)
            variances.append(2 / (n_b - 3))
            z_withins.append(z_within)
            z_acrosses.append(z_across)

    k = len(effects)
    result = {column: np.nan for column in META_COLUMNS}
    result["proteoform_score_k_batches"] = k
    if k < 2:
        return result

    y = np.array(effects)
    w = 1 / np.array(variances)
    y_fe = (w * y).sum() / w.sum()
    q = (w * (y - y_fe) ** 2).sum()
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    w_re = 1 / (1 / w + tau2)
    mu = (w_re * y).sum() / w_re.sum()
    se = 1 / np.sqrt(w_re.sum())
    dz = mu / se

    z_within_re = (w_re * np.array(z_withins)).sum() / w_re.sum()
    z_across_re = (w_re * np.array(z_acrosses)).sum() / w_re.sum()
    assert np.isclose(z_within_re - z_across_re, mu)

    result["proteoform_score"] = np.tanh(z_within_re) - np.tanh(z_across_re)
    result["proteoform_score_z"] = mu
    result["proteoform_score_dz"] = dz
    result["proteoform_score_pval"] = 2 * (1 - norm.cdf(np.abs(dz)))
    result["proteoform_score_se"] = se
    result["proteoform_score_tau2"] = tau2
    return result


def proteoform_scores(
    adata,
    min_pval_adj=None,
    min_score=None,
    summary_func=np.mean,
    noise=NOISE,
    inplace=True,
    copy=False,
    batch_key=None,
):
    """
    Score proteoform groups from peptide clusters.

    If ``batch_key`` is given, the p-values are obtained by a
    random-effects meta-analysis of the per-batch scores (requires
    ``pairwise_peptide_correlations`` to have been computed with the same
    ``batch_key``). ``proteoform_score`` and ``proteoform_score_z`` are
    then the tested effect (see ``_batch_meta_test``), so that ``min_score``
    and ``min_pval_adj`` filter the same quantity; ``proteoform_score_se``,
    ``proteoform_score_tau2`` and ``proteoform_score_k_batches`` describe
    the meta-analysis. The score computed from the pooled correlations, on
    which the clusters were chosen, is kept as ``proteoform_score_pooled``
    and ``proteoform_score_z_pooled`` (descriptive; not used for calling).
    """

    if inplace and copy:
        raise ValueError("Arguments raise and copy are mutually exclusive")

    if "pairwise_peptide_correlations" not in adata.uns:
        raise ValueError(f"pairwise_peptide_correlations not in .uns")

    if batch_key is not None:
        if batch_key not in adata.obs.columns:
            raise ValueError(f"batch_key '{batch_key}' not in .obs.columns")
        if "pairwise_peptide_correlations_by_batch" not in adata.uns:
            raise ValueError(
                "pairwise_peptide_correlations_by_batch not in .uns; run "
                "pairwise_peptide_correlations with batch_key first"
            )

    if "dendograms" not in adata.uns:
        raise ValueError(f"dendograms not in .uns")

    columns = [
        "protein_id",
        "proteoform_score",
        "proteoform_score_z",
        "proteoform_score_dz",
        "proteoform_score_pval",
    ]
    if batch_key is not None:
        columns = (
            ["protein_id"]
            + META_COLUMNS
            + ["proteoform_score_pooled", "proteoform_score_z_pooled"]
        )

    corrs = adata.uns["pairwise_peptide_correlations"].copy().reset_index()
    # pylint: disable=access-member-before-definition
    var = adata.var
    # pylint: enable=access-member-before-definition
    n_fractions = adata.n_obs

    batch_sizes, corrs_by_batch = None, None
    if batch_key is not None:
        batch_sizes = adata.obs[batch_key].value_counts().to_dict()
        corrs_by_batch = (
            adata.uns["pairwise_peptide_correlations_by_batch"]
            .reset_index()
            .groupby("protein_id", observed=True)
        )

    proteoform_scores_list = []

    for prot, corrs_prot in corrs.groupby("protein_id", observed=True):

        corrs_mat = reconstruct_symmetric_matrix_from_long(
            corrs_prot, var_a_col="pepA", var_b_col="pepB", value_col="PCC"
        )

        clusters = var.loc[var["protein_id"] == prot, "cluster_id"]

        scores = proteoform_scores_(
            corrs_mat, clusters, n_fractions, summary_func=np.mean
        )

        if batch_key is None:
            scores_entry = {
                column: value for column, value in zip(columns[1:5], scores)
            }
        else:
            if np.isfinite(scores[3]):
                scores_entry = _batch_meta_test(
                    corrs_by_batch.get_group(prot),
                    clusters,
                    batch_sizes,
                    summary_func=np.mean,
                )
            else:
                scores_entry = {column: np.nan for column in META_COLUMNS}
                scores_entry["proteoform_score_k_batches"] = 0
            scores_entry["proteoform_score_pooled"] = scores[0]
            scores_entry["proteoform_score_z_pooled"] = scores[1]
        scores_entry["protein_id"] = prot
        scores_entry = pd.DataFrame([scores_entry])
        proteoform_scores_list.append(scores_entry)

    proteoform_scores = pd.concat(proteoform_scores_list, ignore_index=True)
    proteoform_scores = proteoform_scores[columns]

    # Perform multiple-testing correction

    mask_nonan = proteoform_scores["proteoform_score_pval"].notna()
    pvals = proteoform_scores.loc[mask_nonan, "proteoform_score_pval"]

    bh_alpha = min_pval_adj if min_pval_adj is not None else 0.05
    _, corrected_pvals, _, _ = multipletests(
        pvals,
        alpha=bh_alpha,
        method="fdr_bh",
    )

    proteoform_scores["proteoform_score_pval_adj"] = np.nan
    proteoform_scores["is_proteoform"] = np.nan

    proteoform_scores.loc[pvals.index, "proteoform_score_pval_adj"] = (
        corrected_pvals
    )

    if min_pval_adj is not None or min_score is not None:
        is_pf = pd.Series(True, index=pvals.index)
        if min_pval_adj is not None:
            is_pf &= corrected_pvals <= min_pval_adj
        if min_score is not None:
            scores = proteoform_scores.loc[pvals.index, "proteoform_score"]
            is_pf &= scores >= min_score
        proteoform_scores.loc[pvals.index, "is_proteoform"] = is_pf.astype(
            int
        ).values

    # --- drop existing score columns before merge (safe for re-runs) ---
    score_cols = [
        "proteoform_score",
        "proteoform_score_z",
        "proteoform_score_dz",
        "proteoform_score_pval",
        "proteoform_score_pval_adj",
        "is_proteoform",
        "proteoform_score_se",
        "proteoform_score_tau2",
        "proteoform_score_k_batches",
        "proteoform_score_pooled",
        "proteoform_score_z_pooled",
    ]
    var = var.drop(columns=[c for c in score_cols if c in var.columns])
    # Add all new scores to .var
    var_upd = pd.merge(
        var,
        proteoform_scores,
        on="protein_id",
        how="left",
        validate="many_to_one",
    )

    var_upd = var_upd.set_index("peptide_id", drop=False)
    var_upd.index.name = var.index.name

    assert (var.index == var_upd.index).all()

    if inplace:
        adata.var = var_upd

    elif copy:
        adata_new = adata.copy()
        adata_new.var = var_upd
        return adata_new

    else:
        return proteoform_scores

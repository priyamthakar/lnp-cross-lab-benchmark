"""Rank metrics for saved predictions (EXPERIMENT_MATRIX.md section 5). Pure numpy; checked by R0 test 7."""
import numpy as np


def _ranks(x):
    """Average ranks (1-based), ties share the mean rank."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(y_true, y_pred):
    """Spearman rho; returns (rho, undefined). Undefined (a constant input) is reported as 0 with the flag set."""
    a, b = _ranks(y_true), _ranks(y_pred)
    if a.std() == 0 or b.std() == 0:
        return 0.0, True
    return float(np.corrcoef(a, b)[0, 1]), False


def pairwise_concordance(y_true, y_pred):
    """Share of pairs with different true values that the prediction orders correctly; a predicted tie counts 1/2.
    Returns nan when no pair differs in the true value."""
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    i, j = np.triu_indices(len(yt), 1)
    dt, dp = np.sign(yt[i] - yt[j]), np.sign(yp[i] - yp[j])
    use = dt != 0
    if not use.any():
        return float("nan")
    return float(np.where(dp[use] == 0, 0.5, (dp[use] == dt[use]).astype(float)).mean())


def ndcg_at_k(relevance, score, k):
    """NDCG@k with linear gains and log2 discounts; relevance must be non-negative. Ties in score are broken by
    input order (stable sort), so callers that care should pass a tie-free score."""
    rel, sc = np.asarray(relevance, float), np.asarray(score, float)
    assert (rel >= 0).all()
    k = min(k, len(rel))
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    top = np.argsort(-sc, kind="mergesort")[:k]
    ideal = np.sort(rel)[::-1][:k]
    denom = float((ideal * disc).sum())
    return float((rel[top] * disc).sum() / denom) if denom > 0 else float("nan")


def permutation_null(metric, y_true, y_pred, n_perm=1000, seed=0):
    """Null distribution of metric(y_true, permuted y_pred); returns (observed, null array, one-sided p)."""
    rng = np.random.default_rng(seed)
    yp = np.asarray(y_pred, float)
    obs = metric(y_true, yp)
    null = np.array([metric(y_true, yp[rng.permutation(len(yp))]) for _ in range(n_perm)])
    return obs, null, float((1 + (null >= obs).sum()) / (n_perm + 1))

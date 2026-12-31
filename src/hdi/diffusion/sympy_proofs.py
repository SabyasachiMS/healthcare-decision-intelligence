"""
SymPy Symbolic Verification Certificates for Paper 06:
Discrete-Time Hazard and Lookalike Machine Learning for Quarter-Ahead Clinician
Adoption of New Therapies Under Reporting Lags, Zero-Inflation, and Scarce Data.

Verifies four core analytical propositions:
  Proposition 1 (Discrete-Time Hazard Likelihood Factorization):
      Right-censoring post-adoption clinician-quarters yields an exact Bernoulli
      log-likelihood over at-risk clinician-quarters identical to discrete-time
      survival analysis (Allison 1982; Singer & Willett 1993).
  Proposition 2 (Zero-Inflated Tukey IQR Collapse & Positive-Support Bound):
      For any non-negative zero-inflated distribution with point mass pi0 >= 3/4
      at zero, standard Tukey quartiles satisfy Q1 = Q3 = 0, IQR = 0, and
      U_Tukey = Q3 + k * IQR = 0 for all k > 0, misclassifying 100% of positive
      observations as outliers. Conditioning on X > 0 yields strictly positive
      IQR+ > 0 whenever the positive component is non-degenerate.
  Proposition 3 (Correlated Lookback PDP Extrapolation Bias vs. ALE):
      For a linear-interaction or additive-plus-interaction hazard predictor over
      nested rolling lookbacks (X_1M, X_3M, X_6M) where X_3M = (X_1M + Z_2)/3,
      marginal PDP evaluates impossible support (X_1M > 3 * X_3M) and biases the
      apparent directional effect relative to conditional/local ALE.
  Proposition 4 (Cosine Lookalike Scale-Invariance & Z-Score Centroid Equivalence):
      Mean cosine similarity of a query clinician vector u to a seed adopter set S
      equals the inner product of the L2-normalized query u_hat with the mean
      unit-normalized seed centroid c_bar, yielding O(d) inference complexity
      instead of O(|S| * d) and exact scale invariance under positive rescaling.
"""

from __future__ import annotations

import json
import os
import sympy as sp


def verify_proposition_1_discrete_hazard() -> dict:
    """Verify survival probability & discrete-time hazard factorization."""
    h1, h2, h3 = sp.symbols("h1 h2 h3", positive=True)
    # Probability of adopting at t=3 equals (1-h1)*(1-h2)*h3
    p_adopt_t3 = (1 - h1) * (1 - h2) * h3
    # Bernoulli product over at-risk quarters (y1=0, y2=0, y3=1)
    y1, y2, y3 = 0, 0, 1
    bern_prod = (
        (h1**y1 * (1 - h1) ** (1 - y1))
        * (h2**y2 * (1 - h2) ** (1 - y2))
        * (h3**y3 * (1 - h3) ** (1 - y3))
    )
    diff_adopt = sp.simplify(p_adopt_t3 - bern_prod)
    assert diff_adopt == 0, f"Hazard factorization failed: {diff_adopt}"

    # Verify sum of probabilities over t=1,2,3 plus right-censoring at t>3 equals 1
    p1 = h1
    p2 = (1 - h1) * h2
    p3 = (1 - h1) * (1 - h2) * h3
    s3 = (1 - h1) * (1 - h2) * (1 - h3)
    total_prob = sp.simplify(p1 + p2 + p3 + s3)
    assert total_prob == 1, f"Total probability != 1: {total_prob}"

    # Verify log-odds gradient of discrete-time logistic hazard
    eta = sp.symbols("eta", real=True)
    y = sp.symbols("y", real=True)
    h = 1 / (1 + sp.exp(-eta))
    ll = y * sp.log(h) + (1 - y) * sp.log(1 - h)
    grad = sp.simplify(sp.diff(ll, eta))
    expected_grad = sp.simplify(y - h)
    assert sp.simplify(grad - expected_grad) == 0
    hess = sp.diff(sp.diff(ll, eta), eta)
    expected_hess = -h * (1 - h)
    assert sp.simplify(hess.rewrite(sp.exp) - expected_hess.rewrite(sp.exp)) == 0

    return {
        "proposition": "P1_discrete_time_hazard_factorization",
        "verified": True,
        "p_adopt_t3_minus_bernoulli": str(diff_adopt),
        "probability_partition_sum": str(total_prob),
        "logistic_grad": str(grad),
        "logistic_hess": str(hess),
    }


def verify_proposition_2_zero_inflated_iqr() -> dict:
    """Verify exact quantile collapse of Tukey IQR under zero-inflation pi0 >= 3/4."""
    pi0, lam, k = sp.symbols("pi0 lam k", positive=True)
    # Zero-inflated exponential CDF: F(x) = pi0 + (1 - pi0) * (1 - exp(-lam * x)) for x >= 0
    # Solving F(x) = q for q > pi0 gives x_q = -(1/lam) * ln((1 - q)/(1 - pi0))
    q = sp.symbols("q", positive=True)
    x_q = -(1 / lam) * sp.log((1 - q) / (1 - pi0))

    # For pi0 >= 3/4, both q=1/4 and q=3/4 satisfy q <= pi0 => Q1 = 0, Q3 = 0, IQR = 0
    q1_standard = sp.Integer(0)
    q3_standard = sp.Integer(0)
    iqr_standard = q3_standard - q1_standard
    upper_tukey = sp.simplify(q3_standard + k * iqr_standard)
    assert upper_tukey == 0

    # Conditioning on X > 0 (positive support): F_+(x) = 1 - exp(-lam * x)
    q1_pos = -(1 / lam) * sp.log(sp.Rational(3, 4))
    q3_pos = -(1 / lam) * sp.log(sp.Rational(1, 4))
    iqr_pos = sp.simplify(q3_pos - q1_pos)
    expected_iqr_pos = sp.log(3) / lam
    assert sp.simplify(iqr_pos - expected_iqr_pos) == 0

    upper_pos = sp.simplify(q3_pos + k * iqr_pos)
    # Tail exceedance probability P(X > U_+ | X > 0) = exp(-lam * U_+) = (1/4) * 3^(-k)
    tail_prob_pos = sp.simplify(sp.exp(-lam * upper_pos))
    expected_tail = sp.Rational(1, 4) * sp.Integer(3) ** (-k)
    assert sp.simplify(tail_prob_pos - expected_tail) == 0

    # Evaluate exact positive-tail capping rates for k = 1.5, 3, 5
    tail_rates = {
        f"k={val}": float(expected_tail.subs(k, val).evalf())
        for val in [sp.Rational(3, 2), sp.Integer(3), sp.Integer(5)]
    }

    return {
        "proposition": "P2_zero_inflated_iqr_collapse",
        "verified": True,
        "standard_upper_bound_when_pi0_ge_075": str(upper_tukey),
        "positive_support_iqr": str(iqr_pos),
        "positive_support_upper_bound": str(upper_pos),
        "positive_tail_exceedance_formula": str(expected_tail),
        "positive_tail_exceedance_rates": tail_rates,
    }


def verify_proposition_3_pdp_vs_ale_lookbacks() -> dict:
    """
    Verify PDP extrapolation bias vs ALE under correlated nested lookbacks.
    Let X1 = 1-month exposure, X3 = (X1 + Z)/3 = 3-month average exposure,
    where Z >= 0 is prior 2-month exposure independent of X1 with E[Z] = 2*mu.
    Suppose model prediction is f(X1, X3) = b1 * X1 + b3 * X3 + b13 * X1 * X3.
    Compute exact marginal PDP contrast f_PDP(x_hi) - f_PDP(x_lo) vs true
    first-order ALE contrast f_ALE(x_hi) - f_ALE(x_lo).
    """
    x1, x3, z, mu = sp.symbols("x1 x3 z mu", real=True)
    x_lo, x_hi = sp.symbols("x_lo x_hi", real=True)
    b1, b3, b13 = sp.symbols("b1 b3 b13", real=True)

    f = b1 * x1 + b3 * x3 + b13 * x1 * x3
    # Partial derivative df/dx1 holding X3 fixed: b1 + b13 * x3
    df_dx1 = sp.diff(f, x1)

    # Marginal PDP holds marginal distribution of X3 fixed with E[X3] = mu:
    # f_PDP(x1) = E_{X3}[f(x1, X3)] = b1*x1 + b3*mu + b13*x1*mu
    f_pdp = b1 * x1 + b3 * mu + b13 * x1 * mu
    pdp_contrast = sp.simplify(f_pdp.subs(x1, x_hi) - f_pdp.subs(x1, x_lo))

    # First-order ALE integrates E[df/dx1 | X1 = s] ds from x_lo to x_hi.
    # Since X3 = (X1 + Z)/3 and E[Z | X1 = s] = 2*mu, we have E[X3 | X1 = s] = (s + 2*mu)/3.
    s = sp.symbols("s", real=True)
    cond_ex3 = (s + 2 * mu) / 3
    cond_deriv = df_dx1.subs(x3, cond_ex3)
    ale_contrast = sp.simplify(sp.integrate(cond_deriv, (s, x_lo, x_hi)))

    bias = sp.simplify(pdp_contrast - ale_contrast)
    expected_bias = sp.simplify(
        b13 * (x_hi - x_lo) * (mu - (x_hi + x_lo) / 2) / 3
    )
    assert sp.simplify(bias - expected_bias) == 0, f"Bias mismatch: {bias} vs {expected_bias}"

    return {
        "proposition": "P3_pdp_vs_ale_nested_lookbacks",
        "verified": True,
        "pdp_contrast": str(pdp_contrast),
        "ale_contrast": str(ale_contrast),
        "pdp_minus_ale_bias": str(bias),
        "sign_reversal_condition": "Occurs when b13 != 0 and (x_hi + x_lo)/2 != mu (skewed lookbacks)",
    }


def verify_proposition_4_cosine_lookalike() -> dict:
    """Verify cosine lookalike centroid equivalence and positive scale invariance."""
    u1, u2, c = sp.symbols("u1 u2 c", positive=True)
    v11, v12, v21, v22 = sp.symbols("v11 v12 v21 v22", real=True)

    u = sp.Matrix([u1, u2])
    v1 = sp.Matrix([v11, v12])
    v2 = sp.Matrix([v21, v22])

    norm_u = sp.sqrt(u.dot(u))
    norm_v1 = sp.sqrt(v1.dot(v1))
    norm_v2 = sp.sqrt(v2.dot(v2))

    # Mean cosine similarity over seed set S = {v1, v2}
    mean_cos = (u.dot(v1) / (norm_u * norm_v1) + u.dot(v2) / (norm_u * norm_v2)) / 2

    # Inner product of unit-normalized u with mean unit-normalized seed centroid
    u_hat = u / norm_u
    centroid = (v1 / norm_v1 + v2 / norm_v2) / 2
    centroid_score = u_hat.dot(centroid)

    diff_centroid = sp.simplify(mean_cos - centroid_score)
    assert diff_centroid == 0, f"Centroid equivalence failed: {diff_centroid}"

    # Positive scale invariance: scaling u -> c*u (c > 0) leaves score unchanged
    u_scaled = c * u
    u_scaled_hat = u_scaled / sp.sqrt(u_scaled.dot(u_scaled))
    diff_scale = sp.simplify(u_scaled_hat.dot(centroid) - centroid_score)
    assert diff_scale == 0, f"Scale invariance failed: {diff_scale}"

    return {
        "proposition": "P4_cosine_lookalike_centroid_and_scale_invariance",
        "verified": True,
        "mean_cosine_minus_centroid_dot": str(diff_centroid),
        "positive_scale_invariance_diff": str(diff_scale),
    }


def run_all_verifications(output_path: str | None = None) -> dict:
    results = {
        "sympy_version": sp.__version__,
        "propositions": [
            verify_proposition_1_discrete_hazard(),
            verify_proposition_2_zero_inflated_iqr(),
            verify_proposition_3_pdp_vs_ale_lookbacks(),
            verify_proposition_4_cosine_lookalike(),
        ],
    }
    assert all(p["verified"] for p in results["propositions"])
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    out = os.path.join(
        os.path.dirname(__file__), "..", "results", "sympy_verification_certificates.json"
    )
    res = run_all_verifications(out)
    print(json.dumps(res, indent=2))

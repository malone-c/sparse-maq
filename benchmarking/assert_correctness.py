"""
Correctness oracle: verifies that sparse_maq produces numerically identical
spend/gain path outputs to the reference maq implementation on shared data.
"""

import numpy as np
import polars as pl
from maq import MAQ
import sparse_maq


def generate_shared_data(n: int, k: int, p: float, seed: int):
    """
    Generate one dataset in both solver formats from the same random draw.

    Returns
    -------
    (rewards_dense, costs_dense) : np.ndarray pair, shape (n, k)
        Dense arrays for maq. Ineligible (unit, arm) pairs have cost=inf, reward=0.
    sparse_df : pl.DataFrame
        List-per-patient DataFrame for sparse_maq. Patients with no eligible
        treatments are excluded (maq will never allocate them anyway).
    """
    rng = np.random.default_rng(seed)
    eligibility = rng.binomial(1, p, (n, k)).astype(bool)

    rewards_dense = np.zeros((n, k))
    costs_dense = np.full((n, k), np.inf)

    sparse_rows = []
    for i in range(n):
        eligible_k = np.where(eligibility[i])[0]
        if len(eligible_k) == 0:
            continue
        r = rng.exponential(1, len(eligible_k))
        c = rng.exponential(1, len(eligible_k))
        rewards_dense[i, eligible_k] = r
        costs_dense[i, eligible_k] = c
        sparse_rows.append({
            'patient_id': i,
            'treatment_id': [str(t) for t in eligible_k],
            'reward': r.tolist(),
            'cost': c.tolist(),
        })

    sparse_df = pl.DataFrame(
        sparse_rows,
        schema={
            'patient_id': pl.Int64,
            'treatment_id': pl.List(pl.String),
            'reward': pl.List(pl.Float64),
            'cost': pl.List(pl.Float64),
        },
    )
    return (rewards_dense, costs_dense), sparse_df


def run_maq(rewards: np.ndarray, costs: np.ndarray):
    """Fit maq and return (spend, gain) path arrays."""
    solver = MAQ()
    solver.fit(rewards, costs, rewards)  # rewards used as DR_scores (same pattern as run_maq.py)
    return solver._path["spend"], solver._path["gain"]


def run_sparse_maq(sparse_df: pl.DataFrame, n: int):
    """Fit sparse_maq and return (spend, gain) path arrays normalized per patient.

    sparse_maq returns total spend/gain; maq normalizes by n (all patients,
    including those with no eligible treatments). Divide by n to match maq's convention.
    """
    solver = sparse_maq.Solver()
    output = solver.fit_from_polars(sparse_df, budget=np.finfo(np.float64).max)
    return output.spend / n, output.gain / n


def assert_outputs_equal(maq_spend, maq_gain, sparse_spend, sparse_gain):
    assert len(maq_spend) == len(sparse_spend), (
        f"Path lengths differ: maq={len(maq_spend)}, sparse_maq={len(sparse_spend)}"
    )
    np.testing.assert_allclose(maq_spend, sparse_spend, rtol=1e-10,
                               err_msg="spend arrays do not match")
    np.testing.assert_allclose(maq_gain, sparse_gain, rtol=1e-10,
                               err_msg="gain arrays do not match")


def main():
    n, k, p, seed = 50, 10, 0.4, 42
    print(f"Generating shared data (n={n}, k={k}, p={p}, seed={seed})...")
    (rewards, costs), sparse_df = generate_shared_data(n, k, p, seed)

    print(f"  Dense shape: {rewards.shape}, sparse rows: {len(sparse_df)}")
    print("Running maq...")
    maq_spend, maq_gain = run_maq(rewards, costs)

    print("Running sparse_maq...")
    sparse_spend, sparse_gain = run_sparse_maq(sparse_df, n)

    print(f"  maq path length:        {len(maq_spend)}")
    print(f"  sparse_maq path length: {len(sparse_spend)}")

    try:
        assert_outputs_equal(maq_spend, maq_gain, sparse_spend, sparse_gain)
        print("PASS: spend arrays match, gain arrays match")
    except AssertionError as e:
        print(f"FAIL: {e}")
        raise


if __name__ == "__main__":
    main()

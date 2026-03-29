# Plan: DR-Score Evaluation + Half-Bootstrap

## Context

sparse-maq computes a treatment allocation path using **predicted** rewards/costs. Two features need adding:

1. **Counterfactual (DR-score) evaluation** — optional `dr_reward` list column (same shape as `reward`). When provided, `reward_path` in the output contains DR-score-based cumulative gain instead of predicted reward. Pre-computed by user as `I(W_i=k)*w_i*r_i - I(W_i=0)*w_i*r_i` per eligible treatment per patient.

2. **Half-bootstrap** — run the full optimization `n_bootstrap` times on 50% subsamples (without replacement, 2× weight scaling). Per-replicate gains are averaged and variance accumulated for the decision curve + bootstrap CIs.

**Mode semantics:** `reward_path` is always the main gain output. Its content is mode-determined:
- **Prediction mode** (`dr_rewards` absent): `reward_path` = cumulative predicted reward
- **Eval mode** (`dr_rewards` provided): `reward_path` = cumulative DR-score gain

---

## Data Interface

```python
# Prediction mode: plain path from predicted rewards (current behaviour)
solver.fit_from_polars(data, budget=1000.0)

# Eval mode + bootstrap: decision curve with CIs
# dr_reward column has same list structure as reward
# dr_reward[i][k] = I(W_i=k)*w_i*r_i - I(W_i=0)*w_i*r_i
data = data.with_columns(dr_reward=pl.col('dr_score_lists'))
solver.fit_from_polars(data, budget=1000.0, n_bootstrap=200, seed=42)
```

## Output Fields

```
result.spend        # cumulative cost at each path step (unchanged)
result.gain         # cumulative reward_path (predicted OR DR-score depending on mode)
result.ipath        # patient indices (unchanged)
result.kpath        # treatment indices (unchanged)
result.mean_gain    # mean gain across bootstrap replicates  [if n_bootstrap > 0]
result.std_err      # bootstrap std err, aligned to main spend grid  [if n_bootstrap > 0]
result.gain_bs      # shape (n_bootstrap, path_len)  [if n_bootstrap > 0]
```

---

## Implementation Plan

### Phase 1 — C++ Core

#### 1. `core/src/compute_path.hpp`

**Extended signature:**
```cpp
solution_path compute_path(
  const std::vector<std::vector<Treatment>>& treatment_arrays,
  double budget,
  const std::vector<double>& weights,                        // per-unit; 0.0 = skip unit entirely
  const std::vector<std::vector<double>>& dr_rewards         // empty = prediction mode; else eval mode
);
```

**`solution_path` struct — unchanged** (no new fields). `reward_path` is dual-mode.

**Key changes inside the function:**
- Priority queue init: skip units where `weights[unit] == 0.0` (used by bootstrap for subsetting).
- Spend/gain accumulation: multiply by `weights[unit]` (2× bootstrap multiplier or 1.0 for main run).
- Reward tracking: accumulate `dr_rewards[unit][arm_index]` when in eval mode, `treatment.reward` otherwise.

```cpp
// De-assign previous treatment:
spend  -= weights[top.unit] * active_arm.cost;
reward -= weights[top.unit] * (dr_rewards.empty()
            ? active_arm.reward
            : dr_rewards[top.unit][active_arm_index - 1]);

// Assign new treatment:
spend  += weights[top.unit] * top.treatment_ptr->cost;
reward += weights[top.unit] * (dr_rewards.empty()
            ? top.treatment_ptr->reward
            : dr_rewards[top.unit][next_arm_index]);
```

Priority computation uses predicted `reward/cost` ratio only in both modes — DR scores never affect ordering.

**Backward-compatible overload** (preserves all existing call sites):
```cpp
solution_path compute_path(
  const std::vector<std::vector<Treatment>>& treatment_arrays,
  double budget
) {
  size_t n = treatment_arrays.size();
  return compute_path(treatment_arrays, budget, std::vector<double>(n, 1.0), {});
}
```

**Validation** (in `run_from_cpp`, not inside `compute_path`):
```cpp
if (!dr_rewards.empty()) {
  assert(dr_rewards.size() == treatment_arrays.size());
  for (size_t i = 0; i < treatment_arrays.size(); ++i)
    assert(dr_rewards[i].size() == treatment_arrays[i].size());
}
```

---

#### 2. `core/src/convex_hull.hpp`

The convex hull prunes `treatment_arrays` in-place, removing dominated treatments. Since `dr_reward_arrays` is positionally parallel, it must be pruned in sync. Extend the signature:

```cpp
void convex_hull(
  std::vector<std::vector<Treatment>>& treatment_arrays,
  std::vector<std::vector<double>>& dr_reward_arrays  // empty = no-op; pruned in sync if provided
);
```

Wherever an element is erased from `treatment_arrays[i]`, erase the corresponding element from `dr_reward_arrays[i]` at the same index.

---

#### 3. `core/src/bootstrap.hpp` (new file)

```cpp
struct bootstrap_result {
  std::vector<double> std_err;               // aligned to main spend grid
  std::vector<double> mean_gain;             // mean gain across replicates
  std::vector<std::vector<double>> gain_bs;  // per-replicate interpolated gain
                                             // shape: (n_bootstrap, path_len)
};

bootstrap_result run_bootstrap(
  const std::vector<std::vector<Treatment>>& treatment_arrays,  // post-convex_hull, read-only
  const std::vector<std::vector<double>>& dr_rewards,           // empty = use predicted gain
  const std::vector<double>& main_spend_grid,                   // main path's cost_path
  double budget,
  size_t n_bootstrap,
  size_t n_threads,
  uint64_t seed
);
```

**Per-replicate logic:**
1. Seed RNG: `std::mt19937_64 rng(seed + b)` — per-replicate (not per-thread) for reproducibility.
2. Sample `floor(n/2)` indices without replacement via partial Fisher-Yates.
3. Build weight vector: `bs_weights[i] = 2.0` for sampled units, `0.0` for others.
4. Call `compute_path(treatment_arrays, budget, bs_weights, dr_rewards)`.
5. Interpolate `reward_path` onto main spend grid.
6. Update Welford accumulator; store interpolated gain in `gain_bs`.

**Internal helpers:**

`sample_without_replacement(n, k, rng)` — partial Fisher-Yates shuffle:
```cpp
std::vector<size_t> sample_without_replacement(size_t n, size_t k, std::mt19937_64& rng) {
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  for (size_t i = 0; i < k; ++i) {
    std::uniform_int_distribution<size_t> dist(i, n - 1);
    std::swap(idx[i], idx[dist(rng)]);
  }
  idx.resize(k);
  return idx;
}
```

`interpolate_gain_onto_grid(main_grid, bs_spend, bs_gain)` — two-pointer linear interpolation; flat extrapolation at right edge when bootstrap path is shorter than main grid.

`WelfordState` — online variance accumulator:
```cpp
struct WelfordState {
  size_t count = 0;
  std::vector<double> mean, M2;
  explicit WelfordState(size_t len) : mean(len, 0.0), M2(len, 0.0) {}
  void update(const std::vector<double>& x);   // one-pass update
  std::vector<double> std_err() const;         // sqrt(M2 / (count*(count-1)))
  static WelfordState merge(const std::vector<WelfordState>&);  // Chan's formula
};
```

**Threading:** `#pragma omp parallel for` over `n_bootstrap` with per-thread `WelfordState` and `gain_bs` lists; merge after loop using Chan's parallel combination formula. Guard with `#ifdef _OPENMP` for serial fallback.

---

#### 4. `core/src/pipeline.h`

Add `#include "bootstrap.hpp"`. Extend `solver_output`:
```cpp
struct solver_output {
  solution_path path;
  std::vector<std::string> treatment_id_mapping;
  // Bootstrap outputs — empty when n_bootstrap == 0:
  std::vector<double> std_err;
  std::vector<double> mean_gain;
  std::vector<std::vector<double>> gain_bs;
};
```

Extended `run()` / `run_from_cpp()` signatures:
```cpp
solver_output run(
  std::vector<std::vector<std::string>>& treatment_id_arrays,
  std::vector<std::vector<double>>& reward_arrays,
  std::vector<std::vector<double>>& cost_arrays,
  std::vector<std::vector<double>>& dr_reward_arrays,  // empty = prediction mode
  double budget,
  size_t n_bootstrap,
  size_t n_threads,
  uint64_t seed
);
```

Pipeline sequence in `run_from_cpp`:
```
preprocess_data_cpp
→ convex_hull(treatment_arrays, dr_reward_arrays)           [prunes both in sync]
→ validate dr_reward_arrays shape if non-empty
→ compute_path(treatment_arrays, budget, uniform_weights, dr_reward_arrays)   [main path]
→ if n_bootstrap > 0:
    run_bootstrap(treatment_arrays, dr_reward_arrays, main_path.cost_path, ...)
→ return solver_output
```

---

### Phase 2 — Cython Layer

#### 5. `sparse_maq/mckpdefs.pxd`

- Add `uint64_t` import from `libc.stdint`.
- Add `std_err`, `mean_gain`, `gain_bs` to `solver_output` extern.
- Update `run()` signature: add `dr_reward_arrays`, `n_bootstrap`, `n_threads`, `seed`.

#### 6. `sparse_maq/mckpbindings.pyx`

New `solver_cpp` signature:
```cython
cpdef solver_cpp(
    ListArray treatment_id_lists,
    ListArray reward_lists,
    ListArray cost_lists,
    object dr_reward_lists,   # ListArray or None
    double budget,
    uint32_t num_threads,
    size_t n_bootstrap,
    uint64_t seed,
)
```

DR reward unwrap: if `dr_reward_lists is not None`, mirror the existing reward array unwrap loop to fill `cpp_dr_rewards`. If `None`, pass empty `vector[vector[double]]`.

Extract new outputs after `run()`:
- `std_err`: 1D memoryview copy → numpy array (empty array if size 0).
- `mean_gain`: same.
- `gain_bs`: 2D memoryview copy → numpy array of shape `(n_bootstrap, path_len)`; `None` if size 0.

---

### Phase 3 — Python Layer

#### 7. `sparse_maq/mckp.py`

Extend `SolverOutput`:
```python
@beartype
@dataclass
class SolverOutput():
    spend: npt.NDArray[np.float64]
    gain: npt.NDArray[np.float64]               # predicted OR DR-score depending on mode
    ipath: npt.NDArray[np.int64]
    kpath: npt.NDArray[np.int64]
    complete_path: bool
    treatment_id_mapping: npt.NDArray
    mean_gain: npt.NDArray[np.float64] | None   # mean across bootstrap replicates
    std_err: npt.NDArray[np.float64] | None     # bootstrap std err
    gain_bs: npt.NDArray[np.float64] | None     # shape (n_bootstrap, path_len)
```

Extend `fit_from_polars`:
```python
def fit_from_polars(
    self,
    data: pl.DataFrame,
    budget: float = 0.0,
    n_threads: int = 0,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> SolverOutput:
```

DR reward extraction (after arrow conversion, before calling `solver_cpp`):
```python
dr_reward_arrays = None
if 'dr_reward' in table.column_names:
    dr_reward_arrays = (
        table.column("dr_reward")
        .cast(pa.list_(pa.float64()))
        .combine_chunks()
    )
```

Pass `dr_reward_lists=dr_reward_arrays` to `solver_cpp` (None when absent).

---

### Phase 4 — Build (`setup.py`)

Add OpenMP detection with graceful fallback:
- **macOS**: add `-Xpreprocessor -fopenmp -lomp` only if `brew --prefix libomp` succeeds.
- **Linux**: add `-fopenmp` unconditionally.
- `#ifdef _OPENMP` guards in `bootstrap.hpp` ensure correct serial fallback.

---

### Phase 5 — Tests

**C++ tests** — new file `core/tests/test_bootstrap.cpp`:
- `compute_path` in eval mode: `reward_path` reflects DR scores, not predicted rewards.
- `compute_path` with `weights[i]=0` for some units: those units absent from `i_path`.
- `compute_path` with `dr_rewards` all zeros: `reward_path` all zeros.
- `interpolate_gain_onto_grid`: identity case, shorter bootstrap path, sparser grid.
- `run_bootstrap` with `n_bootstrap=1`: `std_err` all zeros.
- `sample_without_replacement`: correct count, no duplicates, all values in `[0, n)`.
- Thread reproducibility: `n_threads=1` and `n_threads=4` with same seed → identical `gain_bs`.

**Python tests** — extend `tests/test_mckp.py`:
- `dr_reward` column absent → `mean_gain`, `std_err`, `gain_bs` all None.
- `n_bootstrap=0` → `mean_gain`, `std_err`, `gain_bs` all None.
- `std_err` and `mean_gain` shapes equal `spend` shape when bootstrap active.
- `gain_bs` shape is `(n_bootstrap, len(spend))`.
- With `dr_reward` all zeros: `gain` is all zeros on main path.

---

## Critical Files

| File | Change |
|------|--------|
| `core/src/compute_path.hpp` | Add `weights` + `dr_rewards` params; mode-determined `reward_path`; skip weight=0 units in queue init; backward-compatible overload |
| `core/src/convex_hull.hpp` | Accept optional parallel `dr_reward_arrays`; prune in sync with `treatment_arrays` |
| `core/src/bootstrap.hpp` | **New** — bootstrap loop, Welford accumulator, interpolation, Fisher-Yates sampling |
| `core/src/pipeline.h` | Extend `solver_output`; update `run()` + `run_from_cpp()` signatures; thread `dr_rewards` through; shape validation |
| `sparse_maq/mckpdefs.pxd` | Update all extern declarations to match new C++ signatures |
| `sparse_maq/mckpbindings.pyx` | Add DR reward unwrap; extract `mean_gain`, `std_err`, `gain_bs` outputs |
| `sparse_maq/mckp.py` | Extend `SolverOutput` dataclass; extract `dr_reward` column; update `solver_cpp` call |
| `setup.py` | OpenMP detection and optional flags |
| `core/tests/test_bootstrap.cpp` | **New** C++ unit tests |
| `tests/test_mckp.py` | New Python test cases |

---

## Verification

1. **C++ unit tests**: `g++ -std=c++20 -I../src test_bootstrap.cpp -o test_bootstrap && ./test_bootstrap`
2. **Rebuild Cython extension**: `pip install -e .`
3. **Python tests**: `pytest tests/test_mckp.py -v`
4. **Correctness**: on a small dataset with known DR scores, verify `mean_gain` matches hand-computed bootstrap average.
5. **Thread safety**: assert `n_threads=1` and `n_threads=4` produce bit-identical `gain_bs` for same seed.

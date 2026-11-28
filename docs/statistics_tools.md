# Statistical Diagnostics & Distribution Fitting Tools

Drought-Scan includes a set of statistical tools for assessing distributional assumptions,
quantifying goodness-of-fit, and standardizing hydroclimatic time series.

These tools support:
- SPI / SPEI / SQI design and debugging
- baseline evaluation and distribution selection
- exploratory data analysis and quality control
- local tuning of parametric transforms

All functions are **generic**: they accept any 1-D dataset (monthly precipitation,
PET, streamflow, groundwater levels, residuals, etc.).

---

## Overview of the pipeline

The statistics module is organized as a **three-stage pipeline**:

1. **Diagnose** → `test_standardization()` fits all four distribution families
   (Gaussian, Gamma, Pearson III, KDE) and recommends the best one.
2. **Zoom** → `fit_distribution_stats()` fits a *single* distribution of your
   choice and returns detailed goodness-of-fit statistics.
3. **Act** → `standardize_data()` transforms the raw data into standard-normal
   scores (z-scores) using the Probability Integral Transform (PIT).

Additional utilities:
- `plot_cdf_comparison()` — standalone visual diagnostic (empirical vs theoretical CDF/PDF).
- `find_overlap()` — find the common temporal window between two calendar arrays.

---

## 1. `test_standardization`

### 1.1 Purpose

Fits **all four** distribution families to the input data and selects the best one
based on objective criteria. This replaces any rule-based heuristic: the recommendation
comes directly from the data.

The four families always evaluated are:
- **Gaussian** (normal)
- **Gamma**
- **Pearson type III**
- **Gaussian KDE** (non-parametric, Silverman bandwidth)

**Selection rule: gate, then rank.**

1. **Gate** — a family is *admitted* when its bootstrap KS p-value
   (`KS_p_value_bootstrap`) is ≥ 0.05. Below that the fit is rejected and cannot be
   recommended, whatever its mean error.
2. **Rank** — among the admitted families, the lowest mean point-by-point CDF deviation
   (`error_percent`) wins. Unlike the KS statistic, this averages the absolute
   |fitted − empirical| difference over all observations, so a zero-inflated fit's
   vertical jump at zero counts in proportion rather than dominating. See §1.5 and the
   note on zero-inflation below.

The p-value decides admission only, never the order: ranking *by* the p-value picks
whichever model is hardest to reject, which on skewed monthly rainfall can be the
Gaussian. The bootstrap also charges each family for its own flexibility (a KDE fits any
sample tightly, so its own null distribution is compressed and its p-value is harsher),
which `error_percent` alone never does.

If every family is rejected, the gate is dropped and the ranking falls back to all fitted
families. With `n_bootstrap=0` there are no bootstrap p-values, so nothing can be admitted
and the same fallback applies: the recommendation degrades to the plain lowest-error one.
`"best_by_mean_error"` (ranking without the gate) is reported alongside
`"recommendation"`: when the two differ, the gate moved the answer.

**Secondary criterion**: lowest AIC (Akaike Information Criterion), computed for the
three parametric families only (KDE is excluded because no canonical number of parameters
is defined).

**Reported but not used for `recommendation`**: KS statistic *D* (single worst-point
distance, `"best_by_KS"`) and Anderson–Darling *A²* (tail-sensitive, `"best_by_AD"`).

---

### 1.2 Function signature

```python
from drought_scan.utils.statistics import test_standardization

result = test_standardization(
    data,
    groups=None,
    shift_for_gamma=False,
    plot=True,
    n_bootstrap=500,
    seed=None,
    verbose=True
)
```

#### Parameters

- `data` : array-like
  1-D numeric dataset. Temporal aggregation (e.g., SPI-3/6/12) must be
  performed **before** calling this function — results reflect the input scale as-is.

- `groups` : array-like or `None`, optional
  Grouping labels (e.g., months, seasons). Same length as `data`.
  If provided, the analysis is run independently per group.

- `shift_for_gamma` : bool, default `False`
  Add +1 to the strictly-positive part of the data before Gamma fitting.
  **Defaults to `False` since 4.0.0**, because `f_spi` does not shift: it fits
  `gamma.fit(x[x > 0], floc=0)` on the raw positive part, carrying the exact zeros
  in `qq` instead. With the old default of `True`, this function scored a Gamma
  fitted on `x + 1` — a different model from the one the library would actually
  apply, which is precisely what it exists to judge. It has nothing to do with
  zeros (see "Handling exact zeros" below); leave it `False` unless you are
  reproducing a legacy shifted fit.

> **Which sample to pass.** This function judges whatever you hand it. To choose a
> `calculation_method` for a DroughtScan object, pass the **baseline** slice of the
> series — that is the period `f_spi`/`f_kde` calibrate the fit, the zero-inflation
> fraction and the log decision on. The diagnostics report does this for you.
> By hand:
>
> ```python
> bl = ((ds.m_cal[:, 1] >= ds.start_baseline_year) &
>       (ds.m_cal[:, 1] <= ds.end_baseline_year))
> test_standardization(ds.ts[bl], groups=ds.m_cal[bl, 0])
> ```
>
> `n_sample` in each fit (and the `n=` field of the printed report) tells you which
> sample the fit actually used.

- `plot` : bool, default `True`
  Generate empirical vs theoretical CDF/PDF comparison figures
  (all four families overlaid, best highlighted).

- `n_bootstrap` : int, default `500`
  Parametric-bootstrap replicates behind the Lilliefors-corrected KS and AD p-values.
  **On by default since the gate needs them**: with `0` no family can be admitted and
  the rule degrades to the plain lowest-error one. 500 costs about 2 s per group of ~30
  values, per family; the ranking is already stable at 100 if you need it lighter.

- `seed` : int or `None`
  Random seed for bootstrap reproducibility.

- `verbose` : bool, default `True`
  Print one block per group: the winning family, and which of the others are admitted
  or rejected by the gate (with their bootstrap p-values). For example (February,
  Po precipitation, whole record):

  ```text
  -- standardization | 2 | n=149 --
     winner:            kde       err 0.92%   KS p_boot 0.618
     admitted (p>=0.05): gamma 0.782, pearson3 0.776, kde 0.618   [3/4 | non-preferred 2/3]
     rejected (p<0.05):  gaussian 0.000
  ```

  The winner is not the family with the highest p-value: the p-value only admits,
  `error_percent` ranks.

#### Returns

- If `groups` is `None` — a dictionary:

  | Key                  | Type   | Description                                   |
  |----------------------|--------|-----------------------------------------------|
  | `"skewness"`         | float  | Sample skewness                               |
  | `"normality_p_value"`| float  | p-value from D'Agostino & Pearson test        |
  | `"fits"`             | dict   | `{family: fit_dict}` for all four families    |
  | `"best_by_mean_error"` | str  | Family with lowest mean point-by-point CDF deviation |
  | `"best_by_KS"`       | str    | Family with lowest KS statistic               |
  | `"best_by_AD"`       | str    | Family with lowest Anderson–Darling statistic (tail-sensitive) |
  | `"best_by_AIC"`      | str    | Family with lowest AIC (parametric only)      |
  | `"recommendation"`   | str    | Primary recommendation: lowest `error_percent` among the families admitted by the gate (§1.1) |

  Each entry in `"fits"` is a dictionary with keys:
  `distribution`, `params`, `n_sample`, `KS_statistic`, `KS_p_value`,
  `AD_statistic`, `log_likelihood`, `AIC`, `k_params`, `error_percent`.
  If `n_bootstrap > 0`, also `KS_p_value_bootstrap` and `AD_p_value_bootstrap`.

- If `groups` is provided — a nested dictionary: `{group_label: <same dict as above>}`.

> **Note on KS and AD p-values.**
> When parameters are estimated from the same sample (MLE), classical KS (and AD)
> p-values are anti-conservative (Lilliefors 1967; Stephens 1974). The statistics
> themselves remain valid distance metrics. The bootstrap-corrected p-values
> (`n_bootstrap > 0`, default 500) are the ones the gate uses; for formal inference,
> use `n_bootstrap ≥ 999`.

> **Why the recommendation is not the KS winner (changed in 4.0.0).**
> The KS statistic *D* is the single **worst** point of disagreement. A
> zero-inflated fit (gamma/kde on a month with exact zeros) has a genuine vertical
> jump of height `qq` at *x* = 0, and *D* latches onto that jump: it returns ≈ `qq`
> however well the curve tracks the data everywhere else. It is therefore not just
> "less discriminating" on such samples — it stops ranking the families at all, and
> hands the win to whichever family has no jump to be penalised for. Measured on a
> synthetic gamma sample:
>
> | zero fraction | gaussian | gamma | pearson3 | kde | winner by *D* |
> |---|---|---|---|---|---|
> | 0.00 | 0.165 | 0.047 | 0.043 | **0.029** | kde ✓ |
> | 0.12 | 0.170 | 0.123 | 0.123 | 0.123 | pearson3 (tie) |
> | 0.31 | **0.221** | 0.315 | 0.315 | 0.315 | gaussian ✗ |
>
> `"recommendation"` therefore ranks on `error_percent`, the **mean** deviation over all
> observations, where the tie at zero counts in proportion instead of dominating
> (among the families admitted by the gate, §1.1).
> *D* is still reported alongside; on samples with no exact zeros the two criteria
> agree.

---

### 1.3 Handling exact zeros (zero-inflation)

Real precipitation series routinely have exact zeros (dry months/days). Gaussian
and Pearson III have no special handling for them (matching `f_zscore`/`f_spei`,
which don't either — real-valued data isn't naturally zero-inflated). **Gamma**
and **KDE** use the same zero-inflation mixture as `f_spi`/`f_kde`
(`drought_indices.py`), so a `test_standardization`/`fit_distribution_stats` call
is always directly comparable to what those two functions would actually do:

- `qq = P(X = 0)`, the empirical fraction of exact zeros in the sample.
- The continuous family (Gamma or KDE) is fitted on the **strictly-positive
  subset only** — zeros are masked out, never shifted into the fit or left in.
- `H(x) = qq` for `x <= 0`, `H(x) = qq + (1 - qq) * G(x)` for `x > 0`, where
  `G` is the continuous family's CDF.

`params["qq"]` is present for `"gamma"` and `"kde"` fits (`0.0` — i.e. absent
in practice — for `"gaussian"`/`"pearson3"`). If you build a `params` dict by
hand (rather than from `_fit_single_dist`/`fit_distribution_stats`) and pass it
to `plot_cdf_comparison`, a missing `"qq"` key is treated as `0.0` — no
zero-inflation — so include it explicitly if the data has exact zeros.

---

### 1.4 Example usage

```python
import numpy as np
import drought_scan as DS
from drought_scan.utils.statistics import test_standardization

# --- Load data ---
shape_path = 'tests/data/bacino_pontelagoscuro.shp'
prec_path  = 'tests/data/LAPrec1871.v1.1.nc'

ds = DS.Precipitation(
    prec_path=prec_path,
    shape_path=shape_path,
    start_baseline_year=1900,
    end_baseline_year=1950,
    basin_name='Po'
)

# --- Single-month analysis (e.g., August) ---
month = 8
ii = np.where(ds.m_cal[:, 0] == month)
data = ds.ts[ii]

result = test_standardization(data)

print("Recommended family:", result["recommendation"])
print("Best by AIC:",        result["best_by_AIC"])

# Access KS statistic and mean CDF error for each family
for family, fit in result["fits"].items():
    if fit is not None:
        print(f"  {family}: D={fit['KS_statistic']:.4f}, "
              f"err={fit['error_percent']:.2f}%")

# --- Grouped analysis (by month) ---
results_by_month = test_standardization(ds.ts, groups=ds.m_cal[:, 0])

# Check recommendation for January and July
print("January:", results_by_month[1]["recommendation"])
print("July:",    results_by_month[7]["recommendation"])
```

### 1.5 Interpreting the results: KS vs AD vs AIC

It is normal for `best_by_mean_error`, `best_by_KS`, `best_by_AD` and `best_by_AIC` to
disagree. They measure
different things:

- **KS statistic *D*** measures the maximum pointwise distance between the
  empirical and theoretical CDF. It is sensitive to the *worst local mismatch*
  — a distribution can fit 95% of the data perfectly but score poorly if one
  tail diverges.
- **AD statistic *A²*** (Anderson–Darling) is computed over the same fitted CDF,
  with a 1/[F(1−F)] weighting that makes it sensitive to the **tails**.
- **AIC** evaluates the overall likelihood of the data under the fitted model,
  penalized by the number of parameters. It rewards *global* fit and parsimony.

A practical example: if Gamma has D = 0.08 and Pearson III has D = 0.21 but
lower AIC, it means Pearson III explains the bulk of the data marginally better
in a likelihood sense, but has a much worse worst-case mismatch in the tails.

**Rule of thumb for drought indices**: prefer `"recommendation"`. SPI/SPEI are built on the CDF transform, so the CDF shape
matters more than overall likelihood. A distribution that deviates in the
tails will distort exactly the extreme events you are trying to detect.

`error_percent` is a **different, milder** summary than `KS_statistic`:
instead of the worst-case/max deviation (a single point), it averages the
absolute deviation between the fitted and empirical CDF **point by point**,
over every observed value (`error_percent` = 100 x mean deviation). A family
can have a low `error_percent` (good on average) yet a mediocre `KS_statistic`
(one bad tail point) — the two intentionally answer different questions ("how
good on average" vs "how bad in the worst case"). The recommendation uses both
roles: the bootstrap KS p-value to reject inadequate fits, `error_percent` to
rank the ones that survive (§1.1).

---

## 2. `fit_distribution_stats`

### 2.1 Purpose

Fits a **single specified distribution** and returns detailed goodness-of-fit
statistics. Use this after `test_standardization` to zoom in on a specific family,
or to compare two families head-to-head via KS and AIC.

---

### 2.2 Function signature

```python
from drought_scan.utils.statistics import fit_distribution_stats

stats = fit_distribution_stats(
    data,
    dist="gamma",
    groups=None,
    shift_for_gamma=False,
    plot=True,
    n_bootstrap=500,
    seed=None,
    verbose=True
)
```

#### Parameters

- `data` : array-like — input dataset.
- `dist` : `{"gaussian", "gamma", "pearson3", "kde"}`, default `"gamma"` — target distribution.
- `groups` : array-like or `None` — grouping labels.
- `shift_for_gamma` : bool, default `False` — add +1 to the strictly-positive
  part before Gamma fitting (zeros are handled separately, see §1.3).
- `plot` : bool, default `True` — show empirical vs theoretical CDF/PDF for the chosen distribution.
- `n_bootstrap` : int, default `500` — Lilliefors-corrected KS and AD p-values; pass `0` to skip them.
- `seed` : int or `None` — random seed.
- `verbose` : bool, default `True` — print a one-line summary per group, e.g.
  `gamma - n=149, err 1.10%, KS(D,max)=0.0412, AD(A²)=0.178`.

#### Returns

- If `groups` is `None` — a dictionary:

  | Key                      | Type   | Description                                     |
  |--------------------------|--------|-------------------------------------------------|
  | `"distribution"`         | str    | Distribution name                               |
  | `"skewness"`             | float  | Sample skewness                                 |
  | `"normality_p_value"`    | float  | p-value from normality test                     |
  | `"params"`               | dict   | Fitted parameters (see below)                   |
  | `"KS_statistic"`         | float  | KS test statistic                               |
  | `"KS_p_value"`           | float  | Classical KS p-value                            |
  | `"KS_p_value_bootstrap"` | float  | Bootstrap-corrected p-value (if `n_bootstrap>0`)|
  | `"AD_statistic"`         | float  | Anderson–Darling *A²* (tail-sensitive)          |
  | `"AD_p_value_bootstrap"` | float  | Bootstrap-corrected AD p-value (if `n_bootstrap>0`)|
  | `"n_sample"`             | int    | Number of finite values the fit used            |
  | `"log_likelihood"`       | float  | Sum of log-PDF values                           |
  | `"AIC"`                  | float  | Akaike Information Criterion (`NaN` for KDE)    |
  | `"k_params"`             | int    | Number of estimated parameters (`None` for KDE) |
  | `"error_percent"`        | float  | Point-by-point mean `\|fitted CDF − empirical CDF\|`, x100 — NOT derived from `KS_statistic` (see §1.5) |

  **`params` structure by distribution:**
  - Gamma: `{"shape", "loc", "scale", "shift_applied", "qq"}`
  - Pearson III: `{"shape", "loc", "scale"}`
  - Gaussian: `{"mu", "sigma"}`
  - KDE: `{"bw_method", "h", "xb", "qq", "log_transform", "n_fit"}` — `xb`/`h`
    are the exact fit ingredients (baseline sample and bandwidth), the same
    ones `f_kde` stores in its own `out_params`; `qq`/`log_transform` are
    needed to reproduce the CDF exactly (see §1.3).

- If `groups` is provided — `{group_label: <same dict>}`.

---

### 2.3 Example usage

```python
from drought_scan.utils.statistics import fit_distribution_stats

# Fit Gamma to February precipitation
month = 2
ii = np.where(ds.m_cal[:, 0] == month)
data = ds.ts[ii]

stats_gamma = fit_distribution_stats(data, dist="gamma")
print("KS statistic:", stats_gamma["KS_statistic"])
print("AIC:", stats_gamma["AIC"])
print("Fitted params:", stats_gamma["params"])

# Compare Gamma vs Pearson III via AIC
stats_p3 = fit_distribution_stats(data, dist="pearson3")
print(f"Gamma AIC: {stats_gamma['AIC']:.1f}  vs  Pearson III AIC: {stats_p3['AIC']:.1f}")

# Fit Gamma separately for each calendar month
stats_by_month = fit_distribution_stats(
    ds.ts, dist="gamma", groups=ds.m_cal[:, 0]
)
```

---

## 3. `standardize_data`

### 3.1 Purpose and when to use it

Transforms raw data into **standard-normal scores** (z-scores) using the
Probability Integral Transform (PIT). This is the same logic underlying
SPI (McKee 1993) and SPEI (Vicente-Serrano 2010):

1. Fit the recommended distribution to the data.
2. Map each observation *x* → *p* = F(*x*)  (CDF value ∈ (0, 1)).
3. Map *p* → *z* = Φ⁻¹(*p*)  (standard-normal quantile).

### When to use `standardize_data` vs re-initializing a DroughtScan object

There are **two distinct workflows** depending on your goal:

**Workflow A — Within DroughtScan (recommended for drought indices).**
The distribution used for SPI/SPEI/SQI is controlled by the `calculation_method`
parameter at initialization. The diagnostic pipeline is:

```python
# 1. Initialize with the default method (f_kde → non-parametric KDE)
ds = DS.Precipitation(prec_path=..., shape_path=..., ...)

# 2. Check which family fits the data
from drought_scan.utils.statistics import test_standardization
analysis = test_standardization(ds.ts, groups=ds.m_cal[:, 0])

# 3. If another family fits better, re-initialize with the appropriate method
from drought_scan.utils import f_spei   # Pearson III
ds = DS.Precipitation(prec_path=..., shape_path=..., calculation_method=f_spei, ...)
```

Available calculation methods: `f_kde` (KDE, the default), `f_spi` (zero-inflated
Gamma), `f_spei` (Pearson III), `f_zscore` (Gaussian). A method of your own can be
added with `drought_scan.utils.drought_indices.register_standardization` (see the
[User Guide](user_guide.md) §3): it then works everywhere a built-in one does.

**Workflow B — Standalone (for arbitrary data).**
Use `standardize_data` when you need to standardize a time series that is
*not* managed by a DroughtScan object (e.g., groundwater levels, soil moisture,
temperature anomalies, or any external dataset):

```python
from drought_scan.utils.statistics import test_standardization, standardize_data

analysis = test_standardization(my_data, groups=my_months)
result   = standardize_data(my_data, analysis, groups=my_months)
z_scores = result["z_scores"]
```

---

### 3.2 Function signature

```python
from drought_scan.utils.statistics import standardize_data

result = standardize_data(
    data,
    analysis_result,
    groups=None,
    plot=True
)
```

#### Parameters

- `data` : array-like — original (non-standardized) values.
- `analysis_result` : dict — output of `test_standardization()`.
  If `groups` was used, it must be the corresponding nested dict.
- `groups` : array-like or `None` — same grouping vector used in
  `test_standardization()`. Each group is standardized independently.
- `plot` : bool, default `True` — diagnostic scatter (original vs z-scores)
  and histogram of z-scores vs N(0,1) reference.

#### Returns

A dictionary:

| Key                | Type       | Description                                    |
|--------------------|------------|------------------------------------------------|
| `"z_scores"`       | ndarray    | Standardized values (NaN preserved)            |
| `"distribution"`   | str / dict | Distribution used (str if ungrouped, dict if grouped) |
| `"params"`         | dict       | Fitted parameters (or `{group: params}`)       |
| `"cdf_values"`     | ndarray    | Intermediate CDF values F(x)                   |
| `"recommendation"` | str / dict | Distribution used (same as `"distribution"`)   |

---

### 3.3 Example — Workflow A (DroughtScan re-initialization)

```python
import numpy as np
import drought_scan as DS
from drought_scan.utils.statistics import test_standardization, fit_distribution_stats
from drought_scan.utils import f_spi, f_spei, f_zscore, f_kde

# 1. Initialize with the default method (f_kde)
ds = DS.Precipitation(
    prec_path='tests/data/LAPrec1871.v1.1.nc',
    shape_path='tests/data/bacino_pontelagoscuro.shp',
    start_baseline_year=1900,
    end_baseline_year=1950,
    basin_name='Po'
)

# 2. DIAGNOSE — which distribution fits best, month by month?
analysis = test_standardization(ds.ts, groups=ds.m_cal[:, 0])

for m in range(1, 13):
    rec = analysis[m]["recommendation"]
    D   = analysis[m]["fits"][rec]["KS_statistic"]
    print(f"  Month {m:2d}: {rec:10s}  (D = {D:.4f})")

# 3. ZOOM — inspect February more closely
stats_feb = fit_distribution_stats(ds.ts[ds.m_cal[:, 0] == 2], dist="gamma")

# 4. ACT — if the diagnosis suggests a different family, re-initialize
#    Example: diagnosis recommends Pearson III overall → use f_spei
ds = DS.Precipitation(
    prec_path='tests/data/LAPrec1871.v1.1.nc',
    shape_path='tests/data/bacino_pontelagoscuro.shp',
    start_baseline_year=1900,
    end_baseline_year=1950,
    basin_name='Po',
    calculation_method=f_spei   # Pearson III
)
```

### 3.4 Example — Workflow B (standalone standardization)

```python
import numpy as np
from drought_scan.utils.statistics import test_standardization, standardize_data

# Any 1-D dataset not managed by DroughtScan
my_data   = ...   # e.g., groundwater levels, soil moisture
my_months = ...   # grouping vector (e.g., month labels 1–12)

# Diagnose
analysis = test_standardization(my_data, groups=my_months, plot=False)

# Standardize
result = standardize_data(my_data, analysis, groups=my_months)

z_scores = result["z_scores"]
print("Mean z:", np.nanmean(z_scores))    # ≈ 0
print("Std z:",  np.nanstd(z_scores))     # ≈ 1
```

---

## 4. `plot_cdf_comparison`

### 4.1 Purpose

Standalone visual diagnostic: overlays the **empirical CDF** and **empirical PDF**
(histogram) with the theoretical curves for a single specified distribution.
Useful for inspecting where the KS error is concentrated (lower tail, central body,
upper tail).

---

### 4.2 Function signature

```python
from drought_scan.utils.statistics import plot_cdf_comparison

plot_cdf_comparison(
    data,
    dist="gamma",
    params=None,
    shift_for_gamma=False,
    unit=None
)
```

#### Parameters

- `data` : array-like — input dataset.
- `dist` : `{"gamma", "pearson3", "gaussian"}` — distribution family (KDE is
  not supported by this standalone plot; use `fit_distribution_stats(..., dist="kde", plot=True)` instead).
- `params` : dict or `None` — pre-computed parameters from `fit_distribution_stats()`.
  If `None`, parameters are fitted internally (zero-inflation-aware for
  `"gamma"`, see §1.3). If you pass `params` in yourself for `dist="gamma"`,
  include `"qq"` — a missing key defaults to `0.0` (no zero-inflation).
- `shift_for_gamma` : bool, default `False` — consistent with `fit_distribution_stats`;
  only used when `params=None` (internal fitting).
- `unit` : str or `None` — label for the x-axis (e.g., `"mm"`, `"m³/s"`).
  Defaults to `"value"`.

---

### 4.3 Example usage

```python
from drought_scan.utils.statistics import fit_distribution_stats, plot_cdf_comparison

# Fit and inspect
stats_gamma = fit_distribution_stats(data, dist="gamma", plot=False)
plot_cdf_comparison(data, dist="gamma", params=stats_gamma["params"], unit="mm")

# Quick check without pre-fitting (params estimated internally)
plot_cdf_comparison(data, dist="pearson3", unit="mm")
```

---

## 5. Suggested workflow

A typical diagnostic workflow:

1. **Initialize** a DroughtScan object with the default `calculation_method`.

2. **`test_standardization`** → get a data-driven recommendation for the best
   distribution family, optionally by groups (months, seasons).

3. **`fit_distribution_stats`** → quantify the fit for a specific family
   (KS, AIC, log-likelihood, parameter estimates). Compare multiple families
   head-to-head if needed.

4. **`plot_cdf_comparison`** → visual inspection of where the theoretical
   distribution deviates from the empirical one.

5. **Act**:
   - *Within DroughtScan* → re-initialize the object with the appropriate
     `calculation_method` (`f_kde`, `f_spi`, `f_spei`, `f_zscore`, or a registered
     custom method).
   - *Standalone data* → use `standardize_data()` to apply the PIT transform.

These tools do not enforce any specific decision, but provide a **transparent,
reproducible, and quantitative basis** for choosing how to standardize your
hydroclimatic time series.

> **Note on trend analysis.**
> `find_trends()` and `plot_trends()` report the accumulated water deficit/surplus
> over a moving window, from the reverse SPI — not a trend test (see the
> [Visualization Guide](visualization_guide.md) and the
> [User Guide](user_guide.md)). For a significance test of a sustained wet/dry
> phase, `_rolling_phase_test` tests the mean of SPI-1 over a window against zero;
> do not run a regression on the CDN, which is cumulative.

---

## 6. Utility functions

### `find_overlap`

```python
from drought_scan.utils import find_overlap

idx1, idx2 = find_overlap(m_cal1, m_cal2)
```

Finds the temporal overlap between two calendar arrays `(N, 2)` with columns
`[month, year]`. Returns index arrays for the overlapping period in each calendar.
Raises `ValueError` if no overlap exists.

Typical use case: when you have a `Precipitation` and a `Streamflow` object
initialized from different datasets with different temporal coverages, and you
need to extract the common period for joint analysis:

```python
import drought_scan as DS
from drought_scan.utils import find_overlap

prec = DS.Precipitation(prec_path=..., shape_path=..., ...)
flow = DS.Streamflow(start_baseline_year=..., end_baseline_year=..., ...)

idx_p, idx_f = find_overlap(prec.m_cal, flow.m_cal)

# Common-period time series
prec_common = prec.ts[idx_p]
flow_common = flow.ts[idx_f]
```
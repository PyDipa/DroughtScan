"""Run the examples of the HTML guide on tests/data and save one figure and/or
one text output per topic in docs/html/img/.

Usage (from the repository root):
    python docs/make_figures.py            # skip shots already done
    python docs/make_figures.py --force    # redo everything
    python docs/make_figures.py name ...   # redo only these shots

Each shot runs the example of the guide with the most arguments. The figure
saved is the one the page shows; printed output goes to <name>.txt.
"""
import io
import os
import sys
import time
import warnings
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "html" / "img"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import drought_scan as DS
from drought_scan.utils import f_spi, f_zscore, f_spei, f_kde, savefig
from functools import partial

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FORCE = "--force" in sys.argv

shape_path = 'tests/data/bacino_pontelagoscuro.shp'
prec_path = 'tests/data/LAPrec1871.v1.1.nc'
river_path = 'tests/data/ARPAE_Q_month.csv'
pet_path = 'tests/data/ERA5_monthly_pev.nc'
temp_path = 'tests/data/ERA5_monthly_t2m.nc'

_cache = {}


def obj(key):
    """Objects shared by several shots, built once."""
    if key in _cache:
        return _cache[key]
    q = io.StringIO()
    before = set(plt.get_fignums())
    with redirect_stdout(q), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if key == "ds":            # Visualization / deficit / statistics guides
            o = DS.Precipitation(prec_path=prec_path, shape_path=shape_path,
                                 start_baseline_year=1900, end_baseline_year=1950,
                                 basin_name='Po')
        elif key == "prec":        # calibration examples
            o = DS.Precipitation(prec_path=prec_path, shape_path=shape_path,
                                 start_baseline_year=1961, end_baseline_year=2000,
                                 basin_name='Po')
        elif key == "streamflow":
            o = DS.Streamflow(data_path=river_path, shape_path=shape_path,
                              start_baseline_year=1961, end_baseline_year=2000,
                              basin_name='Po')
        else:
            raise KeyError(key)
    for n in set(plt.get_fignums()) - before:   # the import overlay map
        plt.close(n)
    _cache[key] = o
    return o


def shot(name, fn, fig=-1, text=True):
    """Run fn, save figure number `fig` among the new ones (None: no figure)."""
    png, txt = OUT / f"{name}.png", OUT / f"{name}.txt"
    if not FORCE and not (ARGS and name in ARGS) and (png.exists() or txt.exists()):
        return
    if ARGS and name not in ARGS:
        return
    plt.close("all")
    buf = io.StringIO()
    t0 = time.time()
    try:
        with redirect_stdout(buf), redirect_stderr(buf), warnings.catch_warnings():
            warnings.simplefilter("always")
            fn()
    except Exception as e:  # keep going, report at the end
        print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
        return
    figs = [plt.figure(n) for n in plt.get_fignums()]
    if fig is not None and figs:
        f = figs[fig] if -len(figs) <= fig < len(figs) else figs[-1]
        f.savefig(png, dpi=110, bbox_inches="tight")
    if text and buf.getvalue().strip():
        txt.write_text(buf.getvalue())
    plt.close("all")
    print(f"[ok] {name}  ({time.time() - t0:.0f}s, {len(figs)} fig)", flush=True)


# ---------------------------------------------------------------- shots
SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5],
           "JJA": [6, 7, 8], "SON": [9, 10, 11]}


def s_spi_fit_families():
    ds3 = DS.Precipitation(prec_path=prec_path, shape_path=shape_path,
                           start_baseline_year=1981, end_baseline_year=2010,
                           basin_name='Po',
                           calculation_method=partial(f_kde, log_transform=True),
                           index_name='SPI (f_kde) ', verbose=False)
    ds3.plot_spi_fit(K=6, month=3)


def s_find_trends():
    ds = obj("ds")
    window = 36
    R = ds.find_trends(windows=window)[window]
    date_idx = np.where((ds.m_cal[:, 0] == 11) & (ds.m_cal[:, 1] == 2017))[0][0]
    print(f"Nov 2017, last {window} months: SPI{window}={R['spi'][date_idx]:.2f}, "
          f"anomaly={R['anomaly'][date_idx]:.0f} {R['unit']}")


def s_peak_comparison():
    ds = obj("ds")
    window = 36
    d_spi = ds.deficit_from_spi(window=window)
    d_obs = ds.observed_anomaly(window=window)
    idx = np.nanargmin(d_spi)
    print(f"At {ds.m_cal[idx]} over the last {window} months:")
    print(f"  deficit_from_spi:        {d_spi[idx]:.2f} mm")
    print(f"  observed_anomaly:        {d_obs[idx]:.2f} mm")


def s_equivalent():
    ds = obj("ds")
    equivalent_precipitation = ds.spi_to_native(-1.5, month_scale=18, ref_month=3)
    print(f"Equivalent precipitation for SPI18=-1.5 in March: {equivalent_precipitation:.2f} mm")
    print(f"SPI18 for 1000 mm in March: {ds.native_to_spi(1000.0, month_scale=18, ref_month=3):.2f}")


def s_weight_families():
    from drought_scan.utils.drought_indices import plot_weight_families, effective_month_weights
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
    plot_weight_families(K=36, ax=axs[0])
    effective_month_weights(K=36, ax=axs[1])


def s_custom_method():
    from drought_scan.utils.drought_indices import register_standardization
    def f_custom(*args, **kwargs):
        return f_zscore(*args, **kwargs)
    register_standardization(f_custom,
                             to_index=lambda x, p: (x - p[0]) / p[1],
                             to_native=lambda z, p: z * p[1] + p[0],
                             n_fit_params=2, n_c2r=2)
    with redirect_stdout(io.StringIO()):
        ds = DS.Precipitation(prec_path=prec_path, shape_path=shape_path,
                              start_baseline_year=1981, end_baseline_year=2010,
                              basin_name='Po', calculation_method=f_custom)
    plt.close("all")
    v = ds.spi_to_native(0.7, month_scale=1, ref_month=3)
    print(f"SPI1 = 0.7 in March is {v:.2f} mm")
    print(f"back to the index: {ds.native_to_spi(v, month_scale=1, ref_month=3):.2f}")


def s_plot_scan():
    obj("ds").plot_scan(year_ext=(2000, 2010))


def s_scan_default():
    obj("ds").plot_scan()


def s_plot_trends():
    obj("ds").plot_trends(windows=[36], show_spi=True, year_ext=(1990, 2019), figsize=(14, 3.5))


def s_peak_deficit():
    ds = obj("ds")
    d = ds.deficit_from_spi(window=36)
    idx = np.nanargmin(d)
    print(f"Peak deficit over 36 months: {d[idx]:.2f} "
          f"({'m^3' if hasattr(ds, 'BFI') else 'mm'}) at {ds.m_cal[idx]}")


def s_monthly_profile():
    ds = obj("ds")
    ds.plot_monthly_profile(var_name='P', season_shift=False, highlight_years=[2000])


def s_spi_fit():
    ds = obj("ds")
    ds.plot_spi_fit(K=3, month=6)
    K, month = 12, 6
    mm = ds.plot_spi_fit(K=K, month=month, return_data=True)
    spi_target = -1.5
    idx = np.where(spi_target <= np.arange(-3, 3.2, 0.2))[0][0]
    print(mm[K - 1, idx, month - 1])


def s_boundary():
    import cartopy.crs as ccrs
    ax = obj("ds").plot_boundary(figsize=(10, 6), buffer_deg=0.3, facecolor='lightblue',
                                 edgecolor='navy', linewidth=2)
    ax.set_extent([6.5, 12.5, 43.8, 46.8], crs=ccrs.PlateCarree())


def s_export():
    import tempfile
    d = tempfile.mkdtemp()
    obj("ds").export_scan_plot_csv(weight_index=2, name='Po_basin', out_dir=d)
    print("\n".join(sorted(os.listdir(d))))


def s_diy_heatmap():
    ds = obj("ds")
    spi = ds.spi_like_set
    K = spi.shape[0]
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(spi, aspect='auto', extent=[0, spi.shape[1], 1, K])
    ax.set_ylabel('Scale (months)')
    ax.set_xlabel('Time (index)')
    ax.set_title('SPI 1–K heatmap')
    fig.colorbar(im, ax=ax, label='SPI')
    plt.tight_layout()


def s_pet():
    pet = DS.Pet(data_path=pet_path, shape_path=shape_path,
                 start_baseline_year=1953, end_baseline_year=2003, basin_name='Po',
                 verbose=False)
    print("PET time series shape:", pet.ts.shape)
    print("SPI-like PET indices:", pet.spi_like_set.shape)
    print("SIDI from PET:", pet.SIDI.shape)


def s_balance():
    import warnings
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        spei = DS.Balance(prec_path=prec_path, pet_path=pet_path, shape_path=shape_path,
                          start_baseline_year=1961, end_baseline_year=2000, basin_name='Po',
                          verbose=False)
    print("length of spei timeseries (P–PET):", spei.ts.shape)
    print("shape of the SPEI-like indices (1–K months):", spei.spi_like_set.shape)
    print(f"time-span: {spei.m_cal}")


def s_temperature():
    Temp = DS.Temperature(data_path=temp_path, shape_path=shape_path,
                          start_baseline_year=1953, end_baseline_year=2024,
                          basin_name='Po', verbose=False)
    print("T time series shape:", Temp.ts.shape)
    print("SPI-like T indices:", Temp.spi_like_set.shape)
    print("SIDI from T:", Temp.SIDI.shape)


# --- calibration
def s_analyze_correlation():
    obj("prec").analyze_correlation(obj("streamflow"), plot=True, plot_mode='monthly')


def s_best_k_per_weight():
    A = obj("prec").analyze_correlation(obj("streamflow"), plot=False)
    _cache["A"] = A
    print("best_k_per_weight          :", A['best_k_per_weight'])
    print("max_correlation_per_weight :", np.round(A['max_correlation_per_weight'], 3))
    print("R2_matrix shape            :", A['R2_matrix'].shape)


def s_seasonal_custom():
    my_seasons = {'wet': [10, 11, 12, 1, 2, 3], 'dry': [4, 5, 6, 7, 8, 9]}
    obj("prec").analyze_correlation_seasonal(obj("streamflow"), agg='custom',
                                             seasons=my_seasons, plot=True)


def s_covariates():
    prec, sf = obj("prec"), obj("streamflow")
    A = prec.analyze_correlation(sf, plot=False)
    prec.set_optimal_SIDI(optimal_k=A['best_k_per_weight'],
                          optimal_weight_index=A['col_best_weight'], overwrite=True)
    prec.plot_covariates(sf, year_ext=(2000, 2019))


# --- bootstrap
def s_bootstrap():
    A = obj("prec").analyze_correlation(obj("streamflow"), n_boot=500, block_length=None,
                                        ci=(2.5, 97.5), circular=True, random_state=0)


# --- streamflow tools
def s_spi_sqi_corr():
    R2, suggested_seasons = obj("prec").spi_sqi_corr(obj("streamflow"), plot=True)
    print("Shape of R² matrix:", R2.shape)



def s_corr_lagged():
    L = obj("prec").analyze_correlation_lagged(obj("streamflow"), lag=2, plot=True,
                                              plot_mode='monthly')
    print(L['best_k'], L['col_best_weight'], L['max_correlation'], L['R2_matrix'].shape)


def s_rolling():
    obj("prec").analyze_correlation_seasonal_rolling(obj("streamflow"), agg='quarter',
                                                     window_length=30, step=10)


def s_gap_filling():
    prec, sf = obj("prec"), obj("streamflow")
    with redirect_stdout(io.StringIO()):
        A = prec.analyze_correlation(sf, plot=False)
    print("Best K:", A['best_k'], "Best weight index (SIDI):", A['col_best_weight'])
    prec.set_optimal_SIDI(optimal_k=A['best_k'], optimal_weight_index=A['col_best_weight'],
                          overwrite=True)
    sf.gap_filling(prec)


def s_ds_balance():
    import pandas as pd
    prec, sf = obj("prec"), obj("streamflow")
    S = prec.analyze_correlation_seasonal(sf, seasons=SEASONS, plot=False)
    prec.set_optimal_SIDI_seasonal(S, seasons=SEASONS, overwrite=True)
    q = io.StringIO()
    with redirect_stdout(q):
        df = prec.ds_balance(sf, weight_index=2)
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.precision", 2):
        print(df.drop(columns=list(df.attrs["deprecated_columns"])).tail(6))


def s_bfi():
    bfi, baseflow = obj("streamflow").BFI(block_size=5, plot=True)
    print(f"Baseflow Index: {bfi:.2f}")


def s_annual_ts():
    obj("streamflow").plot_annual_ts(obj("prec"), starting_month=8)


def s_benchmarks():
    prec, sf = obj("prec"), obj("streamflow")
    nash = prec.benchmark_nash(sf, plot=False)
    q = io.StringIO()
    print(nash['optimal_n'], nash['optimal_k'], nash['optimal_K'], nash['R2'])
    prec.benchmark_ihacres(sf, driver_var='SPI', plot=True)


# --- statistics
def s_test_standardization():
    from drought_scan.utils.statistics import test_standardization
    ds = obj("ds")
    month = 8
    ii = np.where(ds.m_cal[:, 0] == month)
    data = ds.ts[ii]
    result = test_standardization(data)
    print("Recommended family:", result["recommendation"])
    print("Best by AIC:", result["best_by_AIC"])
    for family, fit in result["fits"].items():
        if fit is not None:
            print(f"  {family}: D={fit['KS_statistic']:.2f}, "
                  f"err={fit['error_percent']:.2f}%")
    with redirect_stdout(io.StringIO()):   # one report block per month: omitted
        results_by_month = test_standardization(ds.ts, groups=ds.m_cal[:, 0], plot=False)
    print("January:", results_by_month[1]["recommendation"])
    print("July:", results_by_month[7]["recommendation"])


def s_fit_distribution():
    from drought_scan.utils.statistics import fit_distribution_stats
    ds = obj("ds")
    data = ds.ts[np.where(ds.m_cal[:, 0] == 2)]
    stats_gamma = fit_distribution_stats(data, dist="gamma")
    print("KS statistic:", stats_gamma["KS_statistic"])
    print("AIC:", stats_gamma["AIC"])
    print("Fitted params:", stats_gamma["params"])
    stats_p3 = fit_distribution_stats(data, dist="pearson3", plot=False)
    print(f"Gamma AIC: {stats_gamma['AIC']:.1f}  vs  Pearson III AIC: {stats_p3['AIC']:.1f}")


def s_workflow_a():
    from drought_scan.utils.statistics import test_standardization
    ds = obj("ds")
    analysis = test_standardization(ds.ts, groups=ds.m_cal[:, 0], plot=False)
    for m in range(1, 13):
        rec = analysis[m]["recommendation"]
        D = analysis[m]["fits"][rec]["KS_statistic"]
        print(f"  Month {m:2d}: {rec:10s}  (D = {D:.2f})")


def s_cdf_comparison():
    from drought_scan.utils.statistics import fit_distribution_stats, plot_cdf_comparison
    ds = obj("ds")
    data = ds.ts[np.where(ds.m_cal[:, 0] == 2)]
    stats_gamma = fit_distribution_stats(data, dist="gamma", plot=False)
    plot_cdf_comparison(data, dist="gamma", params=stats_gamma["params"], unit="mm")


# --- spatial
def s_spatial_sidi():
    ds = obj("ds")
    ds.spatial_sidi(timestamp=(8, 2003), K=36)
    print(ds.SIDI_grid.shape)
    print(ds.spatial_timestamp)


def s_spatial_spi():
    ds = obj("ds")
    ds.spatial_spi(windows=[12, 36, 60, 120])
    print(list(ds.SPI_grid))
    print(ds.reverse_SPI_grid[60].shape)


def s_plot_spatial():
    ds = obj("ds")
    if not hasattr(ds, "SIDI_grid"):
        ds.spatial_sidi(timestamp=(8, 2003), K=36)
    ds.plot_spatial(var='SIDI', weight_index=0, title='SIDI (equal weights) — August 2003')


def s_spatial_seasonal():
    prec, sf = obj("prec"), obj("streamflow")
    S = prec.analyze_correlation_seasonal(sf, agg='semiannual', plot=False)
    prec.spatial_sidi(seasonal_params=S, agg='semiannual', timestamp=(1, 2019))  # test data end in 2019
    prec.plot_spatial(var='SIDI', weight_index=0)


def s_bench_conv_p():
    obj("prec").benchmark_convolution(obj("streamflow"), var='P', plot=True)


def s_bench_conv_spi():
    obj("prec").benchmark_convolution(obj("streamflow"), var='SPI', plot=True)


def s_bench_dspi_free():
    obj("prec").Dspi_free(obj("streamflow"), plot=True)


def s_bench_nash():
    obj("prec").benchmark_nash(obj("streamflow"), plot=True)


def s_bench_ihacres():
    obj("prec").benchmark_ihacres(obj("streamflow"), driver_var='SPI', plot=True)



SHOTS = [
    ("spi_fit_families", s_spi_fit_families, -1),
    ("find_trends", s_find_trends, None),
    ("peak_comparison", s_peak_comparison, None),
    ("equivalent", s_equivalent, None),
    ("weight_families", s_weight_families, -1),
    ("custom_method", s_custom_method, None),
    ("plot_scan", s_plot_scan, -1),
    ("scan_default", s_scan_default, -1),
    ("plot_trends", s_plot_trends, -1),
    ("peak_deficit", s_peak_deficit, None),
    ("monthly_profile", s_monthly_profile, -1),
    ("spi_fit", s_spi_fit, 0),
    ("boundary", s_boundary, -1),
    ("export", s_export, None),
    ("diy_heatmap", s_diy_heatmap, -1),
    ("pet", s_pet, None),
    ("balance", s_balance, None),
    ("temperature", s_temperature, None),
    ("analyze_correlation", s_analyze_correlation, 2),
    ("best_k_per_weight", s_best_k_per_weight, None),
    ("seasonal_custom", s_seasonal_custom, 0),
    ("spi_sqi_corr", s_spi_sqi_corr, -1),
    ("bfi", s_bfi, -1),
    ("annual_ts", s_annual_ts, -1),
    ("benchmarks", s_benchmarks, -1),
    ("test_standardization", s_test_standardization, -1),
    ("fit_distribution", s_fit_distribution, 0),
    ("workflow_a", s_workflow_a, None),
    ("cdf_comparison", s_cdf_comparison, -1),
    ("covariates", s_covariates, -1),
    ("gap_filling", s_gap_filling, -1),
    ("ds_balance", s_ds_balance, None),
    ("spatial_sidi", s_spatial_sidi, None),
    ("spatial_spi", s_spatial_spi, None),
    ("plot_spatial", s_plot_spatial, -1),
    ("spatial_seasonal", s_spatial_seasonal, -1),
    ("bootstrap", s_bootstrap, -2),
    ("bench_conv_p", s_bench_conv_p, -1),
    ("bench_conv_spi", s_bench_conv_spi, -1),
    ("bench_dspi_free", s_bench_dspi_free, -1),
    ("bench_nash", s_bench_nash, -1),
    ("bench_ihacres", s_bench_ihacres, -1),
]

if __name__ == "__main__":
    for name, fn, fig in SHOTS:
        shot(name, fn, fig)

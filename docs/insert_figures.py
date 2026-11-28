"""Insert the figures and outputs made by make_figures.py into the HTML pages.

Each entry places, right after the code block that contains `anchor`, the
figure img/<shot>.png and/or the text img/<shot>.txt (as a dashed output
block). Inserted blocks are wrapped in <!--fig:shot--> markers, so the script
can be rerun after the figures are regenerated.

    python docs/insert_figures.py
"""
import html
import re
from pathlib import Path

HTML = Path(__file__).resolve().parent / "html"
IMG = HTML / "img"

# page, text inside the code block, shot, what to show, caption, text filter
ENTRIES = [
    ("index-families.html", "ds3.plot_spi_fit(K=k,month=ref_month)", "spi_fit_families", "fig",
     "<code>ds3.plot_spi_fit(K=6, month=3)</code> (KDE, baseline 1981–2010).", None),
    ("parameters.html", "ds.plot_trends()</code></pre>", "scan_default", "fig",
     "<code>ds.plot_scan()</code> with the defaults (baseline 1900–1950).", None),
    ("classes.html", 'print("SIDI from PET:", pet.SIDI.shape)', "pet", "txt", None, None),
    ("classes.html", 'print(f"time-span: {spei.m_cal}")', "balance", "txt", None, "short"),
    ("classes.html", 'print("SIDI from T:", Temp.SIDI.shape)', "temperature", "txt", None, None),
    ("deficit.html", "# which inverts the fitted distribution exactly", "find_trends", "txt", None, None),
    ("deficit.html", "ds.plot_trends(windows=[36], show_spi=True)  # overlay", "plot_trends", "fig",
     "<code>ds.plot_trends(windows=[36], show_spi=True, year_ext=(1990, 2019), figsize=(14, 3.5))</code>.", None),
    ("deficit.html", "print(f\"  volume_anomaly_rolling:  {d_obs[idx]:.3e}\")", "peak_comparison", "txt", None, None),
    ("deficit.html", "print(ds.native_to_spi(1000.0, month_scale=18, ref_month=3))", "equivalent", "txt", None, None),
    ("calibration.html", "ds.plot_covariates(streamflow, year_ext=(2000, 2019))</code>", "analyze_correlation", "fig",
     "The R²(K) calibration curves drawn by <code>analyze_correlation(streamflow, plot=True, plot_mode='monthly')</code>, one per weighting scheme.", None),
    ("calibration.html", "# every column optimized on its own terms", "best_k_per_weight", "txt", None, None),
    ("calibration.html", "seasons=my_seasons, plot=True)", "seasonal_custom", "fig",
     "<code>analyze_correlation_seasonal(streamflow, agg='custom', seasons=my_seasons, plot=True)</code>.", None),
    ("bootstrap.html", "random_state=0,\n)", "bootstrap", "both",
     "The peak figure of <code>analyze_correlation(streamflow, n_boot=500, ...)</code>.", "boot"),
    ("streamflow-tools.html", 'print("Shape of R² matrix:", R2.shape)', "spi_sqi_corr", "both",
     "<code>prec.spi_sqi_corr(streamflow, plot=True)</code>.", "last"),
    ("streamflow-tools.html", "R2_lag[:, :, 3] is the matrix plotted", "spi_sqi_corr_lagged", "txt",
     "<code>prec.spi_sqi_corr_lagged(streamflow, max_lag=24, lag=3, plot=True)</code>.", "last"),
    ("streamflow-tools.html", "L['R2_matrix'].shape", "corr_lagged", "txt",
     "<code>prec.analyze_correlation_lagged(streamflow, lag=2, plot=True, plot_mode='monthly')</code>.", "last"),
    ("streamflow-tools.html", "window_length=30, step=10)</code></b> repeats", "rolling", "fig",
     "<code>analyze_correlation_seasonal_rolling(streamflow, agg='quarter', window_length=30, step=10)</code>.", None),
    ("streamflow-tools.html", "streamflow.gap_filling(ds)", "gap_filling", "txt", None, "nowarn"),
    ("streamflow-tools.html", "balances = prec.ds_balance_all_schemes(streamflow)", "ds_balance", "txt", "The last six rows of <code>df = prec.ds_balance(streamflow, weight_index=2)</code> (<code>df.tail(6)</code>).", "table"),
    ("streamflow-tools.html", 'print(f"Baseflow Index: {bfi:.3f}")', "bfi", "both",
     "<code>streamflow.BFI(block_size=5, plot=True)</code>.", "last"),
    ("streamflow-tools.html", "streamflow.plot_annual_ts(ds, values='std')", "annual_ts", "fig",
     "<code>streamflow.plot_annual_ts(ds, starting_month=8)</code>.", None),
    ("benchmarks.html", "nash['optimal_n'], nash['optimal_k']", "benchmarks", "txt", None, "nashline"),
    ("benchmarks.html", "prec.benchmark_convolution(streamflow, var='P', plot=True)</code></pre>", "bench_conv_p", "fig", "<code>prec.benchmark_convolution(streamflow, var='P', plot=True)</code>.", None),
    ("benchmarks.html", "prec.benchmark_convolution(streamflow, var='SPI', plot=True)</code></pre>", "bench_conv_spi", "fig", "<code>prec.benchmark_convolution(streamflow, var='SPI', plot=True)</code>.", None),
    ("benchmarks.html", "prec.Dspi_free(streamflow, plot=True)</code></pre>", "bench_dspi_free", "fig", "<code>prec.Dspi_free(streamflow, plot=True)</code>.", None),
    ("benchmarks.html", "prec.benchmark_nash(streamflow, plot=True)</code></pre>", "bench_nash", "fig", "<code>prec.benchmark_nash(streamflow, plot=True)</code>.", None),
    ("benchmarks.html", "prec.benchmark_ihacres(streamflow, driver_var='SPI', plot=True)</code></pre>", "bench_ihacres", "fig", "<code>prec.benchmark_ihacres(streamflow, driver_var='SPI', plot=True)</code>.", None),
    ("benchmarks.html", "prec.analyze_convolution_irf(streamflow, plot=True)</code></pre>", "bench_irf", "fig", "<code>prec.analyze_convolution_irf(streamflow, plot=True)</code>.", None),
    ("visualization.html", "savefig('PATH/my_figure.png')", "plot_scan", "fig",
     "<code>ds.plot_scan(year_ext=(2000,2010))</code>.", None),
    ("visualization.html", "ds.plot_trends(windows=[36], show_spi=True)  # overlay", "plot_trends", "fig",
     "<code>ds.plot_trends(windows=[36], show_spi=True, year_ext=(1990, 2019), figsize=(14, 3.5))</code>.", None),
    ("visualization.html", "Peak deficit over 36 months", "peak_deficit", "txt", None, None),
    ("visualization.html", "ds.plot_monthly_profile(season_shift=True, ax=axs[1])", "monthly_profile", "fig",
     "<code>ds.plot_monthly_profile(var_name='P', season_shift=False, highlight_years=[2000])</code>.", None),
    ("visualization.html", "print(equivalent_precipitation)</code>", "spi_fit", "both",
     "<code>ds.plot_spi_fit(K=3, month=6)</code>.", "last"),
    ("visualization.html", "ds.plot_boundary(ax=axs[0])", "boundary", "fig",
     "<code>ax = ds.plot_boundary(figsize=(14, 5), buffer_deg=0.3, facecolor='lightblue', edgecolor='navy', linewidth=2)</code>, then <code>ax.set_extent([1.5, 17.5, 43.6, 46.9], crs=ccrs.PlateCarree())</code> to widen the frame.", None),
    ("visualization.html", "ds.plot_covariates(streamflow, split_plot=True)", "covariates", "fig",
     "<code>ds.plot_covariates(streamflow, year_ext=(2000, 2019))</code>.", None),
    ("visualization.html", "name='Po_basin', out_dir='exports') # explicit column", "export", "txt", None, None),
    ("visualization.html", "plt.tight_layout()</code>", "diy_heatmap", "fig",
     "The SPI 1–K heatmap of the example.", None),
    ("spatial.html", "print(ds.spatial_timestamp)                       # [8, 2003]", "spatial_sidi", "txt", None, "last2"),
    ("spatial.html", "ds.spatial_sidi(timestamp=(1, 2022))\nds.plot_spatial(var='SIDI')", "spatial_seasonal", "fig",
     "Way 1 with <code>timestamp=(1, 2019)</code>: the test data end in 2019, so January 2022 is not available.", None),
    ("spatial.html", "print(ds.reverse_SPI_grid[60].shape)", "spatial_spi", "txt", None, "last2"),
    ("spatial.html", "ds.plot_spatial(var='SPI', month_scale=12, ax=axs[2])", "plot_spatial", "fig",
     "<code>ds.plot_spatial(var='SIDI', weight_index=0, title='SIDI (equal weights) — August 2003')</code>.", None),
    ("statistics.html", 'print("July:",    results_by_month[7]["recommendation"])', "test_standardization", "both",
     "<code>test_standardization(data)</code> on August precipitation. The twelve per-month report blocks of the grouped call are omitted from the output.", "nowarn"),
    ("statistics.html", "ds.ts, dist=\"gamma\", groups=ds.m_cal[:, 0]", "fit_distribution", "both",
     "<code>fit_distribution_stats(data, dist=\"gamma\")</code> on February precipitation.", "nowarn"),
    ("statistics.html", "calculation_method=f_spei   # Pearson III\n)</code></pre></div>", "workflow_a", "txt", None, "tail12"),
    ("statistics.html", "plot_cdf_comparison(data, dist=\"pearson3\", unit=\"mm\")", "cdf_comparison", "fig",
     "<code>plot_cdf_comparison(data, dist=\"gamma\", params=stats_gamma[\"params\"], unit=\"mm\")</code>.", None),
]


def clean(text, how):
    lines, skip = [], False
    for l in text.splitlines():
        if "Warning:" in l:
            skip = True          # the warning and the source line printed after it
            continue
        if skip and l.startswith("  "):
            skip = False
            continue
        skip = False
        lines.append(l)
    if how == "nowarn" or how is None:
        return "\n".join(lines).strip()
    if how == "last":
        return lines[-1] if lines else ""
    if how == "last2":
        return "\n".join(lines[-2:])
    if how == "table":
        i = next((k for k, l in enumerate(lines) if l.strip().startswith("month")), 0)
        return "\n".join(lines[i:])
    if how == "nashline":
        return next((l for l in lines if l[:1].isdigit()), "")
    if how == "tail12":
        return "\n".join(lines[-12:])
    if how == "first":
        return lines[0] if lines else ""
    if how == "short":
        out = []
        for l in lines:
            out.append(l)
            if len(out) >= 8:
                out.append(" ...")
                break
        return "\n".join(out)
    if how == "boot":
        i = next((k for k, l in enumerate(lines) if "bootstrap peak summary" in l), None)
        if i is None:
            return ""
        j = next((k for k in range(i, len(lines)) if "Most economical" in lines[k]), i + 11)
        return "\n".join(lines[i:j + 1])
    return "\n".join(lines)


def block(shot, kind, caption, how):
    parts = []
    txt = IMG / f"{shot}.txt"
    png = IMG / f"{shot}.png"
    if kind in ("txt", "both") and txt.exists():
        t = clean(txt.read_text(), how)
        if t:
            parts.append(f'<pre class="uscita"><code>{html.escape(t)}</code></pre>')
            if caption and kind == "txt":
                parts.append(f'<p class="didascalia">{caption}</p>')
    if kind in ("fig", "both") and png.exists():
        cap = f"<figcaption>{caption}</figcaption>" if caption else ""
        parts.append(f'<figure class="fig"><img src="img/{shot}.png" alt="" loading="lazy">{cap}</figure>')
    if not parts:
        return ""
    return f"<!--fig:{shot}-->" + "\n".join(parts) + f"<!--/fig:{shot}-->"


def main():
    pages = {}
    for page, anchor, shot, kind, caption, how in ENTRIES:
        s = pages.get(page) or (HTML / page).read_text()
        s = re.sub(rf"\n?<!--fig:{shot}-->.*?<!--/fig:{shot}-->", "", s, flags=re.S)
        a = s.find(anchor)
        if a < 0:
            print("anchor not found:", page, shot)
            pages[page] = s
            continue
        end = s.find("</pre>", a)
        p_end = s.find("</p>", a)
        if p_end != -1 and (end == -1 or p_end < end):
            # anchor in a paragraph: after the table that follows it, if any
            t = s.find("</table></div>", a)
            h = s.find("<h2", a)
            end = t + len("</table></div>") if t != -1 and (h == -1 or t < h) else p_end + 4
        else:
            end += len("</pre>")
            if s.startswith("</div>", end):      # code inside an example box
                end += len("</div>")
        b = block(shot, kind, caption, how)
        if not b:
            print("nothing to insert:", page, shot)
        else:
            s = s[:end] + "\n" + b + s[end:]
        pages[page] = s
    for page, s in pages.items():
        (HTML / page).write_text(s)
    print("done")


if __name__ == "__main__":
    main()

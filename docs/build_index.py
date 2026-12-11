"""Search index and link check for the HTML guide in docs/html/.

The pages are written by hand. After adding or editing one, run

    python docs/build_index.py

It does three things:
  1. gives an ``id`` to every <h2>/<h3> that has none (written back into the page);
  2. writes assets/search-index.js: page list (menu order, sections) and, for every
     heading, the method names quoted in its section, so the search box finds them;
  3. reports internal links that point to a missing page or anchor.

To add a page: create the .html (copy the skeleton of any page) and add a line to PAGES.
"""
import html
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent / "html"

# menu order: file, title, section, extra search words
PAGES = [
    ("index.html", "Home", "Start", "introduction install essentials"),
    ("getting-started.html", "Getting started", "Start", "setup netcdf shapefile arrays ts m_cal"),
    ("concepts.html", "Core concepts", "First steps", "DSO SIDI CDN spi_like_set weighting scheme baseline glossary"),
    ("parameters.html", "Key parameters", "First steps", "K threshold baseline weight_index rolling verbose"),
    ("index-families.html", "Index families", "First steps", "calculation_method f_kde f_spi f_spei f_zscore gamma pearson kde custom"),
    ("classes.html", "The six classes", "First steps", "Precipitation Streamflow Pet Balance Temperature Teleindex SPI SQI SPEI SPETI STI"),
    ("deficit.html", "Trends and deficit", "Analyses", "find_trends deficit mm anomaly reverse SPI volume"),
    ("calibration.html", "SIDI calibration", "Analyses", "analyze_correlation set_optimal_SIDI seasonal optimal K R2 streamflow"),
    ("bootstrap.html", "SIDI Calibration | Bootstrap uncertainty", "Analyses", "n_boot block bootstrap confidence interval CI summary mean age"),
    ("streamflow-tools.html", "Streamflow tools", "Analyses", "gap filling lag BFI baseflow ds_balance water balance"),
    ("benchmarks.html", "Benchmarks", "Analyses", "Nash IHACRES kernel convolution OLS"),
    ("visualization.html", "Plots", "Plots and maps", "plot figure matplotlib export csv"),
    ("spatial.html", "Maps", "Plots and maps", "spatial grid pixel map"),
    ("statistics.html", "Statistical diagnostics", "Statistics", "distribution fit KS AIC goodness test"),
    ("reference.html", "Reference", "Reference", "API signatures methods functions"),
    ("common-errors.html", "Common errors", "Reference", "error ValueError TypeError troubleshooting"),
]

HEAD_RE = re.compile(r"<(h[23])((?:\s[^>]*)?)>(.*?)</\1>", re.S)
TAGS = re.compile(r"<[^>]+>")


def text(s):
    return html.unescape(TAGS.sub("", s)).strip()


def slug(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def main():
    files = {f for f, *_ in PAGES}
    missing = [f for f in files if not (HERE / f).exists()]
    extra = sorted(p.name for p in HERE.glob("*.html") if p.name not in files)
    if missing:
        sys.exit(f"pages listed but missing: {missing}")
    if extra:
        print(f"warning: pages not in the menu: {extra}")

    anchors, index = {}, []
    for f, title, section, words in PAGES:
        path = HERE / f
        src = path.read_text(encoding="utf-8")
        ids = set(re.findall(r'\sid="([^"]+)"', src))
        heads = []

        def add_id(m):
            tag, attrs, inner = m.groups()
            hid = re.search(r'\sid="([^"]+)"', attrs or "")
            if hid:
                hid = hid.group(1)
            else:
                base = hid = slug(text(inner))
                n = 2
                while hid in ids:
                    hid, n = f"{base}-{n}", n + 1
                ids.add(hid)
                attrs = f'{attrs or ""} id="{hid}"'
            heads.append([int(tag[1]), text(inner), hid, m.end()])
            return f"<{tag}{attrs}>{inner}</{tag}>"

        new = HEAD_RE.sub(add_id, src)
        if new != src:
            path.write_text(new, encoding="utf-8")
        anchors[f] = set(re.findall(r'\sid="([^"]+)"', new))

        # method names quoted in each section (between this heading and the next)
        main_end = new.find("</main>")
        out = []
        for k, (lvl, t, hid, _) in enumerate(heads):
            start = new.find(f'id="{hid}"')
            nxt = new.find(f'id="{heads[k + 1][2]}"') if k + 1 < len(heads) else main_end
            body = new[start:nxt]
            kw = sorted(set(re.findall(r"<code[^>]*>([A-Za-z_][\w.]*)(?:\(\))?</code>", body)) - {"None", "True", "False"})
            out.append([lvl, t, hid, " ".join(kw)])
        index.append(dict(file=f, title=title, section=section, words=words, heads=out))
        print(f"{f:<24} {len(out):>3} headings")

    # internal link check
    bad = 0
    for f, *_ in PAGES:
        for href in re.findall(r'href="([^"]+)"', (HERE / f).read_text(encoding="utf-8")):
            if re.match(r"^[a-z]+:", href) or href.startswith("assets/"):
                continue
            page, _, anchor = href.partition("#")
            page = page or f
            if page not in anchors:
                print(f"  broken link in {f}: {href} (no page)")
                bad += 1
            elif anchor and anchor not in anchors[page]:
                print(f"  broken link in {f}: {href} (no anchor)")
                bad += 1

    (HERE / "assets" / "search-index.js").write_text(
        "/* Generated by docs/build_index.py: do not edit by hand. */\nconst PAGES = "
        + json.dumps(index, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    print(f"search index written; {bad} broken links")


if __name__ == "__main__":
    main()

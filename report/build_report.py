"""Build report/Agentic_Swing_Trade_Report.pdf from report/REPORT.md.

Pipeline:
  1. draw the two figures (architecture, agent graph) with matplotlib
  2. markdown -> HTML (tables extension), wrap in report.css, placeholders for page numbers
  3. print with headless Chrome (CDP Page.printToPDF, so a footer page number can be set)
  4. read the PDF with pdfplumber, map heading -> page, fill TOC and contribution page numbers
  5. re-render until the map is stable (max 4 passes)
  6. print the page count and the section -> page map

Only reads the repo; writes the PDF and the two figures under report/.
"""
from __future__ import annotations

import base64
import csv
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import markdown
import pdfplumber
import websocket

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
SRC_MD = REPORT_DIR / "REPORT.md"
CSS = REPORT_DIR / "report.css"
OUT_PDF = REPORT_DIR / "Agentic_Swing_Trade_Report.pdf"
FIG_ARCH = REPORT_DIR / "figures" / "architecture.png"
FIG_GRAPH = REPORT_DIR / "figures" / "agent_graph.png"
CONTRIB = REPORT_DIR / "contributions.csv"

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# ordered section keys: (key, heading text as printed, TOC label)
SECTIONS = [
    ("1", "Agentic Swing-Trade Intelligence", "Cover Page"),
    ("2", "Team Contribution Table", "Team Contribution Table"),
    ("3", "Table of Contents", "Table of Contents"),
    ("4", "4. Problem Statement", "Problem Statement"),
    ("5", "5. Objectives", "Objectives"),
    ("6", "6. Proposed Methodology and Solution", "Proposed Methodology and Solution"),
    ("6.1", "6.1 Data and the time rule", "Data and the time rule"),
    ("6.2", "6.2 System architecture", "System architecture, retrieval and event memory"),
    ("6.3", "6.3 The seven agents", "The seven agents and the LangGraph flow"),
    ("6.4", "6.4 The Critic", "The Critic"),
    ("6.5", "6.5 Baselines and the backtester", "Baselines and the backtester"),
    ("6.6", "6.6 Evaluation design", "Evaluation design"),
    ("7", "7. Experiments and Implementation", "Experiments and Implementation Details"),
    ("8", "8. Results", "Results"),
    ("8.1", "8.1 Price models", "Price models on the test window"),
    ("8.2", "8.2 Agents against the baselines", "Agents against the baselines"),
    ("8.3", "8.3 The v2 rules", "The v2 rules and the v3 rule search"),
    ("8.4", "8.4 Transaction costs", "Transaction costs"),
    ("8.5", "8.5 Ablations", "Ablations"),
    ("8.6", "8.6 The Critic", "The Critic's effect"),
    ("8.7", "8.7 Calibration", "Calibration, hidden names and explanation quality"),
    ("8.8", "8.8 Worked example", "Worked example"),
    ("9", "9. Concluding Remarks", "Concluding Remarks"),
    ("10", "10. References", "References"),
]

# A contribution token in contributions.csv is either
#   a section number        -> that section's page range       ("6.4", "8.1")
#   "Figure N"              -> the page its caption is printed on
#   section (qualifier)     -> the page of the paragraph that carries that part of the
#                              section, e.g. "7 (dashboard)" for the dashboard paragraph
# Tokens are separated by ";".
FIGURES = {
    "Figure 1": "Figure 1. Data path",
    "Figure 2": "Figure 2. LangGraph topology",
    "Figure 3": "Figure 3. Equity of the agents",
    "Figure 4": "Figure 4. Net return against",
    "Figure 5": "Figure 5. Dashboard Overview",
}

ANCHORS = {
    ("7", "implementation"): "from the DuckDB views and stage tables",
    ("7", "dashboard"): "The Streamlit dashboard reads only",
}

# the dashboard screenshot and the two result figures are capped a little shorter so the
# report stays inside twelve pages; references are set slightly smaller
EXTRA_CSS = """
img[src*="v1_v2_equity"], img[src*="cost_sensitivity"] { max-height: 48mm; }
img[src*="dashboard"] { max-height: 52mm; }
div.refs { font-size: 9.4pt; line-height: 1.24; }
div.refs p { margin-bottom: 2.4pt; }
"""

NAVY = "#1f3a5f"
INK = "#1a1a1a"
LIGHT = "#f4f6f9"


# ---------------------------------------------------------------- figures
def _fig_setup(w, h, xlim, ylim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return plt, fig, ax


def _box(ax, x, y, w, h, text, fs=7.2, fc=LIGHT, weight="normal", ec=NAVY, lw=0.9):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.05",
            linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, weight=weight, linespacing=1.4, zorder=3)


def _arrow(ax, x1, y1, x2, y2, rad=0.0, lw=0.9):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=lw,
                        shrinkA=0.5, shrinkB=0.5,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=1,
    )


def _elbow(ax, pts, head=True):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=NAVY, lw=0.9, solid_capstyle="butt", zorder=1)
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.9, shrinkA=0, shrinkB=0.5),
                    zorder=1)


def draw_architecture():
    plt, fig, ax = _fig_setup(11.0, 3.9, 13.0, 4.6)
    ax.set_ylim(0.45, 4.22)

    y0, h = 1.55, 1.25
    _box(ax, 0.12, y0, 1.55, h, "Data lake\nNSE · FRED", fs=10.2)
    _box(ax, 1.93, y0, 1.60, h, "Point-in-time\nstore", fs=10.2)
    _box(ax, 5.68, y0, 1.45, h, "Agent desk\n7 agents", fs=10.2)
    _box(ax, 7.39, y0, 1.62, h, "Backtester\nIndian costs", fs=10.2)
    _box(ax, 9.27, y0, 1.55, h, "Evaluation\nmetrics", fs=10.2)
    _box(ax, 11.08, y0, 1.55, h, "Dashboard\nStreamlit", fs=10.2)

    # decision-input column
    cx, cw = 3.80, 1.62
    top, bot = 3.87, 0.63
    _box(ax, cx, bot, cw, top - bot, "", fc="#ffffff", lw=0.9)
    ax.text(cx + cw / 2, top + 0.17, "Decision inputs", ha="center", va="center",
            fontsize=10.2, weight="bold", color=NAVY)
    items = [
        "Features and setups",
        "Catalyst calendar",
        "Retrieval:\nBM25 + vectors",
        "Event memory",
        "Price models:\nARIMA, LSTM, TFT",
    ]
    ih, gap = 0.52, 0.10
    start = top - 0.20 - ih
    for i, t in enumerate(items):
        _box(ax, cx + 0.07, start - i * (ih + gap), cw - 0.14, ih, t, fs=8.0)

    for x1, x2 in [(1.67, 1.93), (3.53, 3.80), (5.42, 5.68), (7.13, 7.39), (9.01, 9.27), (10.82, 11.08)]:
        _arrow(ax, x1, y0 + h / 2, x2, y0 + h / 2, lw=1.2)

    fig.savefig(FIG_ARCH, dpi=240)
    plt.close(fig)


def draw_agent_graph():
    plt, fig, ax = _fig_setup(11.0, 3.9, 13.0, 5.45)
    ax.set_ylim(1.40, 5.32)

    rowy, h = 4.05, 0.80
    _box(ax, 0.12, rowy, 1.34, h, "Planner", fs=9.6)
    _box(ax, 1.74, rowy, 1.30, h, "Send\nfan-out", fs=9.6, fc="#e6ecf4")
    _box(ax, 3.32, rowy, 1.34, h, "Retriever", fs=9.6)
    _box(ax, 4.92, rowy + 0.52, 1.28, 0.62, "Bull", fs=9.6)
    _box(ax, 4.92, rowy - 0.52, 1.28, 0.62, "Bear", fs=9.6)
    _box(ax, 6.44, rowy, 1.28, h, "Rebuttals", fs=9.6)
    _box(ax, 7.98, rowy, 1.36, h, "Forecaster", fs=9.6)
    _box(ax, 9.60, rowy, 1.32, h, "Critic", fs=9.6)

    _box(ax, 11.30, 3.30, 1.58, 1.85,
         "accept → plan\n\nrevise ≤ 2 → back\n\nreject → discard", fs=9.0)
    _box(ax, 11.30, 1.70, 1.58, 0.80, "Plan + trace", fs=9.4)
    _box(ax, 9.25, 1.70, 1.45, 0.80, "Exit Monitor", fs=9.4)

    _arrow(ax, 1.46, rowy + h / 2, 1.74, rowy + h / 2, lw=1.1)
    _arrow(ax, 3.04, rowy + h / 2, 3.32, rowy + h / 2, lw=1.1)
    _elbow(ax, [(4.66, rowy + 0.28), (4.79, rowy + 0.28), (4.79, rowy + 0.83), (4.92, rowy + 0.83)])
    _elbow(ax, [(4.66, rowy + 0.28), (4.79, rowy + 0.28), (4.79, rowy - 0.21), (4.92, rowy - 0.21)])
    _elbow(ax, [(6.20, rowy + 0.83), (6.32, rowy + 0.83), (6.32, rowy + 0.28), (6.44, rowy + 0.28)])
    _elbow(ax, [(6.20, rowy - 0.21), (6.32, rowy - 0.21), (6.32, rowy + 0.28), (6.44, rowy + 0.28)])
    _arrow(ax, 7.72, rowy + h / 2, 7.98, rowy + h / 2, lw=1.1)
    _arrow(ax, 9.34, rowy + h / 2, 9.60, rowy + h / 2, lw=1.1)
    _arrow(ax, 10.92, rowy + 0.55, 11.30, rowy + 0.55, lw=1.1)

    # revise loop: verdict -> back to Forecaster
    _elbow(ax, [(11.30, 3.98), (11.10, 3.98), (11.10, 3.05), (8.66, 3.05), (8.66, 4.05)])
    # accepted plan written out, then the Exit Monitor during the hold
    _arrow(ax, 12.09, 3.30, 12.09, 2.50, lw=1.1)
    ax.annotate("", xy=(10.70, 2.14), xytext=(11.30, 2.14),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(11.30, 1.96), xytext=(10.70, 1.96),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text(10.98, 1.55, "hold", ha="center", va="center", fontsize=7.4, color="#555555")

    fig.savefig(FIG_GRAPH, dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------- html
def contrib_table(pages: dict[str, int], ranges: dict[str, tuple[int, int]],
                  figs: dict[str, int], anchors: dict[tuple[str, str], int]) -> str:
    rows = list(csv.DictReader(CONTRIB.open()))
    out = [
        '<table class="contrib">',
        "<thead><tr><th>Team Member</th><th>Role</th><th>Contribution</th><th>Page(s)</th></tr></thead>",
        "<tbody>",
    ]
    for r in rows:
        nums: list[int] = []
        for token in [p.strip() for p in r["report_sections"].split(";") if p.strip()]:
            nums.extend(_token_pages(token, pages, ranges, figs, anchors))
        pages_txt = _compress(sorted(set(n for n in nums if n > 0)))
        out.append(
            f'<tr><td>{r["member"]}</td><td>{r["role"]}</td>'
            f"<td>{r['contribution']}</td><td>{pages_txt}</td></tr>"
        )
    out += ["</tbody>", "</table>"]
    return "\n".join(out)


def _token_pages(token: str, pages: dict[str, int], ranges: dict[str, tuple[int, int]],
                 figs: dict[str, int], anchors: dict[tuple[str, str], int]) -> list[int]:
    """Pages a contribution token covers: a figure caption, an anchored paragraph or a section range."""
    if token in figs:
        return [figs[token]] if figs.get(token) else []
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(?:\(([^)]*)\))?$", token)
    if not m:
        return []
    key, qual = m.group(1), (m.group(2) or "").strip().lower()
    if qual:
        page = anchors.get((key, qual))
        if page:
            return [page]
    lo, hi = ranges.get(key, (0, 0))
    return list(range(lo, hi + 1)) if lo else []


def _compress(nums: list[int]) -> str:
    if not nums:
        return "?"
    runs, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        runs.append((start, prev))
        start = prev = n
    runs.append((start, prev))
    parts = []
    for a, b in runs:
        parts.append(str(a) if a == b else f"{a}–{b}")
    return ", ".join(parts)


def build_html(pages: dict[str, int], ranges: dict[str, tuple[int, int]],
               figs: dict[str, int] | None = None,
               anchors: dict[tuple[str, str], int] | None = None) -> str:
    text = SRC_MD.read_text()
    text = text.replace("<!--CONTRIB_TABLE-->",
                        contrib_table(pages, ranges, figs or {}, anchors or {}))
    body = markdown.markdown(text, extensions=["tables", "md_in_html", "attr_list"])

    def rep(m):
        key = m.group(1)
        return str(pages.get(key, "?"))

    body = re.sub(r"@@([0-9.]+)@@", rep, body)

    # paragraph that holds only an image -> figure with a caption from the alt text
    def figsub(m):
        inner = m.group(1)
        alt = re.search(r'alt="([^"]*)"', inner)
        img = re.sub(r'\s*alt="[^"]*"', "", inner)
        cap = f"<figcaption>{alt.group(1)}</figcaption>" if alt else ""
        return f"<figure>{img}{cap}</figure>"

    body = re.sub(r"<p>\s*(<img [^>]*>)\s*</p>", figsub, body)

    # absolute file paths, so the HTML can live in a temp directory
    body = re.sub(r'src="(figures/[^"]+)"', lambda m: f'src="file://{REPORT_DIR / m.group(1)}"', body)

    css = CSS.read_text()
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Agentic Swing-Trade Intelligence: A Multi-Agent System for Event-Driven, Explainable Swing-Trade Forecasting on NSE Stocks</title>
<style>{css}</style><style>{EXTRA_CSS}</style></head>
<body>{body}</body></html>"""


# ---------------------------------------------------------------- chrome print
FOOTER = (
    '<div style="width:100%;margin:0 18mm;font-family:Georgia,serif;font-size:8.5pt;'
    'color:#555555;display:flex;justify-content:space-between;">'
    "<span>Agentic Swing-Trade Intelligence &mdash; Group 5</span>"
    '<span class="pageNumber"></span></div>'
)


class Chrome:
    def __init__(self, port: int = 9333):
        self.port = port
        self.profile = tempfile.mkdtemp(prefix="chrome-report-")
        self.proc = subprocess.Popen(
            [CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
             "--no-default-browser-check", "--allow-file-access-from-files",
             f"--remote-debugging-port={port}", f"--user-data-dir={self.profile}",
             "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.ws_url = self._wait_version()

    def _wait_version(self) -> str:
        url = f"http://127.0.0.1:{self.port}/json/version"
        for _ in range(120):
            try:
                with urllib.request.urlopen(url, timeout=1) as r:
                    return json.loads(r.read())["webSocketDebuggerUrl"]
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Chrome did not open its debugging port")

    def _page_ws(self, file_url: str) -> str:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/json/new?{urllib.parse.quote(file_url, safe=':/')}",
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())["webSocketDebuggerUrl"]

    def print_pdf(self, html_path: Path, out: Path) -> None:
        ws = websocket.create_connection(self._page_ws(f"file://{html_path}"), timeout=60)
        mid = [0]

        def call(method, params=None, wait=True):
            mid[0] += 1
            ws.send(json.dumps({"id": mid[0], "method": method, "params": params or {}}))
            while True:
                msg = json.loads(ws.recv())
                if msg.get("id") == mid[0]:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']}")
                    return msg.get("result", {})

        call("Page.enable")
        call("Page.navigate", {"url": f"file://{html_path}"})
        time.sleep(1.8)
        res = call("Page.printToPDF", {
            "printBackground": True,
            "preferCSSPageSize": True,
            "displayHeaderFooter": True,
            "headerTemplate": "<div></div>",
            "footerTemplate": FOOTER,
            "marginTop": 0.71,      # 18 mm
            "marginBottom": 0.79,   # 20 mm
            "marginLeft": 0.71,
            "marginRight": 0.71,
            "scale": 1.0,
        })
        out.write_bytes(base64.b64decode(res["data"]))
        ws.close()

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)


import urllib.parse


# ---------------------------------------------------------------- page mapping
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def map_sections(pdf: Path) -> tuple[dict[str, int], int]:
    return map_sections_from(pdf_texts(pdf))


def pdf_texts(pdf: Path) -> list[str]:
    with pdfplumber.open(pdf) as doc:
        return [norm(p.extract_text() or "") for p in doc.pages]


def find_needle(pages: list[str], needle: str) -> int:
    """1-based page of the first page that contains the text, or 0."""
    target = norm(needle)
    return next((i + 1 for i, t in enumerate(pages) if target in t), 0)


def figure_pages(pages: list[str]) -> dict[str, int]:
    return {name: find_needle(pages, needle) for name, needle in FIGURES.items()}


def anchor_pages(pages: list[str]) -> dict[tuple[str, str], int]:
    return {key: find_needle(pages, needle) for key, needle in ANCHORS.items()}


def map_sections_from(pages: list[str]) -> tuple[dict[str, int], int]:
    toc_idx = next((i for i, t in enumerate(pages) if "Table of Contents" in t), 2)
    found: dict[str, int] = {"1": 1, "2": 2, "3": toc_idx + 1}
    search_from = toc_idx + 1
    for key, heading, _ in SECTIONS[3:]:
        needle = norm(heading)
        hit = next((i for i in range(search_from, len(pages)) if needle in pages[i]), None)
        if hit is not None:
            found[key] = hit + 1
            search_from = hit
    return found, len(pages)


def ranges_from(pages: dict[str, int], n_pages: int) -> dict[str, tuple[int, int]]:
    keys = [k for k, _, _ in SECTIONS]
    out = {}
    for i, k in enumerate(keys):
        lo = pages.get(k, 0)
        if not lo:
            out[k] = (0, 0)
            continue
        nxt = next((pages[j] for j in keys[i + 1:] if pages.get(j, 0) > lo), None)
        out[k] = (lo, (nxt - 1) if nxt else n_pages)
    return out


def main() -> int:
    FIG_ARCH.parent.mkdir(parents=True, exist_ok=True)
    draw_architecture()
    draw_agent_graph()

    tmp = Path(tempfile.mkdtemp(prefix="report-html-"))
    html_path = tmp / "report.html"

    pages: dict[str, int] = {}
    ranges: dict[str, tuple[int, int]] = {}
    figs: dict[str, int] = {}
    anchors: dict[tuple[str, str], int] = {}
    chrome = Chrome()
    try:
        for attempt in range(1, 5):
            html_path.write_text(build_html(pages, ranges, figs, anchors), encoding="utf-8")
            chrome.print_pdf(html_path, OUT_PDF)
            texts = pdf_texts(OUT_PDF)
            found, n_pages = map_sections_from(texts)
            new_ranges = ranges_from(found, n_pages)
            new_figs, new_anchors = figure_pages(texts), anchor_pages(texts)
            print(f"pass {attempt}: {n_pages} pages, map "
                  + ", ".join(f"{k}->{v}" for k, v in found.items()))
            if (found, new_ranges, new_figs, new_anchors) == (pages, ranges, figs, anchors):
                break
            pages, ranges, figs, anchors = found, new_ranges, new_figs, new_anchors
        else:
            html_path.write_text(build_html(pages, ranges, figs, anchors), encoding="utf-8")
            chrome.print_pdf(html_path, OUT_PDF)
    finally:
        chrome.close()
        shutil.rmtree(tmp, ignore_errors=True)

    texts = pdf_texts(OUT_PDF)
    found, n_pages = map_sections_from(texts)
    ranges = ranges_from(found, n_pages)
    figs, anchors = figure_pages(texts), anchor_pages(texts)
    print(f"\nfinal: {OUT_PDF.name}, {n_pages} pages, {OUT_PDF.stat().st_size / 1024:.0f} kB")
    print("section -> page")
    for key, _, label in SECTIONS:
        lo, hi = ranges.get(key, (0, 0))
        if lo:
            span = f"{lo}" if lo == hi else f"{lo}-{hi}"
            print(f"  {key:>4}  {label:<52} {span}")
    missing = [k for k, _, _ in SECTIONS if not found.get(k)]
    if missing:
        print(f"  headings not found: {missing}")
    print("figure caption -> page")
    for name, page in figs.items():
        print(f"  {name:<10} {page or '?'}")
    print("anchored paragraph -> page")
    for (key, qual), page in anchors.items():
        print(f"  {key} ({qual}): {page or '?'}")
    print("\ncontribution table")
    print(f"  {'member':<20} {'sections':<34} pages")
    for r in csv.DictReader(CONTRIB.open()):
        nums: list[int] = []
        for token in [p.strip() for p in r["report_sections"].split(";") if p.strip()]:
            nums.extend(_token_pages(token, found, ranges, figs, anchors))
        print(f"  {r['member']:<20} {r['report_sections']:<34} "
              f"{_compress(sorted(set(n for n in nums if n > 0)))}")
    if n_pages > 12:
        print(f"\nWARNING: {n_pages} pages, over the 12-page limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

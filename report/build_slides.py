"""Build report/Agentic_Swing_Trade_Presentation.pptx (16:9, white, one accent colour).

17 slides in report order, 6 members x 2 minutes: Jithu opens (title, team, problem,
objectives), then the report's own order: Sruthi data, Mridul architecture, Reventh agents,
Rudresh critic and backtester, Sruthi implementation, Guru dashboard, Rudresh results, rules
and ablations, Mridul checks, Reventh the worked example, Guru conclusions. About 2 minutes each. Every
slide's notes start with "Presenter: <name> (~N s)". Every number is copied from
report/figures/eval/*.csv, data/runs/*/metrics.json or config.yaml; nothing is typed
from memory.
"""
from __future__ import annotations

import csv
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
OUT = REPORT / "Agentic_Swing_Trade_Presentation.pptx"
EVAL = REPORT / "figures" / "eval"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
INK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0x5A, 0x6B, 0x80)
LIGHT = RGBColor(0xEE, 0xF1, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

TITLE_FONT = "Georgia"
BODY_FONT = "Calibri"

W, H = 13.333, 7.5
MARGIN = 0.75
CONTENT_W = W - 2 * MARGIN


# ---------------------------------------------------------------- helpers
def new_slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = WHITE
    return s


def textbox(slide, x, y, w, h, text, size=18, bold=False, color=INK, font=BODY_FONT,
            align=PP_ALIGN.LEFT, space_after=6, line=1.15, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = font
    return tb


def bullets(slide, x, y, w, h, items, size=19, color=INK, space=11, bullet_pt=0.28):
    """Bulleted paragraphs; a leading '**' marks the bold lead-in of an item."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        p.line_spacing = 1.14
        pPr = p._pPr if p._pPr is not None else p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(bullet_pt + 0.22))))
        pPr.set("indent", str(int(-Inches(0.22))))
        mark = "\u2022   "
        r0 = p.add_run()
        r0.text = mark
        r0.font.size = Pt(size)
        r0.font.color.rgb = NAVY
        r0.font.name = BODY_FONT
        bold_lead, rest = (item.split("||", 1) + [""])[:2] if "||" in item else ("", item)
        if bold_lead:
            rb = p.add_run()
            rb.text = bold_lead
            rb.font.size = Pt(size)
            rb.font.bold = True
            rb.font.color.rgb = color
            rb.font.name = BODY_FONT
        r = p.add_run()
        r.text = rest
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.name = BODY_FONT
    return tb


def title(slide, text, kicker=None):
    y = 0.42
    if kicker:
        textbox(slide, MARGIN, 0.30, CONTENT_W, 0.3, kicker.upper(), size=11, color=GREY, bold=True)
        y = 0.55
    textbox(slide, MARGIN, y, CONTENT_W, 0.75, text, size=30, bold=True, color=NAVY, font=TITLE_FONT)
    bar = slide.shapes.add_shape(1, Inches(MARGIN), Inches(y + 0.72), Inches(1.5), Inches(0.035))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False


def footer(slide, n):
    textbox(slide, MARGIN, H - 0.55, 8.0, 0.3,
            "Agentic Swing-Trade Intelligence  \u00b7  Capstone Project, Group 5",
            size=10, color=GREY)
    textbox(slide, W - MARGIN - 0.8, H - 0.55, 0.8, 0.3, str(n), size=10, color=GREY, align=PP_ALIGN.RIGHT)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def table(slide, data, x, y, w, col_widths, font=12.5, header_font=12.5, row_h=0.42,
          header_h=0.46, align_right=None, total_w=None):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w),
                                   Inches(header_h + row_h * (rows - 1)))
    tbl = shape.table
    tbl.first_row = True
    tbl.horz_banding = False
    total = sum(col_widths)
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Emu(int(Inches(w) * cw / total))
    tbl.rows[0].height = Inches(header_h)
    for i in range(1, rows):
        tbl.rows[i].height = Inches(row_h)

    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (WHITE if i % 2 else LIGHT)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (align_right and j in align_right and i > 0) else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(header_font if i == 0 else font)
            r.font.bold = i == 0
            r.font.color.rgb = WHITE if i == 0 else INK
            r.font.name = BODY_FONT
    return shape


def picture(slide, path, x, y, max_w, max_h):
    from PIL import Image

    with Image.open(path) as im:
        pw, ph = im.size
    ratio = min(max_w / pw, max_h / ph)
    w, h = pw * ratio, ph * ratio
    slide.shapes.add_picture(str(path), Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2),
                             Inches(w), Inches(h))


def f(x, nd=1):
    return f"{x:.{nd}f}"


def pct(x, nd=1):
    return f"{x * 100:.{nd}f}%"


# ---------------------------------------------------------------- slide builders
def s_title(prs):
    s = new_slide(prs)
    textbox(s, MARGIN, 1.15, 11.6, 0.35, "CAPSTONE PROJECT \u2014 GROUP 5", size=13, color=GREY, bold=True)
    textbox(s, MARGIN, 1.62, 11.9, 2.5,
            "Agentic Swing-Trade Intelligence", size=46, bold=True, color=NAVY, font=TITLE_FONT, line=1.05)
    textbox(s, MARGIN, 2.62, 11.4, 0.9,
            "A multi-agent system for event-driven, explainable swing-trade forecasting on NSE stocks",
            size=20, color=INK, line=1.2)
    bar = s.shapes.add_shape(1, Inches(MARGIN), Inches(3.62), Inches(2.0), Inches(0.045))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False
    names = ("Jithu Tagore   \u00b7   Sruthi Narayanan   \u00b7   Mridul Shan   \u00b7   "
             "Reventh Noel   \u00b7   Rudresh Narwal   \u00b7   Guru Raghavendran")
    textbox(s, MARGIN, 3.95, 11.9, 0.5, names, size=15, color=INK)
    textbox(s, MARGIN, 4.42, 11.9, 0.4, "30 November 2026", size=14, color=GREY)
    footer(s, 1)
    notes(s, "Jithu opens. One sentence on the problem: Nifty 50 swing traders hold for three to ten days, "
             "and the information that moves prices in that window is mostly announcements, not past prices. "
             "The talk follows the report order, two minutes per member, twelve minutes in all, and every "
             "number on the slides comes from the evaluation tables.")


def s_contrib(prs):
    s = new_slide(prs)
    title(s, "Team contributions", "who built what")
    rows = [("Member", "Role", "Owns")]
    owns = {
        "Jithu Tagore": "LangGraph flow, Planner, Exit Monitor, traces",
        "Sruthi Narayanan": "Collectors, point-in-time store, time rule, catalyst inputs",
        "Mridul Shan": "Hybrid retrieval, Retriever agent, citation checker, event memory",
        "Reventh Noel": "Bull and Bear debate, Forecaster, setups, trade-plan schema",
        "Rudresh Narwal": "Price models, backtester with Indian costs, Critic, evaluation",
        "Guru Raghavendran": "Dashboard, explanation study, report and slides",
    }
    for r in csv.DictReader((REPORT / "contributions.csv").open()):
        rows.append((r["member"], r["role"], owns[r["member"]]))
    table(s, rows, MARGIN, 1.72, CONTENT_W, [2.5, 3.1, 6.3], font=14, header_font=13, row_h=0.70, header_h=0.42)
    textbox(s, MARGIN, 6.42, CONTENT_W, 0.3,
            "Run of talk: Jithu 1\u20134 \u00b7 Sruthi 5\u20136 \u00b7 Guru 7 \u00b7 Mridul 8, 15 \u00b7 "
            "Reventh 9\u201310 \u00b7 Rudresh 11\u201314 \u00b7 Guru 16\u201317",
            size=10, color=GREY)
    footer(s, 2)
    notes(s, "Jithu. Each person owns a package, a file and a check that proves it; the contribution table in "
             "the report adds the page numbers of the sections each member wrote. The split follows the pipeline: "
             "data, retrieval, agents, modelling, orchestration, product.")


def s_problem(prs):
    s = new_slide(prs)
    title(s, "Why event-driven, explainable plans", "problem")
    bullets(s, MARGIN, 1.75, 11.2, 4.6, [
        "Events move Indian stocks||: results, board meetings, RBI, budget, rating actions, order wins, flows.",
        "Swing traders hold 3\u201310 days||: the question is next fortnight\u2019s direction and risk, not value.",
        "Price-only models miss the news||: ARIMA and LSTM see prices and volume, not last night\u2019s filing.",
        "Text models give a number, not an audit trail||: no way to check the claim behind the call.",
        "Long-only cash market, heavy costs||: STT is 0.1% on each leg, stamp duty 0.015% on the buy.",
    ], size=20, space=16)
    textbox(s, MARGIN, 6.35, 11.6, 0.5,
            "What is needed: entry, stop, target, hold and confidence \u2014 with the evidence attached.",
            size=17, color=NAVY, bold=True)
    footer(s, 3)
    notes(s, "Jithu. Our own EDA is the strongest argument for caution: events reliably double the size of the "
             "day-zero move but only 2 of 45 directional event tests beat a random-day control. So the system "
             "must be judged on the plans it produces, not on how convincing the explanation sounds.")


def s_objectives(prs):
    s = new_slide(prs)
    title(s, "Six objectives", "what we set out to do")
    items = [
        ("1", "Daily plans", "up to three Nifty 50 names, 3\u201310 day holds, entry, stop, target, confidence"),
        ("2", "Evidence", "NSE announcements retrieved point-in-time, quoted exactly, checked"),
        ("3", "Fair comparison", "ARIMA, LSTM, TFT, base rate, MA rule, setups, buy-and-hold, Indian costs"),
        ("4", "Ablation", "full system vs price-only, no evidence, no memory, single analyst, no Critic"),
        ("5", "Explanation quality", "citation coverage, quote accuracy, rationale\u2013direction agreement"),
        ("6", "Delivery", "Streamlit dashboard and a reproducible pipeline"),
    ]
    y = 1.72
    for num, head, body in items:
        textbox(s, MARGIN, y, 0.5, 0.4, num, size=22, bold=True, color=NAVY, font=TITLE_FONT)
        textbox(s, MARGIN + 0.55, y + 0.02, 2.45, 0.4, head, size=17, bold=True, color=INK)
        textbox(s, MARGIN + 3.1, y + 0.02, 8.3, 0.5, body, size=17, color=INK)
        y += 0.78
    footer(s, 4)
    notes(s, "Jithu. These are the proposal's objectives, unchanged. The one that shaped everything else is "
             "number three: every strategy trades the same decision days through the same engine, so the "
             "comparison is like for like.")


def s_data(prs):
    s = new_slide(prs)
    title(s, "Data and the time rule", "Sruthi Narayanan \u00b7 data engineering")
    bullets(s, MARGIN, 1.72, 6.3, 4.9, [
        "125,999 daily price rows||, 50 Nifty 50 stocks, 1 Jan 2016 \u2013 6 Nov 2026",
        "74,876 announcements||, 944 board meetings, 854 corporate actions, 5,625 results filings",
        "FRED macro||: five series, 14,140 rows, plus the Nifty 50 and India VIX",
        "Point-in-time readers||: a record informs a forecast only if published_at < as_of",
        "Tests||: a record planted after as_of is never returned",
    ], size=18, space=14)
    # time rule card
    card = s.shapes.add_shape(1, Inches(7.35), Inches(1.78), Inches(5.2), Inches(4.3))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = NAVY
    card.line.width = Pt(0.75)
    card.shadow.inherit = False
    textbox(s, 7.6, 2.0, 4.7, 0.35, "THE TIME RULE", size=12, bold=True, color=GREY)
    rows = [
        ("08:30 IST", "forecast for trading day d"),
        ("09:15 open", "entry at the open of d"),
        ("d\u22121 close", "last price the agents may see"),
        ("18:00 IST", "bhavcopy published, so d is unusable"),
    ]
    y = 2.45
    for a, b in rows:
        textbox(s, 7.6, y, 1.75, 0.3, a, size=15, bold=True, color=NAVY)
        textbox(s, 9.35, y, 3.0, 0.5, b, size=14, color=INK)
        y += 0.82
    textbox(s, 7.6, 5.55, 4.7, 0.4, "Adjusted prices for signals, raw for fills.",
            size=13, color=GREY)
    footer(s, 5)
    notes(s, "Sruthi. The time rule is enforced in the store rather than in the prompts, so a prompt cannot "
             "break it. Because the bhavcopy appears at 18:00, the newest price in a morning forecast is "
             "yesterday's close; that constraint is what makes the backtest honest.")


def s_arch(prs):
    s = new_slide(prs)
    title(s, "System architecture", "one code path for backtest and live")
    picture(s, REPORT / "figures" / "architecture.png", MARGIN, 1.62, CONTENT_W, 4.35)
    bullets(s, MARGIN, 6.05, 11.9, 0.8, [
        "Every stage writes Parquet||, so any layer can be rebuilt and checked on its own.",
    ], size=15)
    footer(s, 6)
    notes(s, "Mridul. Five inputs feed the agent desk: features and setups, the catalyst calendar, hybrid "
             "retrieval over 16,446 indexed documents, event memory over 15,994 past announcements, and the "
             "price models. The dashboard only reads files, so it can never change a result.")


def s_agents(prs):
    s = new_slide(prs)
    title(s, "Seven agents, one bounded debate", "Reventh Noel \u00b7 analysis and forecasting")
    picture(s, REPORT / "figures" / "agent_graph.png", MARGIN, 1.52, CONTENT_W, 3.85)
    bullets(s, MARGIN, 5.45, 11.9, 1.3, [
        "Planner picks up to three setups||, then a Send fans out one graph per stock; Bull and Bear run in parallel.",
        "Prices come from code||: the Forecaster chooses among ATR-based stop and target options, never writes a level.",
        "Critic||: seven coded rules plus an LLM review, at most two revisions, then accept or reject.",
    ], size=15, space=6)
    footer(s, 7)
    notes(s, "Reventh. The debate is the part that produces the argument a reader can check: each side must "
             "attach exact quotes to its claims, and the rebuttal round forces both sides to answer the "
             "strongest point against them. The Forecaster cannot invent a price level, which keeps the risk "
             "geometry auditable.")


def s_critic(prs):
    s = new_slide(prs)
    title(s, "Critic rules and Indian costs", "Rudresh Narwal \u00b7 modelling and evaluation")
    textbox(s, MARGIN, 1.62, 5.6, 0.3, "SEVEN CODED RULES", size=12, bold=True, color=GREY)
    rules = [
        ("LOOKAHEAD", "evidence dated at or after as_of \u2192 reject"),
        ("FAKE_CITATION", "quote not an exact substring \u2192 revise"),
        ("NO_CITATION", "leans on evidence, cites none \u2192 revise"),
        ("LOW_RR", "reward-to-risk below 1.5 \u2192 revise"),
        ("CATALYST_IN_HOLD", "results or board meeting in the hold \u2192 revise"),
        ("OVERCONFIDENT", "confidence above 0.75 \u2192 revise"),
        ("LOW_CONFIDENCE", "long at or below 0.50 \u2192 revise"),
    ]
    y = 2.0
    for code, text in rules:
        textbox(s, MARGIN, y, 1.95, 0.3, code, size=12.5, bold=True, color=NAVY)
        textbox(s, MARGIN + 1.95, y, 3.7, 0.5, text, size=12.5, color=INK)
        y += 0.52
    textbox(s, 6.85, 1.62, 5.6, 0.3, "WHAT A ROUND TRIP COSTS", size=12, bold=True, color=GREY)
    costs = [
        ("STT", "0.1% on each leg"),
        ("Stamp duty", "0.015% on the buy"),
        ("Exchange + SEBI", "0.00297% + 0.0001%"),
        ("GST", "18% on brokerage and fees"),
        ("Brokerage", "\u20b920 per order, capped at 0.1%"),
        ("DP charge", "\u20b915.93 per sell"),
    ]
    y = 2.0
    for a, b in costs:
        textbox(s, 6.85, y, 1.85, 0.3, a, size=12.5, bold=True, color=NAVY)
        textbox(s, 8.75, y, 3.9, 0.5, b, size=12.5, color=INK)
        y += 0.52
    textbox(s, 6.85, 5.25, 5.7, 1.0,
            "Fills: stop first when both levels are hit, gaps fill at the open, no fill on a locked open.",
            size=13, color=GREY, line=1.2)
    textbox(s, MARGIN, 5.85, 5.8, 1.0,
            "\u20b910,00,000 capital \u00b7 1% risk per trade \u00b7 at most 10 positions \u00b7 20% cap per name",
            size=13, color=GREY, line=1.2)
    footer(s, 8)
    notes(s, "Rudresh. The rules run before the model review, so the decidable failures are caught by code. "
             "The cost list is the real NSE delivery stack, charged leg by leg and reported as total costs "
             "in every backtest table, which is enough to decide the sign of a thin edge.")


def s_impl(prs):
    s = new_slide(prs)
    title(s, "Implementation and runs", "Sruthi Narayanan \u00b7 data and runs")
    rows = [("Run", "Window", "Days", "Plans", "Filled"),
            ("agents_calib", "1 Feb \u2013 30 Jun 2025", "50", "149", "48"),
            ("agents_test (v1)", "1 Jul 2025 \u2013 6 Nov 2026", "168", "497", "198"),
            ("agents_test_v2", "same plans, v2 rules", "168", "497", "158"),
            ("agents_test_g37", "1 Apr \u2013 6 Nov 2026, Gemini 3.7", "75", "218", "89"),
            ("abl_* (five runs)", "1 Jul \u2013 31 Oct 2025", "43", "129 each", "25\u201387")]
    table(s, rows, MARGIN, 1.68, 7.9, [2.6, 3.4, 1.0, 1.2, 1.2], font=13, header_font=12.5,
          row_h=0.72, header_h=0.4, align_right={2, 3, 4})
    textbox(s, 8.95, 1.62, 4.0, 0.3, "STACK AND COST", size=12, bold=True, color=GREY)
    bullets(s, 8.95, 2.0, 3.6, 4.4, [
        "\u20b9918.85 spent|| of a \u20b91,400 cap",
        "205 tests, no LLM call|| in the suite",
        "Cache + budget check|| before every call",
        "16 parallel calls||, 3 picks, every 2nd day",
        "Python 3.11, DuckDB, LangGraph, Streamlit",
    ], size=15, space=12)
    footer(s, 9)
    notes(s, "Sruthi. Spend is the honest number: \u20b9918.85 against a hard cap of \u20b91,400, including the "
             "Gemini 3.7 comparison. Caching makes re-runs, the dashboard and the what-if page free, and the "
             "cap is checked before each call rather than reported afterwards.")


def s_dashboard(prs):
    s = new_slide(prs)
    title(s, "Dashboard", "Guru Raghavendran \u00b7 product")
    picture(s, REPORT / "figures" / "dashboard.png", MARGIN, 1.60, 8.15, 4.55)
    bullets(s, 9.20, 1.72, 3.35, 4.7, [
        "Overview||: 198 trades, 40.4% win rate, profit factor 0.68",
        "Sharpe \u22121.47||, 95% interval [\u22123.78, 0.14]",
        "Eight pages||: plans, journal, trace, timeline, what-if, calibration, status",
        "Read-only||: reads data/ and the evaluation CSVs, spends nothing",
    ], size=13.5, space=13)
    textbox(s, MARGIN, 6.35, 8.15, 0.4,
            "Any plan opens down to its debate, Critic verdict and realised trade.",
            size=13, color=GREY)
    footer(s, 7)
    notes(s, "Guru. The dashboard is a read-only reader over the same files the report uses, so it can never "
             "change a result: the Overview is the agents_test equity curve against every baseline, the trade "
             "journal and plan cards carry the citations, and the trace page replays each agent step. It is "
             "the one place where a reviewer can check any number in the results tables end to end. Guru "
             "returns at the end for the conclusions.")


def s_results(prs):
    s = new_slide(prs)
    title(s, "Price models and baselines", "Rudresh Narwal \u00b7 same days, same costs")
    rows = [("Strategy", "Trades", "Win rate", "Profit factor", "Sharpe", "Total return"),
            ("Buy and hold", "\u2014", "\u2014", "\u2014", "0.22", "+2.5%"),
            ("Nifty 50", "\u2014", "\u2014", "\u2014", "\u22120.06", "\u22122.0%"),
            ("ARIMA", "74", "43.2%", "0.90", "\u22120.34", "\u22122.5%"),
            ("LSTM", "567", "36.5%", "0.83", "\u22120.81", "\u221217.8%"),
            ("TFT", "268", "31.7%", "0.58", "\u22121.43", "\u221220.8%"),
            ("Setups top-3 v2", "267", "50.2%", "0.87", "\u22120.60", "\u22128.6%"),
            ("Agents v1", "198", "40.4%", "0.68", "\u22121.47", "\u221215.7%")]
    table(s, rows, MARGIN, 1.68, 8.6, [2.6, 1.1, 1.3, 1.6, 1.1, 1.5], font=13.5, header_font=12.5,
          row_h=0.60, header_h=0.5, align_right={1, 2, 3, 4, 5})
    bullets(s, 9.55, 1.72, 3.1, 4.4, [
        "Direction||: base rate and LSTM identical, 52.6% at 1 day",
        "TFT||: worst Brier at 0.288",
        "Agents|| beat buy-and-hold in 0.8% of resamples",
        "Sharpe gap|| \u22121.71, 95% CI [\u22123.33, \u22120.20]",
    ], size=13.5, space=10)
    footer(s, 10)
    notes(s, "Rudresh. Every active strategy lost money on the 16-month window. The gap to buy-and-hold is the "
             "only significant one; against ARIMA, the TFT, the Nifty and the setup rules the interval contains "
             "zero, so we do not claim a difference we cannot show.")


def s_v2costs(prs):
    s = new_slide(prs)
    title(s, "v2 rules, v3 search, costs", "Rudresh Narwal \u00b7 rules fixed before scoring")
    picture(s, EVAL / "cost_sensitivity.png", MARGIN, 1.58, 7.6, 5.05)
    bullets(s, 8.6, 1.75, 4.0, 4.6, [
        "v2 win rate||: agents 40.4% \u2192 45.6%, price-only 41.4% \u2192 50.2%",
        "Still no edge||: profit factor below 1.0 for both",
        "Costs||: price-only v2 +3.8% \u2192 \u22128.6%",
        "Break-even|| at 31% of real costs",
        "v3||: 96 rules, none did both; the relaxed rule failed early 2025 and was never scored",
    ], size=14, space=11)
    footer(s, 11)
    notes(s, "Rudresh. v2 was written after the v1 test results were known, as docs/STRATEGY_V2.md discloses, "
             "and then scored once on the test window; we report it exactly as it came out. The v3 search is the "
             "discipline point: 13 of 96 rules made money and eight won more than 52%, but none did both, and "
             "the relaxed candidate failed its confirmation window, so it was never scored on the test data.")


def s_abl(prs):
    s = new_slide(prs)
    title(s, "Ablations and the Critic", "six variants, same days")
    rows = [("Variant", "Filled", "Win rate", "Profit factor", "Sharpe", "Return"),
            ("Full system", "50", "34.0%", "0.48", "\u22122.32", "\u22125.5%"),
            ("No evidence", "25", "28.0%", "0.23", "\u22124.06", "\u22126.7%"),
            ("No event memory", "50", "38.0%", "0.44", "\u22122.95", "\u22126.8%"),
            ("Single analyst", "87", "35.6%", "0.57", "\u22122.67", "\u22127.6%"),
            ("No Critic", "83", "37.3%", "0.37", "\u22124.68", "\u221212.6%"),
            ("Price only", "127", "35.4%", "0.69", "\u22121.84", "\u22126.2%")]
    table(s, rows, MARGIN, 1.68, 7.6, [2.5, 1.1, 1.3, 1.6, 1.1, 1.3], font=13.5, header_font=12.5,
          row_h=0.62, header_h=0.5, align_right={1, 2, 3, 4, 5})
    bullets(s, 8.55, 1.75, 4.05, 4.6, [
        "Evidence matters most||: no evidence drops the win rate to 28.0% and profit factor to 0.23",
        "No Critic|| nearly doubles the loss, 83 fills instead of 50",
        "Critic picks no winners||: accepted and rejected outcomes differ by \u22120.12 points, CI crosses zero",
        "It controls risk by trading less||, not by selecting better plans",
    ], size=13.5, space=10)
    footer(s, 12)
    notes(s, "Rudresh. The ablation is the most useful table we have. Removing evidence destroys quality; "
             "removing the Critic doubles the loss by letting more trades through. But the Critic's accepted "
             "and rejected plans end up statistically indistinguishable, so it is a risk layer, not alpha.")


def s_quality(prs):
    s = new_slide(prs)
    title(s, "Calibration, leakage, explanations", "Mridul Shan \u00b7 retrieval and checks")
    cards = [
        ("Confidence calibration", "0.2634 \u2192 0.2495", "Brier score, raw to calibrated; mean confidence 0.551 \u2192 0.492"),
        ("Hidden-name test", "77.5%", "direction agreement with names and dates masked; masked accuracy 48.1% vs 43.4%"),
        ("Quote accuracy", "100.0%", "every quote is an exact substring of its record"),
        ("Citation coverage", "73.8%", "of 497 plans cite at least one record"),
    ]
    x = MARGIN
    for head, big, sub in cards:
        card = s.shapes.add_shape(1, Inches(x), Inches(1.75), Inches(2.85), Inches(2.15))
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT
        card.line.color.rgb = NAVY
        card.line.width = Pt(0.75)
        card.shadow.inherit = False
        textbox(s, x + 0.22, 1.95, 2.45, 0.3, head.upper(), size=10.5, bold=True, color=GREY)
        textbox(s, x + 0.22, 2.32, 2.45, 0.5, big, size=21, bold=True, color=NAVY)
        textbox(s, x + 0.22, 2.95, 2.45, 0.8, sub, size=11.5, color=INK, line=1.15)
        x += 3.02
    bullets(s, MARGIN, 4.25, 11.9, 2.1, [
        "Masking company names and dates does not improve accuracy||, which argues against memorisation.",
        "Accepted plans almost never keep a rule flag||: 3 of 347, so a flag is fixed or the plan is rejected.",
        "Gemini 3.7 Flash on the same 75 days||: accept rate 99.1% vs 65.6%, win rate 33.7% vs 44.9%.",
    ], size=15, space=10)
    footer(s, 13)
    notes(s, "Mridul. These are the checks that separate a plausible system from a defensible one. The hidden-name "
             "test is the leakage check for a model with a January 2025 cutoff, and the masked plans were "
             "slightly more accurate, which is the opposite of what memorisation would give. Quote accuracy is "
             "exact by construction; coverage is the honest number.")


def s_example(prs):
    s = new_slide(prs)
    title(s, "One plan, end to end", "BHARTIARTL \u00b7 29 October 2025")
    # plan card
    card = s.shapes.add_shape(1, Inches(MARGIN), Inches(1.62), Inches(4.3), Inches(4.55))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = NAVY
    card.line.width = Pt(0.75)
    card.shadow.inherit = False
    textbox(s, 1.0, 1.8, 3.8, 0.3, "THE PLAN", size=11, bold=True, color=GREY)
    rows = [("Setup", "breakout, direction up"), ("Confidence", "0.60, hold 5 days"),
            ("Reference", "\u20b92,090.20"), ("Stop", "2.49%, 2.0 \u00d7 ATR"),
            ("Target", "4.99%, 3.0 \u00d7 ATR"), ("Reward-to-risk", "2.0"),
            ("Citations", "3 citations (2 shown)"), ("Held", "5 days, time exit")]
    y = 2.18
    for a, b in rows:
        textbox(s, 1.0, y, 1.5, 0.3, a, size=12.5, color=GREY)
        textbox(s, 2.45, y, 2.3, 0.3, b, size=12.5, bold=True, color=INK)
        y += 0.52
    textbox(s, 5.35, 1.62, 7.3, 0.3, "EVIDENCE AND DEBATE", size=11, bold=True, color=GREY)
    textbox(s, 5.35, 1.95, 7.3, 0.95,
            "\u201c\u2026 partners with Google to establish India\u2019s first mega AI hub and data center in "
            "Visakhapatnam.\u201d  nse:106406883", size=12.5, color=INK, line=1.2)
    textbox(s, 5.35, 2.85, 7.3, 0.35, "\u201cAirtel announces a strategic partnership with IBM.\u201d  nse:106407993",
            size=12.5, color=INK)
    textbox(s, 5.35, 3.35, 7.3, 0.3, "BULL", size=11, bold=True, color=NAVY)
    textbox(s, 5.35, 3.6, 7.3, 0.6,
            "Strategic AI and cloud partnerships outweigh a sub-0.50 quant probability.", size=13, color=INK)
    textbox(s, 5.35, 4.15, 7.3, 0.3, "BEAR", size=11, bold=True, color=NAVY)
    textbox(s, 5.35, 4.4, 7.3, 0.6,
            "RSI 73 near the 52-week high, partnerships already priced in.", size=13, color=INK)
    textbox(s, 5.35, 4.95, 7.3, 0.3, "CRITIC", size=11, bold=True, color=NAVY)
    textbox(s, 5.35, 5.2, 7.3, 0.7,
            "Flag CATALYST_IN_HOLD (board meeting 3 Nov inside the hold); two revisions; accepted.",
            size=13, color=INK, line=1.2)
    textbox(s, MARGIN, 6.45, 11.9, 0.4,
            "Outcome: entered \u20b92,083.00, exited \u20b92,113.30 at the time exit, +1.20% net of \u20b9483 costs.",
            size=15, bold=True, color=NAVY)
    footer(s, 14)
    notes(s, "Reventh. This is a real record from the test run, not a reconstruction: the quotes are the exact "
             "citations, the Critic asked for two revisions and accepted with the catalyst flag kept. It is "
             "representative rather than flattering, because a 1.20% gain is smaller than the average loss the "
             "same system took.")


def s_conclusions(prs):
    s = new_slide(prs)
    title(s, "What we found", "conclusions")
    bullets(s, MARGIN, 1.72, 11.9, 4.2, [
        "The agents do not beat buy-and-hold||: \u221215.7% against +2.5%, Sharpe gap \u22121.71 "
        "with a 95% CI of [\u22123.33, \u22120.20].",
        "Rules move the win rate, not the sign||: v2 lifted 40.4% \u2192 45.6% and 41.4% \u2192 50.2%, "
        "profit factor still below 1.0.",
        "Costs decide thin edges||: the price-only v2 rule goes +3.8% \u2192 \u22128.6%; break-even at 31% of costs.",
        "Evidence helps quality, the Critic helps risk||: no evidence drops the win rate to 28.0%; no Critic "
        "doubles the loss.",
        "Limits||: survivorship bias, no GDELT or FII/DII history, no results figures, 16-month window, two "
        "failed plans.",
    ], size=18.5, space=13)
    footer(s, 15)
    notes(s, "Guru. The honest headline is a negative one: after Indian costs, the system does not beat "
             "buy-and-hold, and we can show that the gap is significant. What we can defend is the evaluation: "
             "one engine, one cost model, rules fixed before scoring, and a clear statement of what each "
             "component does and does not contribute.")


def s_thanks(prs):
    s = new_slide(prs)
    textbox(s, MARGIN, 2.35, 11.9, 0.9, "Thank you", size=44, bold=True, color=NAVY, font=TITLE_FONT)
    bar = s.shapes.add_shape(1, Inches(MARGIN), Inches(3.35), Inches(1.8), Inches(0.045))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False
    textbox(s, MARGIN, 3.62, 11.9, 0.5, "Questions and discussion", size=22, color=INK)
    textbox(s, MARGIN, 4.45, 11.9, 1.6,
            "Report: 12 pages, sections 4\u20139 are the main content.\n"
            "Code, data and every evaluation table are in the repository; the dashboard runs on "
            "python -m streamlit run src/dashboard/app.py",
            size=14, color=GREY, line=1.35)
    footer(s, 16)
    notes(s, "Guru closes and takes questions with the team. Likely questions: why buy-and-hold is the only "
             "significant gap, why the Critic is kept if it does not pick winners, and what the hidden-name "
             "test can and cannot rule out.")


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    # same order as the report: 4 problem, 5 objectives, 6.1-6.5 method, 7 implementation (+ dashboard),
    # 8.1-8.8 results (worked example last), 9 conclusions
    for build in (s_title, s_contrib, s_problem, s_objectives, s_data, s_arch, s_agents, s_critic,
                  s_impl, s_dashboard, s_results, s_v2costs, s_abl, s_quality, s_example,
                  s_conclusions, s_thanks):
        build(prs)

    # footer page numbers follow the deck order, whatever order the builders run in
    for i, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if (shape.has_text_frame and abs(shape.left - Inches(W - MARGIN - 0.8)) < 1000
                    and shape.text_frame.text.strip().isdigit()):
                shape.text_frame.paragraphs[0].runs[0].text = str(i)

    # first line of every note: who speaks and for how long (6 members x 2 minutes)
    speakers = [
        ("Jithu Tagore", 15), ("Jithu Tagore", 20), ("Jithu Tagore", 40), ("Jithu Tagore", 45),
        ("Sruthi Narayanan", 65), ("Mridul Shan", 55), ("Reventh Noel", 70), ("Rudresh Narwal", 30),
        ("Sruthi Narayanan", 55), ("Guru Raghavendran", 40),
        ("Rudresh Narwal", 30), ("Rudresh Narwal", 30), ("Rudresh Narwal", 30),
        ("Mridul Shan", 65), ("Reventh Noel", 50), ("Guru Raghavendran", 60), ("Guru Raghavendran", 20),
    ]
    assert len(speakers) == len(prs.slides._sldIdLst), (len(speakers), len(prs.slides._sldIdLst))
    for slide, (name, secs) in zip(prs.slides, speakers):
        tf = slide.notes_slide.notes_text_frame
        extra = (" \u2014 one of four slides in Rudresh's two minutes, about 30 s each"
                 if name == "Rudresh Narwal" else "")
        tf.text = f"Presenter: {name} (~{secs} s){extra}\n\n{tf.text}"

    prs.save(OUT)

    # re-load and check
    check = Presentation(OUT)
    n = len(check.slides)
    with_notes = sum(1 for s in check.slides if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip())
    print(f"{OUT.name}: {n} slides, {with_notes} with speaker notes, "
          f"{OUT.stat().st_size / 1024:.0f} kB, {check.slide_width.inches:.2f}x{check.slide_height.inches:.2f} in")
    for i, s in enumerate(check.slides, 1):
        texts = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        head = texts[0] if texts else ""
        print(f"  {i:>2}. {head[:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

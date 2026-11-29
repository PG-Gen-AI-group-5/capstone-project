"""Record the dashboard scenes with Playwright and the installed Chrome (no `playwright install`).

    .venv/bin/python report/video/capture_dashboard.py

Starts nothing itself: run Streamlit first with

    .venv/bin/streamlit run src/dashboard/app.py --server.headless true --server.port 8599

Six scenes (a-f) are recorded as separate 1920x1080 WebM clips in report/video/build/clips/dash_<x>.webm.
Each scene is its own browser context, so each gets its own video; a small cursor dot is drawn so the
viewer can see what is being clicked.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

URL = "http://localhost:8599"
BUILD = Path(__file__).resolve().parent / "build"
CLIPS = BUILD / "clips"

CURSOR_JS = """
(() => {
  if (window.__dot) return;
  const dot = document.createElement('div');
  dot.id = '__capture_dot';
  Object.assign(dot.style, {position:'fixed', left:'0', top:'0', width:'20px', height:'20px',
    borderRadius:'50%', background:'rgba(31,58,95,0.55)', border:'2px solid rgba(255,255,255,0.9)',
    boxShadow:'0 0 6px rgba(0,0,0,0.35)', pointerEvents:'none', zIndex: 2147483647,
    transform:'translate(-50%,-50%)', transition:'left .18s ease-out, top .18s ease-out'});
  document.body.appendChild(dot);
  window.__dot = dot;
  window.addEventListener('mousemove', (e) => {
    dot.style.left = e.clientX + 'px';
    dot.style.top = e.clientY + 'px';
  }, true);
})();
"""


def pause(page: Page, seconds: float) -> None:
    page.wait_for_timeout(int(seconds * 1000))


def move(page: Page, locator, steps: int = 12) -> None:
    box = locator.first.bounding_box()
    if not box:
        return
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=steps)
    pause(page, 0.3)


def click(page: Page, locator) -> None:
    move(page, locator)
    locator.first.click()
    pause(page, 0.8)


def nav(page: Page, name: str) -> None:
    click(page, page.locator('[data-testid="stSidebar"]').get_by_text(name, exact=True))
    pause(page, 4.0)


def select(page: Page, label: str, option: str, settle: float = 3.0, search: str = "") -> None:
    box = page.locator('[data-testid="stSelectbox"]').filter(has=page.get_by_text(label, exact=True)).first
    for _ in range(3):
        click(page, box)
        pause(page, 0.9)
        if search:
            page.keyboard.type(search, delay=45)
            pause(page, 1.2)
        opt = page.get_by_role("option", name=option, exact=True)
        if opt.count():
            click(page, opt)
            pause(page, settle)
            value = box.locator("input").first.input_value()
            if option in value:
                return
            print(f"    select {label}: still shows {value!r}")
        page.keyboard.press("Escape")
        pause(page, 0.5)
    print(f"    select {label}: could not pick {option}")


def multiselect(page: Page, label: str, value: str) -> None:
    box = page.locator('[data-testid="stMultiSelect"]').filter(has=page.get_by_text(label, exact=True)).first
    click(page, box)
    pause(page, 0.5)
    page.keyboard.type(value, delay=60)
    pause(page, 1.0)
    click(page, page.get_by_role("option", name=value, exact=True))
    pause(page, 1.2)
    page.keyboard.press("Escape")
    pause(page, 2.0)


def set_date(page: Page, which: str, day: int, month: int, year: int) -> None:
    """react-aria DateField segments: month, day, year; Tab commits, Escape closes the calendar."""
    for label, value in (("month", month), ("day", day), ("year", year)):
        seg = page.locator(f'[aria-label="{label}, Date range {which} date"]').first
        seg.click()
        page.keyboard.type(str(value))
        pause(page, 0.2)
    page.keyboard.press("Tab")
    pause(page, 0.5)
    page.keyboard.press("Escape")
    pause(page, 0.3)


def slow_scroll(page: Page, dy: int, steps: int = 8, wait: float = 0.35) -> None:
    for _ in range(steps):
        page.mouse.wheel(0, int(dy / steps))
        pause(page, wait)


def open_expander(page: Page, text: str) -> None:
    click(page, page.get_by_text(text, exact=False))


def scene_overview(page: Page) -> None:
    pause(page, 2.0)
    select(page, "Agent run", "agents_test", settle=4.0)
    pause(page, 5.0)
    slow_scroll(page, 520, steps=8, wait=0.4)
    pause(page, 5.0)
    slow_scroll(page, -520, steps=6, wait=0.25)
    pause(page, 1.5)


def scene_plans(page: Page) -> None:
    nav(page, "Trade plans")
    select(page, "Agent run", "agents_test", settle=3.5)
    multiselect(page, "Symbol", "BHARTIARTL")
    for _ in range(3):
        page.keyboard.press("Escape")
        pause(page, 0.3)
    click(page, page.get_by_role("heading", name="Trade plans"))
    pause(page, 1.0)
    if page.get_by_role("option").count():
        click(page, page.get_by_role("heading", name="Trade plans"))
        pause(page, 1.0)
    pause(page, 3.0)
    exp = page.locator('[data-testid="stExpander"]').filter(has_text="2025-10-29").first
    click(page, exp.locator("summary"))
    pause(page, 7.0)
    slow_scroll(page, 220, steps=6, wait=0.5)
    pause(page, 5.0)


def scene_trace(page: Page) -> None:
    nav(page, "Agent trace")
    select(page, "Run", "agents_test", settle=3.0)
    select(page, "Plan", "2025-10-29-BHARTIARTL", settle=3.0, search="2025-10-29")
    pause(page, 4.0)
    slow_scroll(page, 1100, steps=9, wait=0.4)
    pause(page, 2.5)
    slow_scroll(page, 1100, steps=9, wait=0.4)
    pause(page, 2.5)
    click(page, page.get_by_role("heading", name="Critic"))
    pause(page, 5.0)


def scene_timeline(page: Page) -> None:
    nav(page, "Event timeline")
    select(page, "Symbol", "BHARTIARTL", settle=3.0)
    set_date(page, "start", 1, 9, 2025)
    set_date(page, "end", 30, 11, 2025)
    click(page, page.get_by_role("heading", name="Event timeline"))
    pause(page, 3.5)
    select(page, "Run for entries and exits", "agents_test", settle=4.0)
    slow_scroll(page, -260, steps=5, wait=0.25)
    pause(page, 6.0)


def scene_eval(page: Page) -> None:
    nav(page, "Calibration and ablation")
    pause(page, 5.0)
    slow_scroll(page, 620, steps=10, wait=0.45)
    pause(page, 4.0)
    slow_scroll(page, 620, steps=10, wait=0.45)
    pause(page, 4.0)
    slow_scroll(page, 500, steps=8, wait=0.45)
    pause(page, 3.0)


def scene_status(page: Page) -> None:
    nav(page, "Data status")
    pause(page, 8.0)
    slow_scroll(page, 480, steps=10, wait=0.55)
    pause(page, 7.0)


SCENES = [
    ("dash_a_overview", scene_overview),
    ("dash_b_plans", scene_plans),
    ("dash_c_trace", scene_trace),
    ("dash_d_timeline", scene_timeline),
    ("dash_e_eval", scene_eval),
    ("dash_f_status", scene_status),
]


def main() -> int:
    CLIPS.mkdir(parents=True, exist_ok=True)
    wanted = [a for a in sys.argv[1:] if not a.startswith("-")]
    scenes = [(n, f) for n, f in SCENES if not wanted or n in wanted]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        for name, fn in scenes:
            ctx = browser.new_context(viewport={"width": 1920, "height": 1080},
                                      record_video_dir=str(CLIPS / name),
                                      record_video_size={"width": 1920, "height": 1080})
            page = ctx.new_page()
            page.goto(URL, wait_until="domcontentloaded")
            page.wait_for_selector('[data-testid="stSidebar"]', timeout=60000)
            page.wait_for_timeout(5000)
            page.evaluate(CURSOR_JS)
            try:
                fn(page)
            except Exception as exc:  # noqa: BLE001  keep the clip even if one click misses
                print(f"{name}: interaction warning: {exc}")
            video = page.video
            ctx.close()
            out = CLIPS / f"{name}.webm"
            if video:
                produced = Path(video.path())
                os.replace(produced, out)
            print(f"{out.name}: {out.stat().st_size / 1024:.0f} kB")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

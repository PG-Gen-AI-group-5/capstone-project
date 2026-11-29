"""Screen recording of the dashboard walkthrough, one continuous take (no audio, no captions).

    .venv/bin/streamlit run src/dashboard/app.py --server.headless true --server.port 8599
    .venv/bin/python report/video/capture_dashboard.py      # -> report/video/build/dashboard_walkthrough.mp4

Pages in order: Start here, Run the desk (Step 1 and Step 2 on a cached day, so no LLM cost), Results, Explain a
plan, Trade journal, Evaluation, Data status. Recorded at 1920x1080 with the installed Chrome; the cursor is highlighted so clicks are visible.
"""
from __future__ import annotations

import subprocess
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


def look(page: Page, down: int, back: bool = True, hold: float = 4.0) -> None:
    """Read a page: pause, scroll down slowly, pause, optionally scroll back to the top."""
    pause(page, hold)
    if down:
        slow_scroll(page, down, steps=max(6, down // 90), wait=0.45)
        pause(page, hold)
        if back:
            slow_scroll(page, -down, steps=6, wait=0.25)
            pause(page, 1.0)


def scene_start(page: Page) -> None:
    pause(page, 3.0)
    look(page, 1500, back=True, hold=4.5)


def scene_run(page: Page) -> None:
    nav(page, "1 · Run the desk")
    pause(page, 3.0)
    click(page, page.get_by_role("button", name="Step 1 · Find setups"))
    pause(page, 5.0)
    slow_scroll(page, 450, steps=6, wait=0.4)
    pause(page, 4.0)
    slow_scroll(page, -450, steps=5, wait=0.25)
    click(page, page.get_by_role("button", name="Step 2 · Run agents"))
    pause(page, 12.0)
    look(page, 1800, back=False, hold=4.0)


def scene_results(page: Page) -> None:
    nav(page, "2 · Results")
    look(page, 1600, back=False, hold=5.0)


def scene_explain(page: Page) -> None:
    nav(page, "3 · Explain a plan")
    pause(page, 3.0)
    look(page, 3200, back=False, hold=4.0)


def scene_journal(page: Page) -> None:
    nav(page, "4 · Trade journal")
    look(page, 900, back=False, hold=4.0)


def scene_eval(page: Page) -> None:
    nav(page, "5 · Evaluation")
    look(page, 4200, back=False, hold=3.5)


def scene_status(page: Page) -> None:
    nav(page, "6 · Data status")
    look(page, 1200, back=False, hold=4.0)


SCENES = [
    ("start_here", scene_start),
    ("run_desk", scene_run),
    ("results", scene_results),
    ("explain_plan", scene_explain),
    ("trade_journal", scene_journal),
    ("evaluation", scene_eval),
    ("data_status", scene_status),
]


def main() -> int:
    CLIPS.mkdir(parents=True, exist_ok=True)
    raw = CLIPS / "session"
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, record_video_dir=str(raw),
                                  record_video_size={"width": 1920, "height": 1080})
        page = ctx.new_page()
        page.goto(URL, wait_until="domcontentloaded")
        page.wait_for_selector('[data-testid="stSidebar"]', timeout=60000)
        page.wait_for_timeout(5000)
        page.evaluate(CURSOR_JS)
        for name, fn in SCENES:
            try:
                fn(page)
            except Exception as exc:  # noqa: BLE001  keep recording even if one click misses
                print(f"{name}: interaction warning: {exc}")
            print(f"{name}: done")
        webm = Path(page.video.path())
        ctx.close()
        browser.close()
    out = BUILD / "dashboard_walkthrough.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "4", "-i", str(webm), "-an", "-c:v", "libx264",
                    "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30",
                    "-movflags", "+faststart", str(out)], check=True)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

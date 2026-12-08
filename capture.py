"""Drive the app in headless Chrome and capture screenshots of each step (for the progress report)."""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "results" / "screenshots"
URL = "http://localhost:8000/"


def pick(page, query, name_contains):
    box = page.get_by_role("combobox")
    box.click()
    box.fill("")
    box.type(query, delay=60)
    page.wait_for_selector("#search-list li[role=option]")
    time.sleep(0.4)
    opts = page.locator("#search-list li[role=option]")
    for i in range(opts.count()):
        if name_contains in opts.nth(i).inner_text():
            return opts.nth(i)
    return opts.first


def main(a_query="coco m", a_name="Coco Mademoiselle", b_query="chance", b_name="Chance\nChanel"):
    OUT.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                                    args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type in ("error",) else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto(URL)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "01_home.png"))

        opt = pick(page, a_query, a_name)
        page.screenshot(path=str(OUT / "02_autocomplete.png"))
        opt.click()
        page.wait_for_timeout(300)
        opt = pick(page, b_query, b_name.split("\n")[0])
        opt.click()
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "03_two_selected.png"))

        page.get_by_role("button", name="블렌드").click()
        t0 = time.time()
        for label, at in [("04_formation", 0.7), ("05_convergence", 2.2), ("06_merge", 3.4), ("07_dissipation", 4.3)]:
            wait = at - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            page.screenshot(path=str(OUT / f"{label}.png"))
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "08_result.png"), full_page=True)

        page.get_by_role("button", name="상세 보기 →").first.click()
        page.wait_for_timeout(700)
        page.screenshot(path=str(OUT / "09_detail.png"))
        page.keyboard.press("Escape")
        page.mouse.click(20, 980)
        page.wait_for_timeout(400)
        page.get_by_role("button", name="설정 · 기록").click()
        page.wait_for_timeout(700)
        page.screenshot(path=str(OUT / "10_side_panel.png"))

        # edge cases
        page.reload()
        page.wait_for_timeout(1500)
        box = page.get_by_role("combobox")
        box.click(); box.type("블루", delay=50); page.wait_for_timeout(700)
        page.screenshot(path=str(OUT / "11_hangul_hint.png"), clip={"x": 0, "y": 0, "width": 1440, "height": 330})
        box.fill(""); box.type("zzzqq", delay=50); page.wait_for_timeout(700)
        page.screenshot(path=str(OUT / "12_no_match.png"), clip={"x": 0, "y": 0, "width": 1440, "height": 330})
        browser.close()
    print("console errors:", errors or "none")


if __name__ == "__main__":
    main(*sys.argv[1:])

"""
Smoke test: exercises the main UI paths and saves screenshots.
Run: .venv/bin/python scripts/smoke_test.py
"""
import asyncio, sys, pathlib
from playwright.async_api import async_playwright

BASE = "http://127.0.0.1:8000"
OUT  = pathlib.Path("scripts/screenshots")
OUT.mkdir(exist_ok=True)

async def shot(page, name):
    p = OUT / f"{name}.png"
    await page.screenshot(path=str(p), full_page=False)
    print(f"  screenshot -> {p}")

async def main():
    errors = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--no-sandbox"])
        ctx = await browser.new_context(viewport={"width": 1400, "height": 900})
        page = await ctx.new_page()
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

        # ── Images page ──
        print("1. Images page")
        await page.goto(BASE)
        await page.wait_for_selector(".image-grid", timeout=10000)
        # Force lazy images to load by disabling lazy loading
        await page.evaluate("document.querySelectorAll('img[loading]').forEach(i => { i.loading = 'eager'; i.src = i.src; })")
        await page.wait_for_timeout(2000)
        await shot(page, "01_images_grid")
        card_count = await page.locator(".image-card").count()
        print(f"   {card_count} image cards rendered")

        # ── Review page (first image) ──
        print("2. Review page — open first image")
        # Click via Alpine.js: use evaluate to call openImage directly
        await page.locator(".image-card").first.click()
        await page.wait_for_selector("#review-canvas", timeout=10000)
        await page.wait_for_timeout(2500)   # let overview + annotations load
        await shot(page, "02_review_canvas")

        stats = await page.locator(".review-stats").first.text_content()
        print(f"   stats: {stats.strip()!r}")
        title = await page.locator(".review-title").first.text_content()
        print(f"   title: {title.strip()!r}")

        # Verify undo badge is hidden (stack empty)
        undo_visible = await page.locator(".undo-badge").is_visible()
        print(f"   undo badge visible: {undo_visible}")

        # ── Barnacles page ──
        print("3. Barnacles page")
        await page.evaluate("window._app && (_app.page = 'barnacles')")
        # Fallback: click the nav link
        nav_links = page.locator("a").filter(has_text="Barnacles")
        if await nav_links.count() > 0:
            await nav_links.first.click()
        await page.wait_for_timeout(1000)
        await shot(page, "03_barnacle_grid")
        barnacle_cells = await page.locator(".barnacle-cell").count()
        print(f"   barnacle cells: {barnacle_cells}")

        # ── Training page ──
        print("4. Training page")
        nav_training = page.locator("a").filter(has_text="Training")
        if await nav_training.count() > 0:
            await nav_training.first.click()
        await page.wait_for_timeout(1000)
        await shot(page, "04_training")
        stat_cards = await page.locator(".stat-card").count()
        print(f"   stat cards: {stat_cards}")

        # ── Export page ──
        print("5. Export page")
        nav_export = page.locator("a").filter(has_text="Export")
        if await nav_export.count() > 0:
            await nav_export.first.click()
        await page.wait_for_timeout(500)
        await shot(page, "05_export")

        # ── Settings page ──
        print("6. Settings page")
        nav_settings = page.locator("a").filter(has_text="Settings")
        if await nav_settings.count() > 0:
            await nav_settings.first.click()
        await page.wait_for_timeout(500)
        await shot(page, "06_settings")

        await browser.close()

    js_errors = [e for e in errors if "favicon" not in e.lower()]
    if js_errors:
        print(f"\nConsole errors ({len(js_errors)}):")
        for e in js_errors[:10]:
            print(f"  ERROR: {e}")
        sys.exit(1)
    else:
        print(f"\nAll pages rendered. {len(errors)} total console messages (none fatal).")

asyncio.run(main())

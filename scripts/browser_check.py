"""Run against vite preview or the deployed site using headless Chrome."""
import os
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

base = sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:4179"
Path("scratch").mkdir(exist_ok=True)
expect.set_options(timeout=45000)

with sync_playwright() as p:
    browser=p.chromium.launch(channel=os.getenv("CHROME_CHANNEL","chrome"),headless=True)
    page=browser.new_page(viewport={"width":1440,"height":900})
    errors=[]
    page.on("pageerror",lambda exc: errors.append(str(exc)))
    page.on("response",lambda r: print(r.status,r.url[:110], flush=True) if r.status>=400 else None)
    page.goto(base,wait_until="domcontentloaded",timeout=60000)
    def click(name):
        page.get_by_role("button",name=name,exact=True).click()
    def choose(ticker):
        field=page.get_by_label("Search stocks")
        field.fill(ticker)
        field.press("Enter")
        field.blur()
        expect(page.locator(".eyebrow")).to_contain_text(ticker)
    choose("TCS")
    choose("INFY")
    choose("ATHERENERG")
    expect(page.locator(".forecast .number")).to_be_visible()
    expect(page.locator(".forecast")).not_to_contain_text("Updating forecast")
    expect(page.locator(".forecast")).not_to_contain_text("Saved estimate")
    expect(page.locator(".forecast")).to_contain_text("55 test sessions")
    expect(page.locator(".chart canvas").first).to_be_visible()
    page.screenshot(path="scratch/dashboard.png",full_page=True)
    page.locator(".recordLink").click()
    expect(page.locator(".receipt")).to_contain_text("Recorded before market open")
    page.locator("summary").click()
    expect(page.locator(".receipt code")).to_have_text(page.request.get(base+"/api/predictions/ATHERENERG.NS/records").json()["model_hash"])
    with page.expect_download() as event:
        click("Export CSV")
    assert "ATHERENERG.NS" in event.value.path().read_text()
    page.screenshot(path="scratch/records.png",full_page=True)
    click("Market")
    click("Line")
    click("1W")
    click("Toggle theme")
    click("Edit watchlist")
    click("Move ATHERENERG up")
    click("Remove TCS")
    click("Edit watchlist")
    page.reload()
    expect(page.locator(".eyebrow")).to_contain_text("ATHERENERG")
    expect(page.locator(".watch")).to_have_count(5)
    expect(page.locator(".app")).to_have_attribute("data-theme","light")
    click("+ TCS")
    click("Backtest")
    expect(page.locator(".scatterlayer path.js-line").first).to_be_visible()
    expect(page.locator("tbody tr").first).to_be_visible()
    page.screenshot(path="scratch/backtest.png")
    click("Wrong direction")
    expect(page.locator("tbody tr")).to_have_count(27)
    click("Worse than baseline")
    assert 0 < page.locator("tbody tr").count() < 55
    click("Method")
    expect(page.locator(".js-plotly-plot")).to_be_visible()
    click("Compare")
    expect(page.locator("tbody tr")).to_have_count(4)
    choose("RELIANCE")
    click("2019–24 study")
    expect(page.locator(".research")).to_contain_text("215 held-out sessions")
    choose("ATHERENERG")
    click("Market")
    page.set_viewport_size({"width":375,"height":812})
    expect(page.locator(".chart canvas").first).to_be_visible()
    page.screenshot(path="scratch/mobile.png",full_page=True)
    click("Records")
    expect(page.locator(".receipt")).to_be_visible()
    page.screenshot(path="scratch/mobile-records.png",full_page=True)
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    click("Market")
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.route("**/api/predictions/**",lambda r:r.fulfill(status=503,json={"detail":"Test outage"}))
    click("Refresh data")
    expect(page.get_by_role("alert")).to_contain_text("Test outage")
    expect(page.locator(".chart canvas").first).to_be_visible()
    page.unroute("**/api/predictions/**")
    attempts=[]
    def cold(route):
        attempts.append(1)
        if len(attempts)==1:
            route.fulfill(status=502,body="starting")
        else:
            route.continue_()
    page.route("**/api/dashboard/**",cold)
    click("Refresh data")
    expect(page.locator(".notice")).to_contain_text("Backend starting")
    page.wait_for_function("!document.querySelector('.notice') || !document.querySelector('.notice').innerText.includes('starting')")
    assert len(attempts)>=2
    assert not errors, errors
    print("Desktop, mobile, saved preferences, charts, recovery OK")
    browser.close()

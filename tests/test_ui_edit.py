"""Drives the real Edit page in Edge: paint a spot, switch to 'Add as sticker', type what to add, press Place sticker, and check that a new picture
with a transparent sticker asset appears (the whole mask -> job -> result path through the UI)."""
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

B = "http://127.0.0.1:7865"


def main():
    base = requests.post(B + "/api/generate", json=dict(prompt="a quiet park with a bench and trees, painted illustration", styles=[], width=512, height=512, count=1, steps=4, guidance=0, seed_mode="fixed", seed=3)).json()
    while requests.get(B + f"/api/jobs/{base['id']}").json()["state"] not in ("done", "error"):
        time.sleep(0.5)
    bid = requests.get(B + f"/api/jobs/{base['id']}").json()["results"][0]
    before = requests.get(B + "/api/images?limit=1").json()["total"]
    with sync_playwright() as p:
        br = p.chromium.launch(channel="msedge", headless=True)
        pg = br.new_page(viewport={"width": 1600, "height": 1000})
        pg.add_init_script("localStorage.setItem('cas.tour','1')")
        pg.goto(B)
        pg.wait_for_selector("#v-create .promptbox")
        pg.wait_for_function("document.querySelector('#enginepill .dot.ready')", timeout=120000)
        pg.click("[data-v=edit]")
        pg.evaluate("[...document.querySelectorAll('#v-edit .btn')].find(b=>b.textContent.includes('Choose image')).click()")
        pg.wait_for_selector(".pickgrid .tile")
        pg.locator(".pickgrid .tile").first.click()
        pg.wait_for_selector("#v-edit .maskcv", state="visible")
        pg.click("text=Add as sticker")
        pg.wait_for_selector("text=Place sticker")
        box = pg.locator("#v-edit .maskcv").bounding_box()
        x, y = box["x"] + box["width"] * 0.7, box["y"] + box["height"] * 0.72
        pg.mouse.move(x, y)
        pg.mouse.down()
        for k in range(12):
            pg.mouse.move(x + (k % 4) * 6, y + k * 4)
        pg.mouse.up()
        pg.fill("#v-edit textarea", "a small orange cat sitting")
        pg.click("text=Place sticker")
        deadline = time.time() + 300
        ok = False
        while time.time() < deadline:
            jobs = requests.get(B + "/api/status").json()["jobs"]
            j = [j for j in jobs if j["title"] == "Sticker"]
            if j and j[-1]["state"] in ("done", "error"):
                ok = j[-1]["state"] == "done"
                res = j[-1]["results"]
                err = j[-1]["error"]
                break
            time.sleep(1.5)
        br.close()
    assert ok, f"sticker job did not finish ({err if 'err' in dir() else 'timeout'})"
    recs = [requests.get(B + "/api/images/" + r).json() for r in res]
    kinds = [r["kind"] for r in recs]
    assert kinds[0] == "image" and "asset" in kinds, kinds
    assert recs[0]["parent"] == bid, "the new picture derives from the source"
    print("PASS  paint -> sticker mode -> Place sticker produced", kinds)


if __name__ == "__main__":
    main()

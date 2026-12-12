"""EGM Studio ekran rasmlarini olish (IV bob va DGU hujjatlari uchun).

python scripts/screenshots.py OUTDIR [uz|en]
Serverni fon jarayonida ishga tushiradi, har bir bo'limda "Hisoblash" tugmasini bosadi va PNG saqlaydi.
"""
import sys, time, subprocess, pathlib, os
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "screens"); out.mkdir(parents=True, exist_ok=True)
lang = sys.argv[2] if len(sys.argv) > 2 else "uz"
port = 8799
srv = subprocess.Popen([sys.executable, "-m", "egm.app", "--port", str(port), "--no-browser"], cwd=ROOT)
try:
    time.sleep(2.0)
    with sync_playwright() as p:
        exe = "/usr/bin/google-chrome" if os.path.exists("/usr/bin/google-chrome") else None
        b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1360, "height": 900}, device_scale_factor=1.5)
        errs = []; pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.goto(f"http://127.0.0.1:{port}/"); pg.wait_for_timeout(1500)
        if lang == "en":
            pg.select_option("#lang", "en"); pg.wait_for_timeout(300)
        pg.screenshot(path=str(out / f"s1_data_{lang}.png"), full_page=True)
        for tab, btn, name, wait in [("ident", "#irun", "s2_ident", 20000), ("solv", "#srun", "s3_solvers", 15000),
                                     ("opt", "#orun", "s4_optim", 20000), ("fc", "#frun", "s5_forecast", 30000)]:
            pg.click(f'nav button[data-tab="{tab}"]'); pg.click(btn)
            pg.wait_for_function(f"!document.querySelector('{btn}').disabled", timeout=wait); pg.wait_for_timeout(400)
            err = pg.inner_text(btn.replace("run", "err").replace("#", "#"))
            print(name, "xato:" if err else "ok", err)
            pg.screenshot(path=str(out / f"{name}_{lang}.png"), full_page=True)
        print("console errors:", errs)
        b.close()
finally:
    srv.terminate(); srv.wait()

import json, threading, urllib.request
from http.server import ThreadingHTTPServer
from egm.app import api
from egm.app.server import Handler


def test_api_identify_matches_paper():
    r = api.identify()
    assert r["tb"] == 2016
    g = {p["name"]: p["value"] for p in r["params"]}
    assert abs(g["gamma1"] - 0.0385) < 5e-4 and abs(g["gamma2"] - 0.0242) < 5e-4
    assert abs(r["metrics"]["MAPE"] - 1.32) < 0.02


def test_api_rejects_bad_csv():
    try:
        api.data("year,Y\n2000,1\n")
    except ValueError as e:
        assert "yetishmaydi" in str(e)
    else:
        raise AssertionError("xato kutilgan edi")


def test_http_server_serves_page_and_data():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler); port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        assert "EGM Studio" in html
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/data", data=b"{}", headers={"Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(req).read())
        assert d["n"] == 26 and d["years"][0] == 2000
    finally:
        srv.shutdown(); srv.server_close()


def test_api_identify_bic_ar_runs():
    r = api.identify(crit="bic-ar")
    assert r["crit"] == "bic-ar" and r["rho"] is not None and 0.5 < r["rho"] < 1
    assert r["tb"] is None or 2005 <= r["tb"] <= 2022

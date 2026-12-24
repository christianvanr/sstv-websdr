"""Test adsb_viewer.py zonder internet: gegevens lezen, reserve-dienst en storingen.

    python test_adsb.py
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import adsb_viewer as av

PLEK = av.PLEKKEN["Schiphol"]
VOORBEELD = {"ac": [
    {"hex": "485871", "flight": "KLC70C  ", "r": "PH-EXV", "t": "E190", "alt_baro": 10000, "gs": 100.0,
     "track": 80.2, "baro_rate": -1600, "squawk": "1000", "lat": 52.515254, "lon": 4.176923},
    {"hex": "484abc", "alt_baro": "ground", "lat": 52.31, "lon": 4.77},
    {"hex": "484def", "flight": "TEST1", "squawk": "7700", "lat": 52.40, "lon": 4.77},
    {"hex": "000001", "flight": "GEENPOS"},
    {"hex": "000002", "flight": "VERWEG", "lat": 60.0, "lon": 4.77}]}


class Server(BaseHTTPRequestHandler):
    def do_GET(self):
        soort = self.path.split("/")[1]
        if soort == "traag":
            time.sleep(6)
            return                       # de lezer is dan al afgehaakt
        code = {"fout": 500, "druk": 429}.get(soort, 200)
        self.send_response(code)
        self.end_headers()
        self.wfile.write(b"<html>" if soort == "onzin" else json.dumps(VOORBEELD).encode())

    def log_message(self, *a):
        pass


def main():
    fout = 0

    def meld(naam, ok, tekst=""):
        nonlocal fout
        fout += not ok
        print("ok  " if ok else "FOUT", naam, tekst)

    s = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    dienst = lambda n: (n, f"http://127.0.0.1:{s.server_port}/{n}/{{lat}}/{{lon}}/{{nm}}", "")

    lijst, naam = av.haal_op(PLEK, 50, [dienst("goed")])
    meld("filter en volgorde", [v.hex for v in lijst] == ["484abc", "484def", "485871"])
    v = lijst[2]
    meld("omrekening", (v.naam, v.hoogte_tekst, v.snelheid_tekst) == ("KLC70C", "3048 m ▼", "185 km/u"))
    # de dienst gaf voor dit toestel zelf 24,659 zeemijl en 300,1 graden vanaf 52.31, 4.76
    km, r = av.afstand_koers(52.31, 4.76, v.lat, v.lon)
    meld("afstand en richting", abs(km / 1.852 - 24.659) < 0.1 and abs(r - 300.1) < 0.5,
         f"{km / 1.852:.2f} zeemijl, {r:.1f}°")
    meld("grond en lege velden", lijst[0].hoogte_tekst == "grond" and lijst[0].naam == "484ABC"
         and lijst[1].hoogte_tekst == "?" and lijst[1].nood == "NOOD")
    for stuk in ("fout", "druk", "onzin", "traag"):
        meld(f"reserve na '{stuk}'", av.haal_op(PLEK, 50, [dienst(stuk), dienst("goed")])[1] == "goed")
    try:
        av.haal_op(PLEK, 50, [dienst("druk"), ("weg", "http://127.0.0.1:1/", "")])
        meld("alles stuk", False)
    except ConnectionError as e:
        meld("alles stuk", "te veel verzoeken" in str(e), str(e))
    meld("plek lezen", av.lees_plek("schiphol") == PLEK and av.lees_plek("52.38, 4.64") == (52.38, 4.64)
         and av.lees_plek("52,38 4,64") == (52.38, 4.64) and av.lees_plek("52,38, 4,64") == (52.38, 4.64)
         and av.lees_plek("52, 5") == (52, 5))
    for slecht in ("nergens", "99, 4", "52.3"):
        try:
            av.lees_plek(slecht)
            meld(f"plek '{slecht}' geweigerd", False)
        except ValueError:
            pass
    print("alles geslaagd" if not fout else f"{fout} fout")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

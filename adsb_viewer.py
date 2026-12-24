#!/usr/bin/env python3
"""Vliegtuigen live (ADS-B) rond een plek, met radarbeeld en lijst.

    python adsb_viewer.py                               venster rond Schiphol
    python adsb_viewer.py --plek "51.45, 5.37" --straal 100
    python adsb_viewer.py --tekst                       eenmalig als tekst, zonder venster

De gegevens komen van internet (adsb.lol, met adsb.fi als reserve); er is geen SDR nodig.
Alleen de standaardbibliotheek van Python wordt gebruikt.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import re
import threading
import time
import urllib.error
import urllib.request
import webbrowser

INTERVAL = 5                     # seconden; de diensten staan hooguit 1 verzoek per seconde toe
DIENSTEN = [
    ("adsb.lol", "https://api.adsb.lol/v2/lat/{lat:.3f}/lon/{lon:.3f}/dist/{nm}", "https://adsb.lol"),
    ("adsb.fi", "https://opendata.adsb.fi/api/v3/lat/{lat:.3f}/lon/{lon:.3f}/dist/{nm}", "https://adsb.fi"),
]
PLEKKEN = {
    "Schiphol": (52.309, 4.764), "Rotterdam Airport": (51.957, 4.437), "Eindhoven": (51.450, 5.374),
    "Groningen Eelde": (53.120, 6.579), "Maastricht": (50.912, 5.770), "Lelystad": (52.460, 5.527),
    "Texel": (53.115, 4.834), "Brussel": (50.901, 4.484), "Düsseldorf": (51.289, 6.767),
}
STEDEN = {
    "Amsterdam": (52.373, 4.893), "Haarlem": (52.381, 4.637), "Den Haag": (52.078, 4.312),
    "Rotterdam": (51.922, 4.479), "Utrecht": (52.091, 5.122), "Alkmaar": (52.632, 4.749),
    "Den Helder": (52.956, 4.760), "Lelystad": (52.518, 5.471), "Amersfoort": (52.156, 5.387),
    "Arnhem": (51.985, 5.899), "Zwolle": (52.516, 6.083), "Enschede": (52.221, 6.894),
    "Groningen": (53.219, 6.567), "Leeuwarden": (53.201, 5.800), "Breda": (51.586, 4.776),
    "Eindhoven": (51.441, 5.470), "Middelburg": (51.499, 3.611), "Maastricht": (50.851, 5.691),
    "Antwerpen": (51.219, 4.402), "Brussel": (50.847, 4.357), "Düsseldorf": (51.228, 6.773),
}
NOOD = {"7500": "KAPING", "7600": "RADIO UITGEVALLEN", "7700": "NOOD"}


# --------------------------------------------------------------------------- gegevens

def afstand_koers(lat1, lon1, lat2, lon2):
    """Grootcirkelafstand in km en richting in graden."""
    a1, a2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    h = math.sin((a2 - a1) / 2) ** 2 + math.cos(a1) * math.cos(a2) * math.sin(dl / 2) ** 2
    koers = math.atan2(math.sin(dl) * math.cos(a2),
                       math.cos(a1) * math.sin(a2) - math.sin(a1) * math.cos(a2) * math.cos(dl))
    return 2 * 6371.0 * math.asin(math.sqrt(min(1, h))), math.degrees(koers) % 360


def _getal(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class Vliegtuig:
    def __init__(self, d, plek):
        tekst = lambda k: str(d.get(k) or "").strip()
        self.hex = tekst("hex")
        self.vlucht, self.reg, self.type = tekst("flight"), tekst("r"), tekst("t")
        self.squawk = tekst("squawk")
        self.lat, self.lon = _getal(d["lat"]), _getal(d["lon"])
        self.grond = d.get("alt_baro") == "ground"
        self.hoogte = 0.0 if self.grond else _getal(d.get("alt_baro"))
        if self.hoogte is None:
            self.hoogte = _getal(d.get("alt_geom"))              # voet
        self.knopen = _getal(d.get("gs"))
        self.koers = _getal(d.get("track"))
        if self.koers is None:
            self.koers = _getal(d.get("true_heading"))
        self.klim = _getal(d.get("baro_rate"))
        if self.klim is None:
            self.klim = _getal(d.get("geom_rate"))               # voet per minuut
        self.afstand, self.richting = afstand_koers(*plek, self.lat, self.lon)
        self.nood = NOOD.get(self.squawk, "")

    @property
    def naam(self):
        return self.vlucht or self.reg or self.hex.upper()

    @property
    def hoogte_tekst(self):
        if self.grond:
            return "grond"
        if self.hoogte is None:
            return "?"
        pijl = "" if self.klim is None or abs(self.klim) < 250 else " ▲" if self.klim > 0 else " ▼"
        return f"{self.hoogte * 0.3048:.0f} m{pijl}"

    @property
    def snelheid_tekst(self):
        return "" if self.knopen is None else f"{self.knopen * 1.852:.0f} km/u"


def lees_antwoord(ruw, plek, straal_km):
    d = json.loads(ruw)
    uit = [Vliegtuig(a, plek) for a in d["ac"] or []
           if _getal(a.get("lat")) is not None and _getal(a.get("lon")) is not None and a.get("hex")]
    return sorted((v for v in uit if v.afstand <= straal_km), key=lambda v: v.afstand)


def haal_op(plek, straal_km, diensten=DIENSTEN):
    """-> (vliegtuigen, naam van de dienst). Probeert de diensten op volgorde."""
    nm = min(250, max(1, math.ceil(straal_km / 1.852)))
    fouten = []
    for naam, url, _ in diensten:
        verzoek = urllib.request.Request(url.format(lat=plek[0], lon=plek[1], nm=nm),
                                         headers={"User-Agent": "adsb-viewer/1.0"})
        try:
            with urllib.request.urlopen(verzoek, timeout=4) as r:
                return lees_antwoord(r.read(), plek, straal_km), naam
        except urllib.error.HTTPError as e:
            fouten.append(f"{naam}: " + ("te veel verzoeken" if e.code == 429 else f"HTTP {e.code}"))
        except (OSError, ValueError, KeyError, TypeError) as e:
            fouten.append(f"{naam}: {getattr(e, 'reason', None) or type(e).__name__}")
    raise ConnectionError("; ".join(fouten))


def lees_plek(tekst):
    """Naam uit de lijst of 'breedte, lengte' (punt of komma als decimaalteken)."""
    for naam, p in PLEKKEN.items():
        if naam.lower() == tekst.strip().lower():
            return p
    g = re.findall(r"-?\d+(?:\.\d+)?", tekst)
    if len(g) != 2:
        g = [x.replace(",", ".") for x in re.findall(r"-?\d+,\d+", tekst)]
    if len(g) == 2 and abs(float(g[0])) <= 90 and abs(float(g[1])) <= 180:
        return float(g[0]), float(g[1])
    raise ValueError("Kies een plek uit de lijst of typ coördinaten, zoals 52.38, 4.64")


def kleur(v):
    if v.nood:
        return "#ff4040"
    if v.grond or v.hoogte is None:
        return "#909090"
    for grens, k in ((3000, "#ffb040"), (10000, "#e8e060"), (20000, "#70d870"), (30000, "#50c8e8")):
        if v.hoogte < grens:
            return k
    return "#a898ff"


# --------------------------------------------------------------------------- venster

class Venster:
    KOLOMMEN = (("naam", "Vlucht", 90), ("reg", "Registratie", 90), ("type", "Type", 60),
                ("hoogte", "Hoogte", 90), ("snelheid", "Snelheid", 85), ("afstand", "Afstand", 75))

    def __init__(self, plek="Schiphol", straal=50):
        import tkinter as tk
        from tkinter import ttk
        self.meldingen = queue.Queue()
        self.wek, self.klaar = threading.Event(), False
        self.lijst_v, self.sporen, self.gekozen_hex = [], {}, None
        self.sorteer, self.omgekeerd = "afstand", False
        self.plek, self.straal, self.vraag = lees_plek(plek), straal, 0
        self.laatst = None

        self.root = r = tk.Tk()
        self.schaal = s = r.winfo_fpixels("1i") / 96
        r.title("Vliegtuigen live (ADS-B)")
        b = min(int(1120 * s), int(r.winfo_screenwidth() * 0.94))
        h = min(int(640 * s), int(r.winfo_screenheight() * 0.85))
        r.geometry(f"{b}x{h}+{(r.winfo_screenwidth() - b) // 2}+{int(20 * s)}")
        r.protocol("WM_DELETE_WINDOW", self.sluit)
        r.tk.call("ttk::style", "configure", "Treeview", "-rowheight", int(22 * s))
        boven = ttk.Frame(r, padding=8)
        boven.pack(fill="x")
        ttk.Label(boven, text="Rond:").pack(side="left")
        self.plekvak = ttk.Combobox(boven, width=22, values=list(PLEKKEN))
        self.plekvak.set(plek)
        self.plekvak.pack(side="left", padx=4)
        ttk.Label(boven, text="Straal:").pack(side="left", padx=(8, 0))
        self.straalvak = ttk.Combobox(boven, width=8, state="readonly",
                                      values=[f"{k} km" for k in (25, 50, 100, 200, 400)])
        self.straalvak.set(f"{straal} km")
        self.straalvak.pack(side="left", padx=4)
        self.pauze = tk.BooleanVar(value=False)
        ttk.Checkbutton(boven, text="Pauze", variable=self.pauze).pack(side="left", padx=8)
        self.grond = tk.BooleanVar(value=False)
        ttk.Checkbutton(boven, text="Ook op de grond", variable=self.grond,
                        command=self.teken).pack(side="left")
        self.kaartknop = ttk.Button(boven, text="Volg op website", command=self.website, state="disabled")
        self.kaartknop.pack(side="right")
        for vak in (self.plekvak, self.straalvak):
            vak.bind("<<ComboboxSelected>>", self.andere_plek)
        self.plekvak.bind("<Return>", self.andere_plek)

        onder = ttk.Frame(r, padding=8)
        onder.pack(side="bottom", fill="x")
        self.status = ttk.Label(onder, text="Gegevens ophalen…")
        self.status.pack(side="left")
        self.bron = ttk.Label(onder, text="", foreground="#2060c0", cursor="hand2")
        self.bron.pack(side="right")
        self.bron.bind("<Button-1>", lambda _: self.bron_url and webbrowser.open(self.bron_url))
        self.bron_url = None
        self.detail = ttk.Label(r, text="", padding=(8, 4, 8, 0))
        self.detail.pack(side="bottom", fill="x")

        midden = ttk.Panedwindow(r, orient="horizontal")
        midden.pack(fill="both", expand=True, padx=8)
        self.radar = tk.Canvas(midden, bg="#0c1622", highlightthickness=0, width=int(400 * s))
        midden.add(self.radar, weight=1)
        rechts = ttk.Frame(midden)
        midden.add(rechts, weight=0)
        self.tabel = ttk.Treeview(rechts, columns=[k[0] for k in self.KOLOMMEN], show="headings",
                                  selectmode="browse")
        for k, kop, b in self.KOLOMMEN:
            self.tabel.heading(k, text=kop, anchor="w", command=lambda k=k: self.sorteer_op(k))
            self.tabel.column(k, width=int(b * s), stretch=False)
        self.tabel.tag_configure("nood", background="#ffd0d0")
        rol = ttk.Scrollbar(rechts, command=self.tabel.yview)
        self.tabel.config(yscrollcommand=rol.set)
        rol.pack(side="right", fill="y")
        self.tabel.pack(fill="both", expand=True)
        self.tabel.bind("<<TreeviewSelect>>", self.kies_rij)
        self.tabel.bind("<Double-1>", lambda e: self.tabel.identify_row(e.y) and self.website())
        self.radar.bind("<Button-1>", self.kies_radar)
        self.radar.bind("<Configure>", lambda _: self.teken_radar())

        self.draad = threading.Thread(target=self._haal, daemon=True)
        self.draad.start()
        self.timer = r.after(200, self.werk_bij)

    # -- bediening

    def andere_plek(self, _=None):
        try:
            self.plek = lees_plek(self.plekvak.get())
        except ValueError as e:
            self.status["text"] = str(e)
            return
        self.straal = int(self.straalvak.get().split()[0])
        self.vraag += 1                          # antwoorden voor de vorige plek vervallen
        self.lijst_v, self.sporen, self.gekozen_hex = [], {}, None
        self.status["text"] = "Gegevens ophalen…"
        self.teken()
        self.wek.set()

    def sorteer_op(self, k):
        self.omgekeerd = not self.omgekeerd if k == self.sorteer else False
        self.sorteer = k
        self.teken()

    def kies_rij(self, _):
        k = self.tabel.selection()
        if k and k[0] != self.gekozen_hex:
            self.gekozen_hex = k[0]
            self.teken_radar()

    def kies_radar(self, e):
        dichtbij = [(math.hypot(x - e.x, y - e.y), v.hex) for v in self.zichtbaar()
                    for x, y in [self._xy(v.lat, v.lon)]]
        if dichtbij and min(dichtbij)[0] < 20 * self.schaal:
            self.gekozen_hex = min(dichtbij)[1]
            self.teken()
            self.tabel.see(self.gekozen_hex)

    def website(self):
        if self.gekozen_hex:
            webbrowser.open(f"https://adsb.lol/?icao={self.gekozen_hex}")

    def sluit(self):
        self.klaar = True
        self.wek.set()
        self.root.after_cancel(self.timer)
        self.root.destroy()

    # -- ophalen (eigen draad)

    def _haal(self):
        fouten, diensten = 0, DIENSTEN
        while not self.klaar:
            self.wek.clear()
            vraag, plek, straal = self.vraag, self.plek, self.straal
            if not self.pauzeert:
                try:
                    lijst, dienst = haal_op(plek, straal, diensten)
                    fouten = 0
                    # de dienst die werkt blijft vooraan, zodat een haperende niet steeds ophoudt
                    diensten = sorted(diensten, key=lambda d: d[0] != dienst)
                    self.meldingen.put((vraag, lijst, dienst))
                except Exception as e:           # tonen en later opnieuw proberen
                    fouten += 1
                    self.meldingen.put((vraag, None, str(e)))
            wacht = min(60, INTERVAL * 2 ** fouten)
            self.wek.wait(wacht)
            if self.wek.is_set():
                time.sleep(1)                    # nooit meer dan 1 verzoek per seconde

    pauzeert = False

    def werk_bij(self):
        self.pauzeert = self.pauze.get()
        while not self.meldingen.empty():
            vraag, lijst, tekst = self.meldingen.get()
            if vraag != self.vraag:
                continue
            if lijst is None:
                self.status["text"] = f"Geen verbinding, nieuwe poging volgt ({tekst})"
                continue
            self.lijst_v, self.laatst = lijst, time.time()
            actief = {v.hex for v in lijst}
            self.sporen = {h: s for h, s in self.sporen.items() if h in actief}
            for v in lijst:
                spoor = self.sporen.setdefault(v.hex, [])
                if not spoor or spoor[-1] != (v.lat, v.lon):
                    spoor.append((v.lat, v.lon))
                    del spoor[:-60]
            self.bron["text"] = f"Bron: {tekst}"
            self.bron_url = next(u for n, _, u in DIENSTEN if n == tekst)
            self.teken()
        self.timer = self.root.after(200, self.werk_bij)

    # -- weergave

    def zichtbaar(self):
        return [v for v in self.lijst_v if self.grond.get() or not v.grond]

    def teken(self):
        sleutel = {"naam": lambda v: v.naam, "reg": lambda v: v.reg, "type": lambda v: v.type,
                   "hoogte": lambda v: -1 if v.hoogte is None else v.hoogte,
                   "snelheid": lambda v: v.knopen or 0, "afstand": lambda v: v.afstand}[self.sorteer]
        lijst = sorted(self.zichtbaar(), key=sleutel, reverse=self.omgekeerd)
        plek = self.tabel.yview()[0]
        self.tabel.delete(*self.tabel.get_children())
        for v in lijst:
            self.tabel.insert("", "end", iid=v.hex, tags=("nood",) if v.nood else (), values=(
                v.naam, v.reg, v.type, v.hoogte_tekst, v.snelheid_tekst,
                f"{v.afstand:.1f} km".replace(".", ",")))
        if self.gekozen_hex and self.tabel.exists(self.gekozen_hex):
            self.tabel.selection_set(self.gekozen_hex)
        self.tabel.yview_moveto(plek)
        if self.laatst and self.lijst_v:
            nood = "".join(f"  {v.nood}: {v.naam}!" for v in lijst if v.nood)
            self.status["text"] = (f"{len(lijst)} vliegtuigen, bijgewerkt om "
                                   f"{time.strftime('%H:%M:%S', time.localtime(self.laatst))}{nood}")
        elif self.laatst and self.bron["text"]:
            self.status["text"] = "Geen vliegtuigen binnen deze straal."
        self.teken_radar()

    def _xy(self, lat, lon):
        b, h = self.radar.winfo_width(), self.radar.winfo_height()
        km, r = afstand_koers(*self.plek, lat, lon)
        px = km / self.straal * (min(b, h) / 2 - 16 * self.schaal)
        return b / 2 + px * math.sin(math.radians(r)), h / 2 - px * math.cos(math.radians(r))

    def teken_radar(self):
        c, s = self.radar, self.schaal
        c.delete("all")
        b, h = c.winfo_width(), c.winfo_height()
        mx, my, R = b / 2, h / 2, min(b, h) / 2 - 16 * s
        klein = ("Segoe UI", 8)
        for i in range(1, 5):
            r = R * i / 4
            c.create_oval(mx - r, my - r, mx + r, my + r, outline="#24384c")
            c.create_text(mx + 3 * s, my - r + 8 * s, text=f"{self.straal * i / 4:g} km".replace(".", ","),
                          fill="#4a6680", anchor="w", font=klein)
        c.create_line(mx - R, my, mx + R, my, fill="#1a2a3a")
        c.create_line(mx, my - R, mx, my + R, fill="#1a2a3a")
        c.create_text(mx, my - R - 8 * s, text="N", fill="#8098b0", font=klein)
        for naam, (lat, lon) in STEDEN.items():
            if afstand_koers(*self.plek, lat, lon)[0] < self.straal:
                x, y = self._xy(lat, lon)
                c.create_rectangle(x - 1.5 * s, y - 1.5 * s, x + 1.5 * s, y + 1.5 * s,
                                   fill="#5a7088", outline="")
                c.create_text(x + 5 * s, y, text=naam, fill="#5a7088", anchor="w", font=klein)
        gekozen = None
        for v in self.zichtbaar():
            k, x, y = kleur(v), *self._xy(v.lat, v.lon)
            spoor = [q for p in self.sporen.get(v.hex, ()) for q in self._xy(*p)]
            if len(spoor) >= 4:
                c.create_line(*spoor, fill=k, width=1)
            if v.koers is None:
                c.create_oval(x - 3 * s, y - 3 * s, x + 3 * s, y + 3 * s, fill=k, outline="")
            else:
                a = math.radians(v.koers)
                punten = [(0, -8), (5, 6), (0, 3), (-5, 6)]
                c.create_polygon(*[w * s + o for px, py in punten for w, o in (
                    (px * math.cos(a) - py * math.sin(a), x), (px * math.sin(a) + py * math.cos(a), y))],
                    fill=k, outline="")
            is_het = v.hex == self.gekozen_hex
            if is_het:
                gekozen = v
                c.create_oval(x - 13 * s, y - 13 * s, x + 13 * s, y + 13 * s, outline="white", width=2)
            if is_het or v.nood or len(self.lijst_v) <= 60:
                c.create_text(x + 11 * s, y - 7 * s, text=v.naam, fill="white" if is_het else k,
                              anchor="w", font=klein)
        self.kaartknop["state"] = "normal" if gekozen else "disabled"
        self.detail["text"] = self._detail(gekozen) if gekozen else "Klik op een vliegtuig voor details."

    @staticmethod
    def _detail(v):
        d = [v.naam, v.reg, v.type, v.hoogte_tekst
             + (f" ({v.hoogte:.0f} ft)" if v.hoogte and not v.grond else ""), v.snelheid_tekst]
        if v.koers is not None:
            d.append(f"koers {v.koers:.0f}°")
        if v.klim and abs(v.klim) >= 250:
            d.append(f"{'stijgt' if v.klim > 0 else 'daalt'} {abs(v.klim) * 0.00508:.0f} m/s")
        d += [f"{v.afstand:.0f} km weg, richting {v.richting:.0f}°",
              f"squawk {v.squawk}" if v.squawk else "", f"ICAO {v.hex.upper()}", v.nood]
        return "   ".join(x for x in d if x)


def main():
    ap = argparse.ArgumentParser(description="Vliegtuigen live (ADS-B) rond een plek")
    ap.add_argument("--plek", default="Schiphol", help='naam uit de lijst of "breedte, lengte"')
    ap.add_argument("--straal", default=50, type=int, choices=(25, 50, 100, 200, 400), help="km")
    ap.add_argument("--tekst", action="store_true", help="eenmalig als tekst tonen")
    a = ap.parse_args()
    try:
        plek = lees_plek(a.plek)
    except ValueError as e:
        ap.error(str(e))
    if a.tekst:
        lijst, dienst = haal_op(plek, a.straal)
        for v in lijst:
            print(f"{v.naam:9} {v.reg:8} {v.type:5} {v.hoogte_tekst:>9} {v.snelheid_tekst:>9} "
                  f"{v.afstand:6.1f} km  {v.nood}")
        print(f"{len(lijst)} vliegtuigen (bron: {dienst})")
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster(a.plek, a.straal).root.mainloop()


if __name__ == "__main__":
    main()

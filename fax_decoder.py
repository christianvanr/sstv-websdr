#!/usr/bin/env python3
"""Weerfax-decoder (HF-fax / WEFAX) voor de systeemaudio van Windows, bijv. een WebSDR in de browser.

    python fax_decoder.py                    venster
    python fax_decoder.py --wav opname.wav   WAV-bestand decoderen zonder venster

Zwart is 1500 Hz en wit 2300 Hz (USB). De decoder start op de starttoon, haalt uit het
fasesignaal de snelheid (60/90/120/240 lijnen per minuut), de linkerrand, de scheefstand en
de afstemming, en stopt op de stoptoon.
"""
from __future__ import annotations

import argparse
import queue
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from sstv_decoder import UITVOERMAP, Opname, audio_apparaten, lees_wav

LPMS = (60, 90, 120, 240)
BREEDTE = {576: 1809, 288: 905}                  # pixels per lijn (pi x IOC)
TONEN = {"start576": 300.0, "start288": 675.0, "stop": 450.0}
MAX_LIJNEN = 3000


class FaxDecoder:
    """Streaming decoder. `gebeurtenis(soort, **gegevens)` met soort start, regel, klaar of status."""

    def __init__(self, fs, gebeurtenis=lambda soort, **g: None, lpm=None):
        self.fs, self.meld, self.vast_lpm = int(fs), gebeurtenis, lpm
        self.dec = max(1, round(fs / 12000))
        self.fd = fs / self.dec
        n = int(fs * 0.003) | 1
        t = np.arange(n) - n // 2
        h = np.sinc(2 * 1100 / fs * t) * np.hamming(n)
        self.h = (h / h.sum())[::-1]
        self.staart = np.zeros(n - 1, complex)
        self.pos = self.fase = 0
        self.vz = None
        self.v = np.zeros(0, np.float32)
        self.v0 = 0                              # index van self.v[0]
        self.n = 0                               # aantal monsters na decimatie
        self.blok = int(self.fd * 0.25)
        self.blokpos = 0
        self.geschiedenis = []                   # (begin, toon) per blok
        self.ioc = 576
        self.goed_tot = 0                        # laatste moment met een fax-achtig signaal
        self.niveau_db, self.midden_hz = -120.0, None
        self._wacht()

    # ------------------------------------------------------------------ toestanden
    def _wacht(self):
        self.staat = "wacht"
        self.lijnen, self.r = [], 0

    def _begin_beeld(self, begin, T, breedte, afwijking=0.0, uitleg=""):
        self.staat, self.T, self.begin, self.W = "beeld", float(T), float(begin), breedte
        self.afw = afwijking
        self.lijnen, self.r = [], 0
        self.lpm = 60 * self.fd / self.T
        self.meld("start", lpm=round(self.lpm), breedte=breedte, uitleg=uitleg)

    def forceer(self, lpm=None):
        """Nu beginnen, zonder starttoon of fasesignaal."""
        if self.staat == "beeld":
            self.rond_af()
        self.ioc = 576
        self._begin_beeld(self.n, 60 * self.fd / (lpm or self.vast_lpm or 120), BREEDTE[576],
                          uitleg="handmatig gestart; linkerrand en scheefstand niet gecorrigeerd")

    def rond_af(self, reden=""):
        if self.staat == "beeld" and len(self.lijnen) >= 20:
            img = Image.fromarray(np.array(self.lijnen, np.uint8), "L")
            self.meld("klaar", beeld=img, lpm=round(self.lpm), reden=reden)
        self._wacht()

    # ------------------------------------------------------------------ verwerking
    def verwerk(self, x):
        x = np.asarray(x, float)
        if not len(x):
            return
        self.niveau_db = 20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-6))
        if len(x) >= 2048:
            P = np.abs(np.fft.rfft(x[:2048] * np.hanning(2048))) ** 2
            f = np.fft.rfftfreq(2048, 1 / self.fs)
            band = P[(f > 1300) & (f < 2500)].sum() / max(P[(f > 300) & (f < 3000)].sum(), 1e-30)
            if band > 0.6:
                self.goed_tot = self.n
        k = self.pos + np.arange(len(x))
        z = x * np.exp(-2j * np.pi * ((k * 1900) % self.fs) / self.fs)
        self.pos += len(x)
        g = np.concatenate([self.staart, z])
        n = len(self.h)
        ramen = np.lib.stride_tricks.sliding_window_view(g, n)[self.fase::self.dec]
        y = ramen @ self.h
        self.fase = self.fase + len(y) * self.dec - (len(g) - n + 1)
        self.staart = g[len(g) - (n - 1):]
        if not len(y):
            return
        zz = y if self.vz is None else np.concatenate([[self.vz], y])
        self.vz = y[-1]
        f = np.angle(zz[1:] * np.conj(zz[:-1])) * self.fd / (2 * np.pi) + 1900
        if self.vz is not None and len(zz) == len(y):
            f = np.concatenate([[1900.0], f])
        self.v = np.concatenate([self.v, ((f - 1500) / 800).astype(np.float32)])
        self.n += len(f)
        self._stap()

    def _stuk(self, a, b):
        return self.v[int(a) - self.v0:int(b) - self.v0]

    def _stap(self):
        while self.blokpos + self.blok <= self.n:
            s = self._stuk(self.blokpos, self.blokpos + self.blok)
            self._toonblok(self._herken_toon(s), self.blokpos)
            self.blokpos += self.blok
        if self.staat == "fase" and self.n - self.fasebegin >= 12 * self.fd:
            self._fasesignaal()
        if self.staat == "beeld":
            self._lijnen()
            if self.n - self.goed_tot > 20 * self.fd:
                self.rond_af("signaal weg")
        # oude monsters weggooien
        if self.staat == "beeld":
            nodig = self.begin + self.r * self.T - 50
        elif self.staat == "fase":
            nodig = self.fasebegin
        else:
            nodig = self.n - 20 * self.fd       # voor 'Nu beginnen' niets nodig, wat marge
        nodig = int(max(self.v0, min(nodig, self.blokpos)))
        if nodig - self.v0 > self.fd:
            self.v = self.v[nodig - self.v0:]
            self.v0 = nodig

    def _herken_toon(self, s):
        s = np.clip(s, -0.5, 1.5)                # klikken van ruis temmen
        s = s - s.mean()
        P = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
        f = np.fft.rfftfreq(len(s), 1 / self.fd)
        tot = P[(f > 100) & (f < 1200)].sum() + 1e-20
        for naam, ft in TONEN.items():
            if P[np.abs(f - ft) < 12].sum() / tot > 0.3:
                return naam
        return None

    def _toonblok(self, soort, t):
        """Een toon telt als hij in de meeste blokken op rij zit; ruis mag er gaten in slaan."""
        g = self.geschiedenis = (self.geschiedenis + [(t, soort)])[-12:]
        laatste = [s for _, s in g]
        # starttoon voorbij: in de 8 blokken ervoor minstens 6 keer dezelfde starttoon, nu 2 keer niet
        if len(g) >= 10 and not any((x or "").startswith("start") for x in laatste[-2:]):
            voor = laatste[-10:-2]
            for naam in ("start576", "start288"):
                if voor.count(naam) >= 6 and self.staat != "fase":
                    if self.staat == "beeld":
                        self.rond_af("nieuwe starttoon")
                    eind = max(b for b, x in g if x == naam) + self.blok
                    self.ioc = int(naam[5:])
                    self.staat, self.fasebegin = "fase", eind
                    self.geschiedenis = []
                    self.meld("status", tekst=f"Starttoon gehoord (IOC {self.ioc}); fasesignaal…")
                    return
        if self.staat in ("beeld", "fase") and laatste[-10:].count("stop") >= 8:
            begin = min(b for b, x in g[-10:] if x == "stop")
            if self.staat == "beeld":
                self._lijnen(tot=begin)
            self.geschiedenis = []
            self.rond_af("stoptoon")

    # ------------------------------------------------------------------ fasesignaal
    def _fasesignaal(self):
        """Elke lijn heeft een korte puls (5%) in de andere kleur: daaruit volgen snelheid,
        begin van de lijn, de echte lijnduur (scheefstand) en de afstemming."""
        oorsprong = self.fasebegin + int(0.25 * self.fd)
        d = self._stuk(oorsprong, self.n).astype(float)
        kandidaten = [self.vast_lpm] if self.vast_lpm else LPMS
        uitslag = []
        for lpm in kandidaten:
            T = 60 * self.fd / lpm
            K = int(len(d) // T)
            if K < 4:
                continue
            B = 400
            idx = np.arange(K)[:, None] * T + np.arange(B)[None, :] * T / B
            M = np.interp(idx, np.arange(len(d)), d)
            prof = np.convolve(M.mean(axis=0), np.ones(3) / 3, "same")
            uitslag.append((lpm, T, float(np.ptp(prof[2:-2]))))
        breedte = BREEDTE.get(self.ioc, 1809)
        if not uitslag or max(u[2] for u in uitslag) < 0.3:
            self._begin_beeld(self.fasebegin, 60 * self.fd / (self.vast_lpm or 120), breedte,
                              uitleg="geen fasesignaal gevonden; linkerrand niet gecorrigeerd")
            return
        beste = max(u[2] for u in uitslag)
        lpm, T, _ = max((u for u in uitslag if u[2] >= 0.75 * beste), key=lambda u: u[0])
        K = int(len(d) // T)
        B = max(400, int(T / 2))
        idx = np.arange(K)[:, None] * T + np.arange(B)[None, :] * T / B
        M = np.interp(idx, np.arange(len(d)), d)
        prof = M.mean(axis=0)
        mid = float(np.median(prof))
        am = int(np.argmax(np.abs(prof - mid)))
        teken = np.sign(prof[am] - mid)
        schuif = B // 2 - am
        rol = np.roll(teken * (prof - mid), schuif)
        piek = rol[B // 2]
        a = b = B // 2
        while a > 0 and rol[a - 1] > 0.5 * piek:
            a -= 1
        while b < B - 1 and rol[b + 1] > 0.5 * piek:
            b += 1
        breed = (b - a + 1) * T / B             # pulsbreedte in monsters
        # pulsmidden per lijn (zwaartepunt), dan een rechte lijn: helling = afwijking van T
        centra, lijn = [], []
        for k in range(K):
            r = np.roll(teken * (M[k] - mid), schuif)[a - (b - a):b + (b - a) + 1].clip(0)
            if r.sum() > 0:
                c = (np.arange(len(r)) * r).sum() / r.sum() + a - (b - a) - schuif
                centra.append(c * T / B)
                lijn.append(k)
        centra, lijn = np.array(centra), np.array(lijn)
        # rondlopen voorkomen: alles dicht bij het eerste centrum houden
        centra = (centra - centra[0] + T / 2) % T - T / 2 + centra[0]
        helling, snij = 0.0, float(np.median(centra))
        if len(lijn) >= 4:
            for _ in range(2):
                p = np.polyfit(lijn, centra, 1)
                rest = centra - np.polyval(p, lijn)
                goed = np.abs(rest) <= max(3 * np.median(np.abs(rest)), 1.0)
                if goed.sum() >= 4:
                    lijn, centra = lijn[goed], centra[goed]
            p = np.polyfit(lijn, centra, 1)
            if abs(p[0]) < 0.002 * T:
                helling, snij = float(p[0]), float(p[1])
        T_echt = T + helling
        begin = oorsprong + snij - breed / 2
        begin -= np.floor((begin - self.fasebegin) / T_echt) * T_echt
        # afstemming: puls en achtergrond zijn zwart en wit
        binnen = np.zeros(B, bool)
        binnen[(np.arange(a, b + 1) - schuif) % B] = True
        n1, n2 = float(np.median(prof[binnen])), float(np.median(prof[~binnen]))
        midden = 1500 + 800 * (n1 + n2) / 2
        afw = 0.0
        if abs(n1 - n2) > 0.5 and abs(midden - 1900) < 400:
            afw = (midden - 1900) / 800
        self.midden_hz = midden
        ppm = helling / T * 1e6
        self._begin_beeld(begin, T_echt, breedte, afw,
                          uitleg=f"fasesignaal: {lpm} lijnen/min, klok {ppm:+.0f} ppm, "
                                 f"midden {midden:.0f} Hz")

    # ------------------------------------------------------------------ lijnen
    def _lijnen(self, tot=None):
        tot = self.n if tot is None else tot
        W, T = self.W, self.T
        k = max(1, round(T / W))
        while self.begin + (self.r + 1) * T + k + 2 <= tot:
            a = self.begin + self.r * T
            lo = int(np.floor(a)) - k
            if lo < self.v0:                   # weggegooid (kan alleen bij een grote sprong)
                self.r += 1
                continue
            s = self._stuk(lo, int(np.ceil(a + T)) + k + 1).astype(float)
            s = np.convolve(s, np.ones(k) / k, "same")
            p = a + (np.arange(W) + 0.5) * T / W - lo
            rij = np.interp(p, np.arange(len(s)), s) - self.afw
            pix = (np.clip(rij, 0, 1) * 255).astype(np.uint8)
            self.lijnen.append(pix)
            self.r += 1
            self.meld("regel", nr=len(self.lijnen), pixels=pix)
            if len(self.lijnen) >= MAX_LIJNEN:
                self.rond_af("maximale lengte")
                return

    def sluit(self):
        self.verwerk(np.zeros(self.fs // 2))
        if self.staat == "fase":
            self._fasesignaal()
        if self.staat == "beeld":
            self._lijnen()
            self.rond_af("einde")


# --------------------------------------------------------------------------- opslaan

def bewaar(img, tijd=None, map_=UITVOERMAP):
    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    pad = map_ / f"fax_{(tijd or datetime.now()):%Y-%m-%d_%H%M%S}.png"
    img.save(pad)
    return pad


# --------------------------------------------------------------------------- venster

class Venster:
    def __init__(self, uitmap=UITVOERMAP):
        import tkinter as tk
        from tkinter import filedialog, ttk
        from PIL import ImageTk
        self.tk, self.filedialog, self.ImageTk = tk, filedialog, ImageTk
        self.uitmap = Path(uitmap)
        self.meldingen, self.opdrachten = queue.Queue(), queue.Queue()
        self.stopvlag, self.draad, self.dec = threading.Event(), None, None
        self.lijnen, self.breedte, self.vernieuw, self.foto = [], 1809, False, None
        self.root = r = tk.Tk()
        s = r.winfo_fpixels("1i") / 96
        self.toonbreedte = int(905 * s)
        r.title("Weerfax-decoder (HF-fax)")
        r.protocol("WM_DELETE_WINDOW", self.sluit)
        boven = ttk.Frame(r, padding=8)
        boven.pack(fill="x")
        ttk.Label(boven, text="Audio:").grid(row=0, column=0, sticky="w")
        self.apparaat = ttk.Combobox(boven, state="readonly", width=55)
        self.apparaat.grid(row=0, column=1, columnspan=3, sticky="w", padx=4)
        self.startknop = ttk.Button(boven, text="Start", command=self.start_stop)
        self.startknop.grid(row=0, column=4, padx=2)
        self.wavknop = ttk.Button(boven, text="WAV openen…", command=self.open_wav)
        self.wavknop.grid(row=0, column=5, padx=2)
        ttk.Label(boven, text="Lijnen/min:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.lpm = ttk.Combobox(boven, state="readonly", width=12,
                                values=["Automatisch"] + [str(l) for l in LPMS])
        self.lpm.current(0)
        self.lpm.grid(row=1, column=1, sticky="w", padx=4, pady=(6, 0))
        ttk.Button(boven, text="Nu beginnen", command=self.nu).grid(row=1, column=2, sticky="w", pady=(6, 0))
        ttk.Button(boven, text="Beeld opslaan", command=self.opslaan).grid(row=1, column=3, sticky="w", pady=(6, 0))
        ttk.Button(boven, text="Scherm wissen", command=self.wis).grid(row=1, column=5, sticky="e", pady=(6, 0))
        midden = ttk.Frame(r, padding=(8, 0))
        midden.pack(fill="both", expand=True)
        self.doek = tk.Canvas(midden, width=self.toonbreedte, height=int(560 * s), bg="#808080",
                              highlightthickness=0)
        balk = ttk.Scrollbar(midden, command=self.doek.yview)
        self.doek["yscrollcommand"] = balk.set
        balk.pack(side="right", fill="y")
        self.doek.pack(side="left", fill="both", expand=True)
        self.plaatje = self.doek.create_image(0, 0, anchor="nw")
        onder = ttk.Frame(r, padding=8)
        onder.pack(fill="x")
        ttk.Label(onder, text="Niveau").pack(side="left")
        self.balk = ttk.Progressbar(onder, maximum=60, length=int(120 * s))
        self.balk.pack(side="left", padx=4)
        self.niveau = ttk.Label(onder, text="–", width=9)
        self.niveau.pack(side="left")
        self.status = ttk.Label(onder, text="Kies het apparaat waarop je browser speelt en klik Start.")
        self.status.pack(side="left", padx=8)
        try:
            self.apparaten = audio_apparaten()
        except (ImportError, OSError) as e:
            self.apparaten = []
            self.status["text"] = f"Geen audioapparaten ({e})."
        self.apparaat["values"] = [a[0] for a in self.apparaten]
        if self.apparaten:
            self.apparaat.current(0)
        else:
            self.startknop["state"] = "disabled"
        r.update_idletasks()
        b, h = r.winfo_reqwidth(), r.winfo_reqheight()
        r.geometry(f"+{max(0, (r.winfo_screenwidth() - b) // 2)}+{max(0, (r.winfo_screenheight() - h) // 4)}")
        self.timer = r.after(200, self.werk_bij)

    def _gekozen_lpm(self):
        k = self.lpm.get()
        return None if k == "Automatisch" else int(k)

    # ------------------------------------------------------------------ acties
    def start_stop(self):
        if self.draad:
            self.stopvlag.set()
            return
        self._start(self._live, self.apparaten[self.apparaat.current()][1])
        self.status["text"] = "Wacht op de starttoon van een fax…"

    def open_wav(self):
        pad = self.filedialog.askopenfilename(filetypes=[("WAV", "*.wav"), ("Alles", "*.*")])
        if pad and not self.draad:
            self._start(self._wav, pad)
            self.status["text"] = f"Leest {Path(pad).name}…"

    def nu(self):
        self.opdrachten.put(("forceer", self._gekozen_lpm()))

    def opslaan(self):
        if self.draad:
            self.opdrachten.put(("rond_af", None))
        elif self.lijnen:
            pad = bewaar(Image.fromarray(np.array(self.lijnen, np.uint8), "L"), map_=self.uitmap)
            self.status["text"] = f"Bewaard: {pad.name}"

    def wis(self):
        self.lijnen, self.vernieuw = [], True

    def _start(self, doel, arg):
        self.stopvlag.clear()
        self.draad = threading.Thread(target=self._veilig, args=(doel, arg), daemon=True)
        self.draad.start()
        self.startknop["text"] = "Stop"
        self.wavknop["state"] = self.apparaat["state"] = "disabled"

    def _veilig(self, doel, arg):
        try:
            doel(arg)
            self.meldingen.put(("einde", {}))
        except Exception as e:                   # tonen in plaats van stil stoppen
            self.meldingen.put(("einde", {"fout": f"Fout: {type(e).__name__}: {e}"}))

    def _decoder(self, fs):
        self.dec = FaxDecoder(fs, lambda soort, **g: self.meldingen.put((soort, g)), self._gekozen_lpm())
        return self.dec

    def _opdrachten(self, dec):
        while not self.opdrachten.empty():
            wat, arg = self.opdrachten.get()
            if wat == "forceer":
                dec.forceer(arg)
            else:
                dec.rond_af("opgeslagen")

    def _live(self, info):
        rij = queue.Queue()
        opname = Opname(info, rij)
        try:
            dec = self._decoder(opname.fs)
            while not self.stopvlag.is_set():
                self._opdrachten(dec)
                try:
                    dec.verwerk(rij.get(timeout=0.2))
                except queue.Empty:
                    pass
            dec.rond_af("gestopt")
        finally:
            opname.stop()

    def _wav(self, pad):
        fs, x = lees_wav(pad)
        dec = self._decoder(fs)
        for i in range(0, len(x), fs // 2):
            if self.stopvlag.is_set():
                break
            self._opdrachten(dec)
            dec.verwerk(x[i:i + fs // 2])
        dec.sluit()

    # ------------------------------------------------------------------ bijwerken
    def werk_bij(self):
        while not self.meldingen.empty():
            soort, g = self.meldingen.get()
            if soort == "start":
                self.lijnen, self.breedte, self.vernieuw = [], g["breedte"], True
                self.status["text"] = f"Ontvangt fax, {g['lpm']} lijnen/min ({g['uitleg']})"
            elif soort == "regel":
                self.lijnen.append(g["pixels"])
                self.vernieuw = True
            elif soort == "klaar":
                pad = bewaar(g["beeld"], map_=self.uitmap)
                self.status["text"] = f"Bewaard: {pad.name} ({g['reden']}). Wacht op de volgende fax…"
            elif soort == "status":
                self.status["text"] = g["tekst"]
            elif soort == "einde":
                self.draad = None
                self.startknop["text"] = "Start"
                self.wavknop["state"] = "normal"
                self.apparaat["state"] = "readonly"
                if g.get("fout"):
                    self.status["text"] = g["fout"]
        if self.vernieuw:
            self.vernieuw = False
            self._teken()
        d = self.dec
        if d and self.draad:
            self.balk["value"] = max(0, d.niveau_db + 60)
            self.niveau["text"] = "stil" if d.niveau_db < -90 else f"{d.niveau_db:.0f} dBFS"
        self.timer = self.root.after(500, self.werk_bij)

    def _teken(self):
        if not self.lijnen:
            self.doek.itemconfigure(self.plaatje, image="")
            self.doek.configure(scrollregion=(0, 0, 1, 1))
            return
        img = Image.fromarray(np.array(self.lijnen, np.uint8), "L")
        f = self.toonbreedte / img.width
        img = img.resize((self.toonbreedte, max(1, round(img.height * f))), Image.BILINEAR)
        onderaan = self.doek.yview()[1] > 0.99
        self.foto = self.ImageTk.PhotoImage(img)
        self.doek.itemconfigure(self.plaatje, image=self.foto)
        self.doek.configure(scrollregion=(0, 0, img.width, img.height))
        if onderaan:
            self.doek.yview_moveto(1.0)

    def sluit(self):
        self.stopvlag.set()
        if self.draad:
            self.draad.join(timeout=3)
            self.werk_bij()
        self.root.after_cancel(self.timer)
        self.root.destroy()


def decodeer_wav(pad, uitmap=UITVOERMAP, lpm=None):
    fs, x = lees_wav(pad)
    uit = []

    def meld(soort, **g):
        if soort == "klaar":
            uit.append(bewaar(g["beeld"], map_=uitmap))
            print(f"fax {g['beeld'].width}x{g['beeld'].height}, {g['lpm']} lijnen/min -> {uit[-1]}")
        elif soort == "start":
            print("start:", g["uitleg"] or f"{g['lpm']} lijnen/min")
    d = FaxDecoder(fs, meld, lpm)
    for i in range(0, len(x), fs):
        d.verwerk(x[i:i + fs])
    d.sluit()
    return uit


def main():
    ap = argparse.ArgumentParser(description="Weerfax-decoder (HF-fax)")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--lpm", type=int, choices=LPMS, help="lijnen per minuut (standaard: automatisch)")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor de beelden")
    a = ap.parse_args()
    if a.wav:
        print(f"{len(decodeer_wav(a.wav, a.map, a.lpm))} beelden")
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

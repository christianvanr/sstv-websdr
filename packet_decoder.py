#!/usr/bin/env python3
"""Packet-decoder (AX.25, 1200 baud AFSK, o.a. APRS) voor de systeemaudio van Windows.

    python packet_decoder.py                    venster
    python packet_decoder.py --wav opname.wav   WAV-bestand decoderen zonder venster

Gebruikt de audio-opname van sstv_decoder.py uit dezelfde map.
"""
from __future__ import annotations

import argparse
import queue
import re
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np

from sstv_decoder import UITVOERMAP, Opname, audio_apparaten, lees_wav

BAUD, F_MARK, F_SPACE = 1200.0, 1200.0, 2200.0
# FM-ontvangers verzwakken 2200 Hz vaak; elke waarde is een aparte beslisser.
SPACE_GAIN = (0.5, 0.71, 1.0, 1.41, 2.0, 2.8, 4.0)


# --------------------------------------------------------------------------- demodulator

def _crc_tabel():
    t = []
    for b in range(256):
        for _ in range(8):
            b = (b >> 1) ^ 0x8408 if b & 1 else b >> 1
        t.append(b)
    return t


CRC_TABEL = _crc_tabel()


def crc_x25(data):
    c = 0xFFFF
    for b in data:
        c = (c >> 8) ^ CRC_TABEL[(c ^ b) & 0xFF]
    return c ^ 0xFFFF


class Beslisser:
    """Bitklok (volgt de nuldoorgangen), NRZI en HDLC voor een verhouding mark/space."""

    def __init__(self, gain, per_bit):
        self.gain, self.T = gain, per_bit
        self.vorige_d = 0.0
        self.niveau = False
        self.volgende = 0.0
        self.vorige_bit = False
        self.enen = 0
        self.bits = None                      # None = buiten een frame

    def verwerk(self, d, t0, frame):
        s = np.concatenate([[self.vorige_d], d])
        hoog = s > 0
        i = np.flatnonzero(hoog[1:] != hoog[:-1])
        randen = t0 - 1 + i + s[i] / (s[i] - s[i + 1])
        T = self.T
        for r in randen.tolist():
            self._bits_tot(r, frame)
            # schuif het bemonsterpunt naar het midden tussen de randen
            fout = (self.volgende - r - T / 2 + T / 2) % T - T / 2
            self.volgende -= fout * (0.25 if self.bits else 0.5)
            self.niveau = not self.niveau
        self._bits_tot(t0 + len(d) - 1, frame)
        self.vorige_d = float(d[-1])
        self.niveau = self.vorige_d > 0

    def _bits_tot(self, t, frame):
        while self.volgende <= t:
            bit = self.niveau == self.vorige_bit     # NRZI: geen wissel = 1
            self.vorige_bit = self.niveau
            self.volgende += self.T
            if bit:
                self.enen += 1
                if self.enen >= 7:
                    self.bits = None
                elif self.bits is not None:
                    self.bits.append(1)
                continue
            enen, self.enen = self.enen, 0
            if enen == 6:                            # vlag 01111110
                if self.bits and len(self.bits) > 7:
                    self._klaar(self.bits[:-6], self.volgende, frame)
                self.bits = []
            elif self.bits is not None and enen != 5:   # na vijf enen is de 0 opvulling
                self.bits.append(0)
                if len(self.bits) > 8 * 400:
                    self.bits = None

    @staticmethod
    def _klaar(bits, t, frame):
        # van de eindvlag staan de eerste 0 en zes enen erin; de enen zijn al weg
        bits = bits[:-1]
        if len(bits) % 8 or len(bits) < 8 * 17:
            return
        data = np.packbits(np.array(bits, np.uint8), bitorder="little").tobytes()
        if crc_x25(data[:-2]) == data[-2] | data[-1] << 8:
            frame(data[:-2], t)


class PacketDecoder:
    """Streaming decoder; roept `pakket(Pakket)` aan voor elk frame met een goede controlesom."""

    def __init__(self, fs, pakket):
        self.pakket = pakket
        self.dec = max(1, round(fs / 22050))
        self.fs, self.fd = float(fs), fs / self.dec
        n = int(fs * 0.002) | 1
        t = np.arange(n) - n // 2

        def laag(f):
            h = np.sinc(2 * f / fs * t) * np.hamming(n)
            return h / h.sum()
        self.fir = laag(2700) - laag(700)
        self.staart = np.zeros(n - 1)
        self.fase = 0
        self.nb = max(4, round(self.fd / BAUD))
        self.rest = np.zeros(self.nb - 1)
        self.t = 0
        self.beslissers = [Beslisser(g, self.fd / BAUD) for g in SPACE_GAIN]
        self.recent = {}
        self.niveau_db = -120.0

    def verwerk(self, x):
        x = np.asarray(x, float)
        for i in range(0, len(x), int(self.fs // 10)):
            self._blok(x[i:i + int(self.fs // 10)])

    def _blok(self, x):
        self.niveau_db = 20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-6))
        g = np.concatenate([self.staart, x])
        self.staart = g[len(g) - len(self.staart):]
        y = np.convolve(g, self.fir, "valid")
        z = y[self.fase::self.dec]
        self.fase = (self.fase - len(y)) % self.dec
        if not len(z):
            return
        z = np.concatenate([self.rest, z])
        self.rest = z[len(z) - self.nb + 1:]
        n = np.arange(self.nb)
        mark, space = (np.abs(np.convolve(z, np.exp(2j * np.pi * f / self.fd * n), "valid"))
                       for f in (F_MARK, F_SPACE))
        for b in self.beslissers:
            b.verwerk(mark - b.gain * space, self.t, self._frame)
        self.t += len(mark)

    def _frame(self, data, t):
        # meerdere beslissers vinden hetzelfde pakket: meld het een keer
        self.recent = {d: w for d, w in self.recent.items() if t - w < 2 * self.fd}
        if any(d == data and abs(t - w) < 0.05 * self.fd for d, w in self.recent.items()):
            return
        self.recent[data] = t
        p = Pakket.lees(data)
        if p:
            self.pakket(p)

    def sluit(self):
        self.verwerk(np.zeros(int(self.fs * 0.1)))


# --------------------------------------------------------------------------- AX.25

class Pakket:
    @classmethod
    def lees(cls, data):
        adressen, i = [], 0
        while True:
            a = data[i:i + 7]
            if len(a) < 7 or len(adressen) == 10:
                return None
            naam = bytes(b >> 1 for b in a[:6]).decode("ascii").rstrip()
            if any(b & 1 for b in a[:6]) or not re.fullmatch(r"[A-Z0-9]{1,6}", naam):
                return None
            ssid = a[6] >> 1 & 15
            adressen.append((naam + (f"-{ssid}" if ssid else ""), bool(a[6] & 0x80)))
            i += 7
            if a[6] & 1:
                break
        if len(adressen) < 2 or i >= len(data):
            return None
        p = cls()
        p.tijd = datetime.now()
        p.naar, p.van = adressen[0][0], adressen[1][0]
        p.via = [n + ("*" if h else "") for n, h in adressen[2:]]
        ctl = data[i]
        p.info, pid = b"", None
        if ctl & 1 == 0 or ctl & 0xEF == 0x03:       # I- of UI-frame: met inhoud
            pid = data[i + 1] if len(data) > i + 1 else None
            p.info = data[i + 2:]
        p.lat = p.lon = None
        if ctl & 0xEF == 0x03 and pid == 0xF0:
            p.soort, p.tekst, plek = lees_aprs(p.naar, p.info)
            if plek:
                p.lat, p.lon = plek
        else:
            p.soort, p.tekst = _frametype(ctl), _tekst(p.info)
        return p

    @property
    def regel(self):
        """Gangbare notatie: VAN>NAAR,VIA:inhoud"""
        return f"{self.van}>{','.join([self.naar] + self.via)}:{_tekst(self.info)}"


def _frametype(c):
    if c & 1 == 0:
        return "Data"
    if c & 3 == 1:
        return {1: "Ontvangen (RR)", 5: "Wacht (RNR)", 9: "Herhaal (REJ)"}.get(c & 15, "Besturing")
    return {0x03: "Tekst", 0x2F: "Verbinden", 0x43: "Verbreken", 0x63: "Akkoord",
            0x0F: "Niet verbonden"}.get(c & 0xEF, "Besturing")


def _tekst(b):
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        s = b.decode("latin-1")
    return "".join(c if c.isprintable() else " " if c in "\r\n\t" else "·" for c in s).strip()


# --------------------------------------------------------------------------- APRS

def lees_aprs(naar, info):
    """-> (soort, leesbare tekst, (lat, lon) of None)"""
    ruw = info.decode("latin-1")
    if not ruw:
        return "Leeg", "", None
    c, rest = ruw[0], ruw[1:]
    try:
        if c in "`'":
            r = _mic_e(naar, info)
            if r:
                return r
        elif c in "!=/@":
            r = _positie(rest[7:] if c in "/@" else rest)
            if r:
                return r
        elif c == ":" and len(rest) >= 10 and rest[9] == ":":
            return "Bericht", f"aan {rest[:9].strip()}: {_tekst(info[11:])}", None
        elif c == ">":
            return "Status", _tekst(info[1:]), None
        elif c == ";" and len(rest) > 17:
            r = _positie(rest[17:])
            if r:
                weg = " (verwijderd)" if rest[9] == "_" else ""
                return "Object", f"{rest[:9].strip()}{weg}: {r[1]}", r[2]
        elif c == ")" and (m := re.match(r"(.{3,9}?)([!_])", rest)):
            r = _positie(rest[m.end():])
            if r:
                return "Object", f"{m[1].strip()}: {r[1]}", r[2]
        elif c == "T":
            return "Telemetrie", _tekst(info[1:]), None
        elif c == "_":
            return "Weer", _weer(rest[8:]) or _tekst(info), None
        elif c == "?":
            return "Vraag", _tekst(info[1:]), None
        elif c == "}":                       # pakket van een ander station, vaak van internet
            m = re.match(rb"([A-Za-z0-9-]{1,9})>([A-Za-z0-9-]{1,9})[^:]*:(?!\})", info[1:])
            if m:
                soort, tekst, plek = lees_aprs(m[2].decode(), info[1 + m.end():])
                return soort, f"[doorgegeven van {m[1].decode()}] {tekst}", plek
            return "Doorgegeven", _tekst(info[1:]), None
    except (ValueError, IndexError):
        pass
    return "Overig", _tekst(info), None


def _positie(s):
    m = re.match(r"(\d\d)([\d ]{2}\.[\d ]{2})([NS])(.)(\d{3})([\d ]{2}\.[\d ]{2})([EW])(.)", s, re.S)
    if m:
        # spaties = bewust onnauwkeurig; neem het midden van het vak
        minuut = lambda t: float(t.replace(" ", "5", 1).replace(" ", "0"))
        lat = (int(m[1]) + minuut(m[2]) / 60) * (1 if m[3] == "N" else -1)
        lon = (int(m[5]) + minuut(m[6]) / 60) * (1 if m[7] == "E" else -1)
        teken, rest, extra = m[8], s[m.end():], []
        if re.match(r"\d{3}/\d{3}", rest) and teken != "_":
            koers, knopen = int(rest[:3]), int(rest[4:7])
            if knopen:
                extra.append(f"{knopen * 1.852:.0f} km/u, koers {koers}°")
            rest = rest[7:]
    elif len(s) >= 13 and all("!" <= k <= "{" for k in s[1:9]):      # gecomprimeerd (base-91)
        b91 = lambda t: sum((ord(k) - 33) * 91 ** (3 - j) for j, k in enumerate(t))
        lat, lon = 90 - b91(s[1:5]) / 380926, -180 + b91(s[5:9]) / 190463
        teken, rest, extra = s[9], s[13:], []
        k, v, t = ord(s[10]) - 33, ord(s[11]) - 33, ord(s[12]) - 33
        if 0 <= k <= 89 and t & 0x18 != 0x10:
            snelheid = (1.08 ** v - 1) * 1.852
            if snelheid >= 1:
                extra.append(f"{snelheid:.0f} km/u, koers {k * 4}°")
            if teken == "_":
                rest = f"{k * 4:03d}/{(1.08 ** v - 1) * 1.15078:03.0f}" + rest
                extra = []
    else:
        return None
    if not (abs(lat) <= 90 and abs(lon) <= 180):
        return None
    if teken == "_" and (w := _weer(rest)):
        return "Weer", f"{_plek(lat, lon)}, {w}", (lat, lon)
    if h := re.search(r"/A=(-?\d{5,6})", rest):
        extra.append(f"{int(h[1]) * 0.3048:.0f} m hoog")
        rest = rest.replace(h[0], "")
    return "Positie", _plak(lat, lon, extra, _tekst(rest.encode("latin-1"))), (lat, lon)


def _mic_e(naar, info):
    d = naar.split("-")[0]
    if len(d) != 6 or len(info) < 9:
        return None
    cijfers = ""
    for k in d:
        if k.isdigit():
            cijfers += k
        elif "A" <= k <= "J":
            cijfers += chr(ord(k) - 17)
        elif "P" <= k <= "Y":
            cijfers += chr(ord(k) - 32)
        elif k in "KLZ":
            cijfers += "5"
        else:
            return None
    lat = int(cijfers[:2]) + float(cijfers[2:4] + "." + cijfers[4:]) / 60
    if d[3] < "P":
        lat = -lat
    graad, minuut, honderdste = (b - 28 for b in info[1:4])
    if d[4] >= "P":
        graad += 100
    if 180 <= graad <= 189:
        graad -= 80
    elif 190 <= graad <= 199:
        graad -= 190
    lon = graad + ((minuut - 60 if minuut >= 60 else minuut) + honderdste / 100) / 60
    if d[5] >= "P":
        lon = -lon
    sp, dc, se = (b - 28 for b in info[4:7])
    knopen, koers = sp * 10 + dc // 10, dc % 10 * 100 + se
    knopen, koers = knopen - 800 * (knopen >= 800), koers - 400 * (koers >= 400)
    if not (abs(lat) <= 90 and abs(lon) <= 180 and 0 <= koers <= 360 and knopen >= 0):
        return None
    extra = [f"{knopen * 1.852:.0f} km/u, koers {koers}°"] if knopen else []
    rest = info[9:].decode("latin-1")
    if m := re.search(r"([!-{]{3})\}", rest[:5]):
        h = sum((ord(k) - 33) * 91 ** (2 - j) for j, k in enumerate(m[1])) - 10000
        extra.append(f"{h} m hoog")
        rest = rest[m.end():]
    return "Positie", _plak(lat, lon, extra, _tekst(rest.encode("latin-1"))), (lat, lon)


def _weer(s):
    uit = []
    if m := re.match(r"(\d{3})/(\d{3})", s):
        uit.append(f"wind {int(m[2]) * 1.609:.0f} km/u uit {int(m[1])}°")
    elif m := re.match(r"c(\d{3})s(\d{3})", s):
        uit.append(f"wind {int(m[2]) * 1.609:.0f} km/u uit {int(m[1])}°")
    for sleutel, patroon, maak in (
            ("g", r"g(\d{3})", lambda v: f"windstoten {v * 1.609:.0f} km/u"),
            ("t", r"t(-?\d{2,3})", lambda v: f"{(v - 32) / 1.8:.1f} °C"),
            ("h", r"h(\d\d)", lambda v: f"vocht {v or 100}%"),
            ("b", r"b(\d{5})", lambda v: f"{v / 10:.1f} hPa"),
            ("r", r"r(\d{3})", lambda v: f"regen {v * 0.254:.1f} mm/u" if v else "")):
        if m := re.search(patroon, s):
            uit.append(maak(int(m[1])))
    return ", ".join(u.replace(".", ",") for u in uit if u)


def _plek(lat, lon):
    return (f"{abs(lat):.4f}°{'N' if lat >= 0 else 'Z'} "
            f"{abs(lon):.4f}°{'O' if lon >= 0 else 'W'}").replace(".", ",")


def _plak(lat, lon, extra, commentaar):
    return ", ".join([_plek(lat, lon)] + extra) + (f" – {commentaar}" if commentaar else "")


# --------------------------------------------------------------------------- logboek

def schrijf_log(p, map_=UITVOERMAP):
    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    pad = map_ / f"packet_{p.tijd:%Y-%m-%d}.txt"
    with open(pad, "a", encoding="utf-8") as f:
        f.write(f"{p.tijd:%H:%M:%S}  {p.regel}\n")
    return pad


# --------------------------------------------------------------------------- venster

class Venster:
    TITEL = "Packet-decoder (APRS / AX.25)"
    KOLOMMEN = (("tijd", "Tijd", 80), ("van", "Van", 100), ("via", "Via", 190),
                ("soort", "Soort", 100), ("inhoud", "Inhoud", 500))
    DECODER = PacketDecoder
    WAT = "pakketten"
    KAART = True

    @staticmethod
    def rij(p):
        return f"{p.tijd:%H:%M:%S}", p.van, ", ".join(p.via), p.soort, p.tekst

    bewaar = staticmethod(schrijf_log)

    def __init__(self, uitmap):
        import tkinter as tk
        from tkinter import filedialog, ttk
        self.filedialog, self.uitmap = filedialog, uitmap
        self.meldingen, self.draad, self.stopvlag = queue.Queue(), None, threading.Event()
        self.pakketten, self.aantal = {}, 0

        self.root = r = tk.Tk()
        r.title(self.TITEL)
        schaal = r.winfo_fpixels("1i") / 96      # schermschaling van Windows
        b = min(int(1000 * schaal), int(r.winfo_screenwidth() * 0.94))
        h = min(int(560 * schaal), int(r.winfo_screenheight() * 0.85))
        r.geometry(f"{b}x{h}+{(r.winfo_screenwidth() - b) // 2}+{int(20 * schaal)}")
        r.protocol("WM_DELETE_WINDOW", self.sluit)
        r.tk.call("ttk::style", "configure", "Treeview", "-rowheight",
                  int(23 * schaal))
        boven = ttk.Frame(r, padding=8)
        boven.pack(fill="x")
        ttk.Label(boven, text="Audio:").pack(side="left")
        self.apparaat = ttk.Combobox(boven, state="readonly", width=48)
        self.apparaat.pack(side="left", padx=4)
        self.startknop = ttk.Button(boven, text="Start", command=self.start_stop)
        self.startknop.pack(side="left", padx=2)
        self.wavknop = ttk.Button(boven, text="WAV openen…", command=self.open_wav)
        self.wavknop.pack(side="left", padx=2)
        ttk.Button(boven, text="Lijst wissen", command=self.wis).pack(side="right")
        self.kaartknop = ttk.Button(boven, text="Op kaart", command=self.kaart, state="disabled")
        if self.KAART:
            self.kaartknop.pack(side="right", padx=4)

        onder = ttk.Frame(r, padding=8)
        onder.pack(side="bottom", fill="x")
        self.ruw = ttk.Label(onder, text="", font=("Consolas", 9), wraplength=int(960 * schaal))
        self.ruw.pack(fill="x", pady=(0, 6))
        ttk.Label(onder, text="Niveau").pack(side="left")
        self.balk = ttk.Progressbar(onder, maximum=60, length=160)
        self.balk.pack(side="left", padx=4)
        self.niveau = ttk.Label(onder, text="–", width=10)
        self.niveau.pack(side="left")
        self.status = ttk.Label(onder, text="Kies het apparaat waarop de browser speelt en klik Start.")
        self.status.pack(side="left", padx=8)

        midden = ttk.Frame(r, padding=(8, 0))
        midden.pack(fill="both", expand=True)
        self.lijst = ttk.Treeview(midden, columns=[k[0] for k in self.KOLOMMEN],
                                  show="headings", selectmode="browse")
        for k, kop, b in self.KOLOMMEN:
            self.lijst.heading(k, text=kop, anchor="w")
            self.lijst.column(k, width=int(b * schaal), stretch=k == "inhoud")
        rol = ttk.Scrollbar(midden, command=self.lijst.yview)
        self.lijst.config(yscrollcommand=rol.set)
        rol.pack(side="right", fill="y")
        self.lijst.pack(fill="both", expand=True)
        self.lijst.bind("<<TreeviewSelect>>", self.gekozen)
        self.lijst.bind("<Double-1>", lambda _: self.kaart())

        try:
            self.apparaten = audio_apparaten()
        except (ImportError, OSError) as e:
            self.apparaten = []
            self.status["text"] = f"Alleen WAV-bestanden mogelijk ({e})."
        self.apparaat["values"] = [a[0] for a in self.apparaten]
        if self.apparaten:
            self.apparaat.current(0)
        else:
            self.startknop["state"] = "disabled"
        self.timer = r.after(100, self.werk_bij)

    # -- bediening

    def start_stop(self):
        if self.draad:
            self.stopvlag.set()
        else:
            self.start(self._draai_live, self.apparaten[self.apparaat.current()][1])

    def open_wav(self):
        pad = self.filedialog.askopenfilename(filetypes=[("WAV-bestand", "*.wav")])
        if pad:
            self.start(self._draai_wav, pad)

    def start(self, doel, *args):
        self.stopvlag.clear()
        self.draad = threading.Thread(target=self._veilig, args=(doel, *args), daemon=True)
        self.draad.start()
        self.startknop.config(text="Stop", state="normal")
        self.wavknop["state"] = self.apparaat["state"] = "disabled"
        self.status["text"] = "Luistert…"

    def wis(self):
        """Maakt de lijst leeg; het logbestand blijft staan."""
        self.lijst.delete(*self.lijst.get_children())
        self.pakketten.clear()
        self.ruw["text"] = ""
        self.kaartknop["state"] = "disabled"

    def _huidig(self):
        k = self.lijst.selection()
        return self.pakketten.get(k[0]) if k else None

    def gekozen(self, _):
        p = self._huidig()
        self.ruw["text"] = p.regel if p else ""
        self.kaartknop["state"] = "normal" if p and p.lat is not None else "disabled"

    def kaart(self):
        p = self._huidig()
        if p and p.lat is not None:
            webbrowser.open(f"https://www.openstreetmap.org/?mlat={p.lat:.5f}&mlon={p.lon:.5f}"
                            f"#map=13/{p.lat:.5f}/{p.lon:.5f}")

    def sluit(self):
        self.stopvlag.set()
        if self.draad:
            self.draad.join(timeout=3)
        self.leeg_meldingen()
        self.root.after_cancel(self.timer)
        self.root.destroy()

    # -- werkdraad

    def _veilig(self, doel, *args):
        fout = None
        try:
            doel(*args)
        except Exception as e:                   # tonen in plaats van stil stoppen
            fout = f"Fout: {type(e).__name__}: {e}"
        self.meldingen.put(("gestopt", fout))

    def _pakket(self, p):
        self.meldingen.put(("pakket", p))

    def _draai_live(self, info):
        rij = queue.Queue()
        opname = Opname(info, rij)
        try:
            dec = self.DECODER(opname.fs, self._pakket)
            while not self.stopvlag.is_set():
                try:
                    dec.verwerk(rij.get(timeout=0.2))
                except queue.Empty:
                    continue
                self.meldingen.put(("niveau", dec.niveau_db))
        finally:
            opname.stop()

    def _draai_wav(self, pad):
        fs, x = lees_wav(pad)
        dec = self.DECODER(fs, self._pakket)
        for i in range(0, len(x), fs):
            if self.stopvlag.is_set():
                break
            dec.verwerk(x[i:i + fs])
        dec.sluit()

    # -- weergave

    def leeg_meldingen(self):
        while not self.meldingen.empty():
            soort, g = self.meldingen.get()
            if soort == "niveau":
                self.balk["value"] = max(0, g + 60)
                self.niveau["text"] = "stil" if g < -90 else f"{g:.0f} dBFS"
            elif soort == "pakket":
                onderaan = self.lijst.yview()[1] >= 0.999
                k = self.lijst.insert("", "end", values=self.rij(g))
                self.pakketten[k] = g
                if len(self.pakketten) > 2000:
                    oud = self.lijst.get_children()[0]
                    self.lijst.delete(oud)
                    self.pakketten.pop(oud)
                if onderaan:
                    self.lijst.see(k)
                self.aantal += 1
                pad = self.bewaar(g, self.uitmap)
                self.status["text"] = f"{self.aantal} {self.WAT} ontvangen, bewaard in {pad.name}"
            else:
                self.draad = None
                self.startknop.config(text="Start", state="normal" if self.apparaten else "disabled")
                self.wavknop["state"], self.apparaat["state"] = "normal", "readonly"
                self.status["text"] = g or f"Gestopt, {self.aantal} {self.WAT} ontvangen."

    def werk_bij(self):
        self.leeg_meldingen()
        self.timer = self.root.after(100, self.werk_bij)


# --------------------------------------------------------------------------- opdrachtregel

def decodeer_wav(pad, uitmap=UITVOERMAP):
    fs, x = lees_wav(pad)
    uit = []
    d = PacketDecoder(fs, uit.append)
    d.verwerk(x)
    d.sluit()
    for p in uit:
        schrijf_log(p, uitmap)
        print(f"{p.regel}\n    [{p.soort}] {p.tekst}")
    return uit


def main():
    ap = argparse.ArgumentParser(description="Packet-decoder (AX.25/APRS, 1200 baud)")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor het logbestand")
    a = ap.parse_args()
    if a.wav:
        print(f"{len(decodeer_wav(a.wav, a.map))} pakketten")
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

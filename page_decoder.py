#!/usr/bin/env python3
"""Page-decoder (POCSAG, 512/1200/2400 baud) voor de systeemaudio van Windows.

    python page_decoder.py                    venster
    python page_decoder.py --wav opname.wav   WAV-bestand decoderen zonder venster

Gebruikt de audio-opname van sstv_decoder.py en het venster van packet_decoder.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from packet_decoder import Venster
from sstv_decoder import UITVOERMAP, lees_wav

BAUDS = (512, 1200, 2400)
SYNC, LEEG = 0x7CD215D8, 0x7A89C197
VOL = 0xFFFFFFFF
CIJFERS = "0123456789*U -)("


# --------------------------------------------------------------------------- foutcorrectie

def codewoord(data21):
    """21 databits -> 32 bits met BCH(31,21)-controle en even pariteit."""
    r = data21 << 10
    for i in range(20, -1, -1):
        if r >> (i + 10) & 1:
            r ^= 0x769 << i
    w = (data21 << 10 | r) << 1
    return w | (w.bit_count() & 1)


def _syndroom(w):
    r = w >> 1
    for i in range(20, -1, -1):
        if r >> (i + 10) & 1:
            r ^= 0x769 << i
    return r


# syndroom -> te wisselen bits, voor alle patronen van 1 en 2 fouten in de 31 codebits
HERSTEL = {_syndroom(1 << a | 1 << b): 1 << a | 1 << b for a in range(1, 32) for b in range(1, a)}
HERSTEL.update({_syndroom(1 << a): 1 << a for a in range(1, 32)})


def herstel(w):
    """-> (woord, aantal herstelde bits) of (None, 3) als er te veel fouten zijn."""
    s = _syndroom(w)
    fouten = 0
    if s:
        masker = HERSTEL.get(s)
        if masker is None:
            return None, 3
        w ^= masker
        fouten = masker.bit_count()
    if w.bit_count() & 1:                        # pariteitsbit zelf fout
        w, fouten = w ^ 1, fouten + 1
    return (w, fouten) if fouten <= 2 else (None, 3)


# --------------------------------------------------------------------------- berichten

class Bericht:
    lat = lon = None

    def __init__(self, adres, functie, baud, bits):
        self.tijd = datetime.now()
        self.adres, self.functie, self.baud = adres, functie, baud
        self.soort, self.tekst = lees_inhoud(bits, functie)

    @property
    def regel(self):
        return (f"POCSAG{self.baud}  adres {self.adres:07d}  functie {self.functie}  "
                f"[{self.soort}] {self.tekst}")


def lees_inhoud(bits, functie):
    """bits: 0/1 of None (onleesbaar). Het protocol vermeldt niet of het cijfers of tekst zijn;
    functie 0 is volgens afspraak meestal cijfers, de rest tekst."""
    if not bits:
        return "Oproep", "(alleen een pieptoon)"

    def groepen(n):
        for i in range(0, len(bits) - n + 1, n):
            g = bits[i:i + n]
            yield None if None in g else sum(b << j for j, b in enumerate(g))
    tekens = list(groepen(7))
    while tekens and tekens[-1] in (0, 3, 4, 23):        # opvulling en einde-tekens
        tekens.pop()
    leesbaar = [t for t in tekens if t is not None]
    goed = sum(32 <= t < 127 or t in (9, 10, 13) for t in leesbaar)
    is_tekst = bool(leesbaar) and goed >= 0.9 * len(leesbaar)
    cijfers = "".join("?" if c is None else CIJFERS[c] for c in groepen(4)).rstrip(" ")
    is_cijfers = bool(cijfers) and not set(cijfers) & set("*U")
    if is_tekst and not (functie == 0 and is_cijfers):
        return "Tekst", "".join("?" if t is None else chr(t) if 32 <= t < 127
                                else " " if t in (9, 10, 13) else "·" for t in tekens).strip()
    if is_cijfers or functie == 0:
        return "Cijfers", cijfers
    return "Onbekend", "".join("?" if t is None else chr(t) if 32 <= t < 127 else "·" for t in tekens)


class Uitzending:
    """Alles tussen de eerste sync en het einde, van een beslisser."""

    def __init__(self):
        self.berichten, self.fouten, self.woorden = [], 0, 0
        self.open = None                         # (adres, functie, bits)

    def batch(self, woorden, baud):
        hersteld = [herstel(w) for w in woorden]
        if sum(f <= 1 for _, f in hersteld) < 10:     # in ruis lukt dat vrijwel nooit
            return False
        self.woorden += 16
        for i, (w, f) in enumerate(hersteld):
            self.fouten += f if w is not None else 10
            if w is None:
                if self.open:
                    self.open[2].extend([None] * 20)
            elif w >> 31:
                if self.open:
                    self.open[2].extend(w >> k & 1 for k in range(30, 10, -1))
            else:
                self.sluit(baud)
                if w != LEEG:
                    self.open = ((w >> 13 & 0x3FFFF) << 3 | i // 2, w >> 11 & 3, [])
        return True

    def sluit(self, baud):
        if self.open:
            self.berichten.append(Bericht(*self.open[:2], baud, self.open[2]))
            self.open = None


# --------------------------------------------------------------------------- demodulator

class Beslisser:
    """Bitklok en synchronisatie voor een baudrate en een manier van beslissen."""

    def __init__(self, baud, fd, voor, drempel):
        self.baud, self.T = baud, fd / baud
        self.voor, self.drempel = voor, drempel       # drempel None = niveau, anders flanken
        self.n = max(2, round(0.7 * self.T))
        self.half = max(1, round(self.T / 2))
        self.staart = np.zeros(self.n - 1 + 2 * self.half)
        self.sterkte = self.midden = 0.0
        self.niveau, self.volgende = False, 0.0
        self.reg, self.teller, self.woorden = 0, 0, None
        self.keer = 0
        self.uit, self.begin = None, 0.0

    def verwerk(self, x, t0, klaar):
        g = np.concatenate([self.staart, x])
        self.staart = g[len(g) - len(self.staart):]
        c = np.concatenate([[0.0], np.cumsum(g)])
        s = c[self.n:] - c[:-self.n]
        if self.drempel is None:
            m = s[self.half:len(s) - self.half]
            self.midden += (float(m.mean()) - self.midden) * 0.3
            hoog = m > self.midden
        else:
            # flanken: ongevoelig voor de lage tonen die een FM-geluidsfilter wegneemt
            e = s[2 * self.half:] - s[:-2 * self.half]
            top = float(np.percentile(np.abs(e), 95))
            self.sterkte = max(top, 0.5 * (self.sterkte + top))
            i = np.where(np.abs(e) > self.drempel * self.sterkte, np.arange(len(e)), -1)
            i = np.maximum.accumulate(i)
            hoog = np.where(i >= 0, e[i] > 0, self.niveau)
        wissel = np.flatnonzero(np.diff(hoog, prepend=self.niveau))
        T = self.T
        for r in (t0 + wissel).tolist():
            self._bits_tot(r, klaar)
            fout = (self.volgende - r) % T - T / 2
            self.volgende -= fout * 0.2
            self.niveau = not self.niveau
        self._bits_tot(t0 + len(hoog) - 1e-6, klaar)

    def _bits_tot(self, t, klaar):
        while self.volgende < t:
            self.reg = (self.reg << 1 & VOL) | self.niveau
            self.volgende += self.T
            if self.woorden is None:
                if (self.reg ^ SYNC).bit_count() <= 2:
                    self.keer = 0
                elif (self.reg ^ SYNC ^ VOL).bit_count() <= 2:
                    self.keer = VOL              # signaal staat op zijn kop
                else:
                    continue
                self.woorden, self.teller, self.begin = [], 0, self.volgende
                continue
            self.teller += 1
            if self.teller < 32:
                continue
            self.teller = 0
            w = self.reg ^ self.keer
            if len(self.woorden) < 16:
                self.woorden.append(w)
                if len(self.woorden) == 16:
                    self.uit = self.uit or Uitzending()
                    if not self.uit.batch(self.woorden, self.baud):
                        self._einde(klaar)
            elif (w ^ SYNC).bit_count() <= 6:
                self.woorden = []
            else:
                self._einde(klaar)

    def _einde(self, klaar):
        uit, self.uit, self.woorden = self.uit, None, None
        if uit:
            uit.sluit(self.baud)
            if uit.berichten and uit.fouten <= 2 * uit.woorden:
                klaar(self.baud, self.begin, self.volgende, uit)


class PageDecoder:
    """Streaming decoder; roept `bericht(Bericht)` aan voor elk pieperbericht."""

    def __init__(self, fs, bericht):
        self.bericht = bericht
        self.dec = max(1, round(fs / 22050))
        self.fs, self.fd = float(fs), fs / self.dec
        n = int(fs * 0.001) | 1
        t = np.arange(n) - n // 2
        self.fir = np.sinc(2 * 3500 / fs * t) * np.hamming(n)
        self.fir /= self.fir.sum()
        self.staart = np.zeros(n - 1)
        self.fase, self.t, self.vorige = 0, 0, 0.0
        self.lek = float(np.exp(-2 * np.pi * 300 / self.fd))
        self.beslissers = [Beslisser(b, self.fd, voor, d) for b in BAUDS
                           for voor in (False, True) for d in (None, 0.35, 0.55)]
        self.wacht = []                          # uitzendingen waarvan de beste nog gekozen wordt
        self.niveau_db = -120.0

    def verwerk(self, x):
        x = np.asarray(x, float)
        stap = int(self.fs // 10)
        for i in range(0, len(x), stap):
            self._blok(x[i:i + stap])

    def _blok(self, x):
        self.niveau_db = 20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-6))
        g = np.concatenate([self.staart, x])
        self.staart = g[len(g) - len(self.staart):]
        y = np.convolve(g, self.fir, "valid")
        z = y[self.fase::self.dec]
        self.fase = (self.fase - len(y)) % self.dec
        if not len(z):
            return
        # ontvangers dempen hoge tonen (de-emphasis); dit draait dat terug
        op = z - self.lek * np.concatenate([[self.vorige], z[:-1]])
        self.vorige = float(z[-1])
        for b in self.beslissers:
            b.verwerk(op if b.voor else z, self.t, self._klaar)
        self.t += len(z)
        self._kies(self.t - 0.1 * self.fd)

    def _klaar(self, baud, begin, eind, uit):
        self.wacht.append((baud, begin, eind, uit))

    def _kies(self, tot):
        """De beslissers vinden dezelfde uitzending. Wacht tot ze er allemaal mee klaar zijn en
        neem dan de langste met de minste fouten."""
        while self.wacht:
            baud, begin, eind, _ = min(self.wacht, key=lambda w: w[1])
            groep, vorige = [], -1
            while len(groep) != vorige:          # alles wat (via een ander) overlapt
                vorige = len(groep)
                groep = [w for w in self.wacht if w[0] == baud and w[1] < eind]
                eind = max(w[2] for w in groep)
            if eind > tot or any(b.baud == baud and b.woorden is not None and b.begin < eind
                                 for b in self.beslissers):
                return
            self.wacht = [w for w in self.wacht if w not in groep]
            for b in max(groep, key=lambda w: w[3].woorden * 2 - w[3].fouten)[3].berichten:
                self.bericht(b)

    def sluit(self):
        self.verwerk(np.zeros(int(self.fs * 0.2)))
        for b in self.beslissers:
            b._einde(self._klaar)
        self._kies(float("inf"))


# --------------------------------------------------------------------------- logboek en venster

def schrijf_log(b, map_=UITVOERMAP):
    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    pad = map_ / f"page_{b.tijd:%Y-%m-%d}.txt"
    with open(pad, "a", encoding="utf-8") as f:
        f.write(f"{b.tijd:%H:%M:%S}  {b.regel}\n")
    return pad


class PageVenster(Venster):
    TITEL = "Page-decoder (POCSAG)"
    KOLOMMEN = (("tijd", "Tijd", 80), ("adres", "Adres", 90), ("functie", "Functie", 70),
                ("baud", "Baud", 60), ("soort", "Soort", 80), ("inhoud", "Inhoud", 590))
    DECODER = PageDecoder
    WAT = "berichten"
    KAART = False
    bewaar = staticmethod(schrijf_log)

    @staticmethod
    def rij(b):
        return f"{b.tijd:%H:%M:%S}", f"{b.adres:07d}", b.functie, b.baud, b.soort, b.tekst


def decodeer_wav(pad, uitmap=UITVOERMAP):
    fs, x = lees_wav(pad)
    uit = []
    d = PageDecoder(fs, uit.append)
    d.verwerk(x)
    d.sluit()
    for b in uit:
        schrijf_log(b, uitmap)
        print(b.regel)
    return uit


def main():
    ap = argparse.ArgumentParser(description="Page-decoder (POCSAG 512/1200/2400)")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor het logbestand")
    a = ap.parse_args()
    if a.wav:
        print(f"{len(decodeer_wav(a.wav, a.map))} berichten")
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    PageVenster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

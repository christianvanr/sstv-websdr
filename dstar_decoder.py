#!/usr/bin/env python3
"""D-STAR-decoder (DV, 4800 bit/s GMSK) voor de systeemaudio van Windows.

    python dstar_decoder.py                    venster
    python dstar_decoder.py --wav opname.wav   WAV-bestand decoderen zonder venster

Toont wie er zendt, naar wie en via welke repeater, plus tekstberichten en posities.
De spraak zelf (AMBE-codec) wordt niet hoorbaar gemaakt.

Het geluidsfilter van een ontvanger neemt de lage tonen weg die D-STAR nodig heeft. Daarom
wordt per stuk uitzending de vervorming gemeten uit de al besliste bits en weer afgetrokken.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from packet_decoder import Venster, crc_x25, lees_aprs
from sstv_decoder import UITVOERMAP, lees_wav

BAUD = 4800
SUPER = 2016                                     # 21 frames van 96 bits
RAND = 32                                        # bits aan weerszijden voor het kanaalmodel


def bits_van(data):
    """bytes -> bits, laagste bit eerst"""
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little")


def bytes_van(bits):
    return np.packbits(np.asarray(bits, np.uint8), bitorder="little").tobytes()


def _bits(s):
    return np.array([int(c) for c in s], np.uint8)


FRAMESYNC = _bits("10" * 12 + "111011001010000")
DATASYNC = bits_van(b"\x55\x2d\x16")
EINDE = _bits("10" * 16 + "000100110101111")
TREKKEN = b"\x70\x4f\x93"                        # scrambler van de langzame data


def _scrambler(n):
    s, uit = [1] * 7, []
    for _ in range(n):
        b = s[3] ^ s[6]
        uit.append(b)
        s = [b] + s[:-1]
    return np.array(uit, np.uint8)


SCRAMBLER = _scrambler(660)
# ontvangen bit i hoort op plaats VOLGORDE[i] van de foutcorrectie
VOLGORDE = np.array([r + 24 * k for r in range(24) for k in range(28) if r + 24 * k < 660])


# --------------------------------------------------------------------------- header

def codeer_header(data41):
    b = np.concatenate([bits_van(data41), [0, 0]]).astype(int)
    d1, d2 = np.concatenate([[0], b[:-1]]), np.concatenate([[0, 0], b[:-2]])
    c = np.stack([b ^ d1 ^ d2, b ^ d2], axis=1).ravel().astype(np.uint8)
    return c[VOLGORDE] ^ SCRAMBLER


def lees_header_bits(zacht):
    """660 zachte waarden (positief = 1) -> 41 bytes, via Viterbi."""
    c = np.zeros(660)
    c[VOLGORDE] = zacht * (1 - 2.0 * SCRAMBLER)
    c = c.reshape(-1, 2)
    kosten = [0.0, -1e9, -1e9, -1e9]             # toestand = d1 + 2*d2
    paden = []
    for a, b in c.tolist():
        nieuw, van = [-1e18] * 4, [0] * 4
        for s in range(4):
            d1, d2 = s & 1, s >> 1
            for d in (0, 1):
                w = kosten[s] + (a if d ^ d1 ^ d2 else -a) + (b if d ^ d2 else -b)
                n = d | d1 << 1
                if w > nieuw[n]:
                    nieuw[n], van[n] = w, s
        kosten = nieuw
        paden.append(van)
    s, bits = 0, []
    for van in reversed(paden):
        bits.append(s & 1)
        s = van[s]
    return bytes_van(bits[::-1][:328])


def header_ok(h):
    return len(h) == 41 and crc_x25(h[:39]) == h[39] | h[40] << 8


class Header:
    def __init__(self, h):
        t = lambda a, b: "".join(chr(c & 127) if 32 <= c & 127 < 127 else " " for c in h[a:b])
        net = lambda s: re.sub(r"\s+", " ", s).strip()
        self.vlag = h[0]
        self.rpt2, self.rpt1, self.ur = net(t(3, 11)), net(t(11, 19)), net(t(19, 27))
        self.my, self.achter = net(t(27, 35)), net(t(35, 39))

    @property
    def van(self):
        return self.my + (f"/{self.achter}" if self.achter else "")

    @property
    def via(self):
        w = [r for r in (self.rpt1, self.rpt2) if r and r.upper() != "DIRECT"]
        return " → ".join(dict.fromkeys(w)) or "rechtstreeks"

    @property
    def uitleg(self):
        ur = self.ur.upper()
        if ur == "CQCQCQ":
            t = "Algemene oproep (CQ)"
        elif ur.startswith("/"):
            t = f"Oproep naar repeater {ur[1:]}"
        elif ur in ("U", "E", "I") or ur.endswith(("L", "U")) and len(self.ur) >= 7:
            t = f"Opdracht aan de repeater: {self.ur}"
        else:
            t = f"Oproep aan {self.ur or 'onbekend'}"
        return t + (", noodoproep!" if self.vlag & 8 else "")


# --------------------------------------------------------------------------- uitzending

class Melding:
    """Een regel in de lijst."""

    def __init__(self, uitz, soort, tekst, plek=None):
        h = uitz.header
        self.tijd, self.soort, self.tekst = datetime.now(), soort, tekst
        self.van = h.van if h else "?"
        self.naar, self.via = (h.ur, h.via) if h else ("", "")
        self.lat, self.lon = plek or (None, None)

    @property
    def regel(self):
        return f"{self.van} > {self.naar or '?'} via {self.via or '?'}  [{self.soort}] {self.tekst}"


def _nmea(regel):
    """$GPGGA / $GPRMC met kloppend controlegetal -> (lat, lon)"""
    m = re.fullmatch(r"\$([^*]+)\*([0-9A-Fa-f]{2})", regel)
    if not m:
        return None
    som = 0
    for c in m[1]:
        som ^= ord(c)
    v = m[1].split(",")
    i = {"GGA": 2, "RMC": 3}.get(v[0][2:])
    if som != int(m[2], 16) or not i or len(v) < i + 4:
        return None
    try:
        g = lambda s, n: int(s[:n]) + float(s[n:]) / 60
        return (g(v[i], 2) * (-1 if v[i + 1] == "S" else 1), g(v[i + 2], 3) * (-1 if v[i + 3] == "W" else 1))
    except ValueError:
        return None


class Uitzending:
    def __init__(self, meld, header=None):
        self.meld, self.header = meld, None
        self.duur = 0.0
        self.tekst = [{} for _ in range(4)]      # stuk tekst -> (aantal keer, beste kwaliteit)
        self.gemeld, self.gps, self.hblok = set(), b"", []
        if header:
            self.zet_header(header)

    def zet_header(self, h):
        if not self.header:
            self.header = Header(h)
            self.meld(Melding(self, "Oproep", self.header.uitleg))

    def blok(self, b, kwaliteit=0.0):
        """6 bytes langzame data; het eerste byte zegt wat erin zit."""
        soort, n = b[0] >> 4, b[0] & 15
        if soort == 4 and n < 4:
            t = bytes(c & 127 for c in b[1:])
            k, q = self.tekst[n].get(t, (0, 0.0))
            self.tekst[n][t] = k + 1, max(q, kwaliteit)
            self._bericht(2)
        elif soort == 5:
            self.hblok = (self.hblok + [b[1:]])[-9:]
            h = b"".join(self.hblok)[:41]
            if header_ok(h):
                self.zet_header(h)
        elif soort == 3 and 1 <= n <= 5:
            self.gps = (self.gps + b[1:1 + n])[-600:]
            while m := re.search(rb"[\r\n]", self.gps):
                r, self.gps = self.gps[:m.start()], self.gps[m.end():]
                self._gpsregel(r)

    def _bericht(self, keer):
        beste = [max(c.items(), key=lambda i: i[1]) if c else (b"", (0, 0.0)) for c in self.tekst]
        if min(k for _, (k, _) in beste) < keer:
            return
        t = re.sub(r"\s+", " ", "".join(chr(c) if 32 <= c < 127 else " "
                                        for c in b"".join(b for b, _ in beste))).strip()
        if t and ("Bericht", t) not in self.gemeld:
            self.gemeld.add(("Bericht", t))
            self.meld(Melding(self, "Bericht", t))

    def _gpsregel(self, r):
        r = r.strip(b"\0 ")
        if m := re.search(rb"\$\$CRC([0-9A-Fa-f]{4}),([A-Za-z0-9 -]{3,9})>([A-Za-z0-9-]+)[^:]*:(.+)", r):
            if crc_x25(r[m.start(2):] + b"\r") != int(m[1], 16):
                return
            _, tekst, plek = lees_aprs(m[3].decode(), m[4])
            tekst = f"{m[2].decode().strip()}: {tekst}"
        elif b"$GP" in r or b"$GN" in r:
            plek = _nmea(r[r.rindex(b"$"):].decode("latin-1"))
            if not plek:
                return
            tekst = f"{plek[0]:.4f}, {plek[1]:.4f} (gps)".replace(".", ",")
        else:
            return
        if ("Positie", tekst) not in self.gemeld:
            self.gemeld.add(("Positie", tekst))
            self.meld(Melding(self, "Positie", tekst, plek))

    def sluit(self):
        self._bericht(1)
        self.meld(Melding(self, "Einde", f"{self.duur:.1f} s".replace(".", ",")
                          + ("" if self.header else ", roepnaam niet ontvangen")))


# --------------------------------------------------------------------------- demodulator

class DStarDecoder:
    """Streaming decoder; roept `melding(Melding)` aan."""

    def __init__(self, fs, melding):
        self.melding = melding
        self.dec = max(1, round(fs / 24000))
        self.fs, self.fd = float(fs), fs / self.dec
        self.T = self.fd / BAUD
        t = np.arange(-60, 61) / self.fd
        lp = lambda f: 2 * f / self.fd * np.sinc(2 * f * t) * np.hamming(121)
        self.band = lp(3800) - lp(250)           # voor het zoeken naar syncwoorden
        # tweede versie met de hoge tonen opgehaald, voor ontvangers met de-emphasis
        n = 512
        f = np.fft.fftfreq(n, 1 / self.fd)
        H = np.fft.fft(np.concatenate([self.band, np.zeros(n - 121)])) * (1 + 1j * f / 400) / 4
        self.op = np.real(np.fft.ifft(H))[:121] * np.hamming(121) ** 0.2
        m = int(fs * 0.0015) | 1
        k = np.arange(m) - m // 2
        self.fir = np.sinc(2 * 5000 / fs * k) * np.hamming(m)
        self.fir /= self.fir.sum()
        self.staart, self.fase = np.zeros(m - 1), 0
        # sjablonen gaan door hetzelfde filter als het geluid
        self.sj = {k: self._sjabloon(b) for k, b in
                   (("kop", FRAMESYNC), ("data", DATASYNC), ("einde", EINDE))}
        self.x = np.zeros(0)                     # geluid; f[v] = de gefilterde versies
        self.f = [np.zeros(0), np.zeros(0)]
        self.x0 = 0                              # absoluut nummer van x[0]
        self.gezocht = 0
        self.koppen, self.syncs = [], []         # (plaats, polariteit, gelijkenis)
        self.vorige_kop = (-1e9, 0.0)
        self.uitz = None
        self.niveau_db = -120.0

    # -- invoer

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
        oud = len(self.x)
        self.x = np.concatenate([self.x, z])
        # f loopt 60 monsters achter zodat er geen vertraging in zit
        lang = np.concatenate([np.zeros(max(0, 120 - oud)), self.x[max(0, oud - 120):]])
        for v, h in enumerate((self.band, self.op)):
            nieuw = np.convolve(lang, h, "valid")
            if not oud:
                nieuw = nieuw[60:]
            self.f[v] = np.concatenate([self.f[v], nieuw])
        self._zoek()
        self._werk()
        self._knip()

    def _knip(self):
        nodig = self.x0 + len(self.x) - int(2.6 * SUPER * self.T)
        if self.uitz:
            nodig = min(nodig, int(self.volgende - 40 * self.T))
        weg = nodig - self.x0
        if weg > self.fd:
            self.x, self.f = self.x[weg:], [f[weg:] for f in self.f]
            self.x0 += weg

    # -- syncwoorden zoeken

    def _sjabloon(self, bits):
        n = int(len(bits) * self.T)
        k = np.minimum((np.arange(n) / self.T).astype(int), len(bits) - 1)
        s = np.convolve(np.concatenate([np.zeros(60), bits[k] * 2.0 - 1, np.zeros(60)]), self.band, "same")[60:-60]
        s = s - s.mean()
        return s / np.linalg.norm(s)

    def _gelijkenis(self, naam, a, b):
        """genormeerde correlatie voor beginposities a..b (absoluut), de beste van beide versies"""
        s = self.sj[naam]
        a, b = max(int(a), self.x0), min(int(b), self.x0 + len(self.f[0]) - len(s))
        if b <= a:
            return a, np.zeros(0)
        uit = np.zeros(b - a)
        for f in self.f:
            g = f[a - self.x0:b - self.x0 + len(s) - 1]
            c = np.concatenate([[0.0], np.cumsum(g)])
            c2 = np.concatenate([[0.0], np.cumsum(g * g)])
            n = len(s)
            var = c2[n:] - c2[:-n] - (c[n:] - c[:-n]) ** 2 / n
            r = np.correlate(g, s, "valid") / np.sqrt(np.maximum(var, 1e-12))
            uit = np.where(np.abs(r) > np.abs(uit), r, uit)
        return a, uit

    def _top(self, naam, midden, marge):
        """beste plek van een syncwoord rond `midden` -> (plaats, gelijkenis)"""
        a, r = self._gelijkenis(naam, midden - marge, midden + marge + 1)
        if not len(r):
            return midden, 0.0
        i = int(np.argmax(np.abs(r)))
        return a + self._fijn(r, i), float(r[i])

    @staticmethod
    def _fijn(r, i):
        if 0 < i < len(r) - 1:
            a, b, c = np.abs(r[i - 1:i + 2])
            d = a - 2 * b + c
            if d < 0:
                return i + 0.5 * (a - c) / d
        return float(i)

    def _zoek(self):
        tot = self.x0 + len(self.f[0]) - len(self.sj["einde"])
        if tot - self.gezocht < 200:
            return
        for naam, lijst, grens in (("kop", self.koppen, 0.7), ("data", self.syncs, 0.72)):
            a, r = self._gelijkenis(naam, self.gezocht - 2, tot)
            m = np.abs(r)
            if len(m) < 3:
                continue
            i = np.flatnonzero((m[1:-1] > grens) & (m[1:-1] >= m[:-2]) & (m[1:-1] > m[2:])) + 1
            lijst += [(a + self._fijn(r, int(j)), float(np.sign(r[j])), float(m[j])) for j in i]
        self.gezocht = tot

    # -- uitzendingen volgen

    def _werk(self):
        eind = self.x0 + len(self.f[0])
        T = self.T
        while self.koppen and self.koppen[0][0] + (39 + 660 + 100 + RAND) * T < eind:
            t, pool, r = self.koppen.pop(0)
            # de aanloop 1010... lijkt op een verschoven syncwoord: alleen de beste plek telt
            if any(k[0] - t < 40 * T and k[2] > r for k in self.koppen) or t - self.vorige_kop[0] < 40 * T \
                    and self.vorige_kop[1] > r:
                continue
            self.vorige_kop = (t, r)
            if self.uitz and t < self.gestart:   # hoort bij een al gelezen kop
                continue
            h = self._lees_kop(t, pool)
            if h:
                if self.uitz:
                    self._klaar()
                self._begin(t + (39 + 660 + 72) * T, pool, Uitzending(self.melding, h))
                self.gestart = t + 300 * T
        if not self.uitz:
            self._late_start()
        while self.uitz and self.volgende + (SUPER + 24 + RAND + 8) * T < eind:
            self._superframe()
        grens = eind - 2.4 * SUPER * T
        self.syncs = [s for s in self.syncs if s[0] > grens]

    def _late_start(self):
        """Kop gemist: twee datasyncs precies 420 ms na elkaar."""
        for i, (t, p, _) in enumerate(self.syncs):
            for t2, p2, _ in self.syncs[i + 1:]:
                if p == p2 and abs(t2 - t - SUPER * self.T) < 1.5 * self.T:
                    self._begin(t, p, Uitzending(self.melding))
                    self.gestart = t
                    return

    def _begin(self, t, pool, uitz):
        self.uitz, self.volgende, self.pool = uitz, t, pool
        self.T_echt, self.gemist, self.kanaal = self.T, 0, None

    def _klaar(self):
        u, self.uitz = self.uitz, None
        self.syncs = [s for s in self.syncs if s[0] > self.volgende]
        u.sluit()

    def _lees_kop(self, t, pool):
        n = 39 + 660 + 96
        vast = np.full(n, np.nan)
        vast[:39] = FRAMESYNC
        vast[39 + 660 + 72:] = DATASYNC
        for v in (0, 1):
            zacht, _, _ = self._beslis(t, self.T, n, pool, vast, v)
            for _ in range(2):
                h = lees_header_bits(zacht[39:699])
                if header_ok(h):
                    return h
                # de foutcorrectie weet meer dan de losse bits: daarmee het filter opnieuw meten
                zeker = vast.copy()
                zeker[39:699] = codeer_header(h)
                _, kanaal, _ = self._beslis(t, self.T, n, pool, zeker, v, keer=1)
                zacht, _, _ = self._beslis(t, self.T, n, pool, vast, v, kanaal=kanaal)
        return None

    def _superframe(self):
        t, T = self.volgende, self.T_echt
        verwacht = t + SUPER * T
        plek, r = self._top("data", verwacht, 1.5 * T + 2)
        n, einde = SUPER, False
        if r * self.pool > 0.6:
            T += (plek - t - SUPER * T) / SUPER
            self.gemist, volgende = 0, plek
            self.T_echt += 0.5 * (T - self.T_echt)
        else:
            volgende = verwacht
            scores = [self._top("einde", t + (24 + 96 * j) * T, 2)[1] * self.pool for j in range(21)]
            j = int(np.argmax(scores))
            if scores[j] > 0.6:
                n, einde = 24 + 96 * j, True
            else:
                self.gemist += 1
        goed = False
        if n >= 24 + 96:
            vast = np.full(n, np.nan)
            vast[:24] = DATASYNC
            pogingen = [(v, k) for v in (0, 1) for k in ([None] if self.kanaal is None or n < SUPER else [])]
            if self.kanaal is not None:
                pogingen.append(self.kanaal)
            uitslag = [(v, *self._beslis(t, T, n, self.pool, vast, v, kanaal=k)) for v, k in pogingen]
            # beste = duidelijkste bits: alle zachte waarden ongeveer even groot
            versie, zacht, kanaal, kwaliteit = max(
                uitslag, key=lambda u: np.abs(u[1]).mean() ** 2 / (u[1] ** 2).mean())
            self.kwaliteit = kwaliteit
            goed = kwaliteit > 0.75
            if goed:
                if self.kanaal is None:     # nog eens, nu vanaf het begin met het gemeten kanaal
                    zacht, kanaal, _ = self._beslis(t, T, n, self.pool, vast, versie, kanaal=kanaal)
                self.kanaal = versie, kanaal
                bits = (zacht > 0).astype(np.uint8)
                stuk = [bytes(a ^ b for a, b in zip(bytes_van(bits[p + 72:p + 96]), TREKKEN))
                        for p in range(24, n - 95, 96)][:20]
                for i in range(0, len(stuk) - 1, 2):
                    self.uitz.blok(stuk[i] + stuk[i + 1], kwaliteit)
        if goed or einde or not self.gemist:
            self.uitz.duur += n / BAUD
        self.volgende = volgende
        if einde or self.gemist >= 3 or self.gemist and not goed:
            if einde:
                self.volgende = t + n * T
            self._klaar()

    # -- bits beslissen

    def _beslis(self, t, T, n, pool, vast, versie, kanaal=None, keer=8):
        """Zachte bits voor n bits vanaf t. Schat uit de voorlopige bits hoe het filter elke bit
        uitsmeert, trekt die smeer af en beslist opnieuw, tot er niets meer verandert.
        -> (zacht, kanaal, deel van het signaal dat het model verklaart)"""
        R = RAND
        plaats = t + (np.arange(-R, n + R)[:, None] + np.array([0.125, 0.375, 0.625, 0.875])) * T - self.x0
        as_ = np.arange(len(self.f[0]))
        r = np.interp(plaats, as_, self.f[versie]) * pool
        r -= r.mean(axis=0)
        r /= r.std() + 1e-12
        zacht = r[:, 1:3].sum(axis=1)
        zacht = zacht - np.median(zacht)
        N = n + 2 * R
        bekend = np.full(N, np.nan)
        bekend[R:R + n] = vast
        weet = ~np.isnan(bekend)
        waarde = np.where(weet, bekend, 0) * 2 - 1
        b = np.where(weet, waarde, np.where(zacht > 0, 1.0, -1.0))
        nul = np.zeros(R)
        h = kanaal
        for i in range(keer):
            bb = np.concatenate([nul, b, nul])
            B = np.lib.stride_tricks.sliding_window_view(bb, 2 * R + 1)[:, ::-1]   # B[k, l] = b[k + R - l]
            if h is None or i:
                M = B[R:-R]                       # randen doen niet mee aan de meting
                G, rh = M.T @ M, M.T @ r[R:-R]
                lam = 60.0 if kanaal is not None else 3.0
                G = G + lam * np.eye(2 * R + 1)
                if kanaal is not None:
                    rh = rh + lam * kanaal
                h = np.linalg.solve(G, rh)
            if 0 < i < keer - 1:                 # twijfelachtige bits tellen minder mee
                bz = np.where(weet, waarde, np.tanh(3 * zacht / (h ** 2).sum()))
                B = np.lib.stride_tricks.sliding_window_view(np.concatenate([nul, bz, nul]), 2 * R + 1)[:, ::-1]
            else:
                bz = b
            e = r - B @ h
            zacht = bz * (h ** 2).sum()
            for p in range(4):
                zacht = zacht + np.correlate(np.concatenate([nul, e[:, p], nul]), h[:, p], "valid")
            nieuw = np.where(weet, waarde, np.where(zacht > 0, 1.0, -1.0))
            klaar = i and np.array_equal(nieuw, b)
            b = nieuw
            if klaar:
                break
        m = slice(R, N - R)
        return zacht[m], h, 1 - float((e[m] ** 2).sum() / ((r[m] ** 2).sum() + 1e-12))

    def sluit(self):
        self.verwerk(np.zeros(int(self.fs * 0.9)))
        if self.uitz:
            self._klaar()


# --------------------------------------------------------------------------- logboek en venster

def schrijf_log(m, map_=UITVOERMAP):
    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    pad = map_ / f"dstar_{m.tijd:%Y-%m-%d}.txt"
    with open(pad, "a", encoding="utf-8") as f:
        f.write(f"{m.tijd:%H:%M:%S}  {m.regel}\n")
    return pad


class DStarVenster(Venster):
    TITEL = "D-STAR-decoder (roepnamen, tekst en positie)"
    KOLOMMEN = (("tijd", "Tijd", 80), ("van", "Van", 120), ("naar", "Naar", 90), ("via", "Via", 180),
                ("soort", "Soort", 80), ("inhoud", "Inhoud", 420))
    DECODER = DStarDecoder
    WAT = "meldingen"
    bewaar = staticmethod(schrijf_log)

    @staticmethod
    def rij(m):
        return f"{m.tijd:%H:%M:%S}", m.van, m.naar, m.via, m.soort, m.tekst


def decodeer_wav(pad, uitmap=UITVOERMAP):
    fs, x = lees_wav(pad)
    uit = []
    d = DStarDecoder(fs, uit.append)
    d.verwerk(x)
    d.sluit()
    for m in uit:
        schrijf_log(m, uitmap)
        print(m.regel)
    return uit


def main():
    ap = argparse.ArgumentParser(description="D-STAR-decoder (roepnamen, tekst en positie)")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor het logbestand")
    a = ap.parse_args()
    if a.wav:
        print(f"{len(decodeer_wav(a.wav, a.map))} meldingen")
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    DStarVenster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

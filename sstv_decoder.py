#!/usr/bin/env python3
"""SSTV-decoder voor Windows: luistert mee met de systeemaudio (bijv. een WebSDR in de browser).

    python sstv_decoder.py                      venster
    python sstv_decoder.py --lijst              audioapparaten tonen
    python sstv_decoder.py --wav opname.wav     WAV-bestand decoderen zonder venster
    python sstv_decoder.py --wav x.wav --mode "Martin M1"   als de VIS-code ontbreekt

Nodig: numpy, Pillow en (voor live-opname) PyAudioWPatch.
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

UITVOERMAP = Path(__file__).resolve().parent / "ontvangen"
F_SYNC, F_ZWART, F_WIT, F_LEADER = 1200.0, 1500.0, 2300.0, 1900.0
F_MIDDEN = 1700.0            # hierheen wordt het signaal naar 0 Hz gemengd


# --------------------------------------------------------------------------- modes

@dataclass(frozen=True)
class Mode:
    naam: str
    vis: int
    breedte: int
    hoogte: int
    soort: str               # "rgb", "robot36" of "pd"
    lijn_ms: float           # duur van een lijn (bij PD: twee beeldregels)
    sync_ms: float
    sync_begin: float        # begin van de sync binnen de lijn
    kanalen: tuple           # (naam, begin t.o.v. begin sync, duur), in ms

    @property
    def lijnen(self):
        return self.hoogte // 2 if self.soort == "pd" else self.hoogte


def _martin(naam, vis, scan):
    p, s = 0.572, 4.862
    k = tuple((c, s + p + i * (scan + p), scan) for i, c in enumerate("GBR"))
    return Mode(naam, vis, 320, 256, "rgb", s + 4 * p + 3 * scan, s, 0.0, k)


def _scottie(naam, vis, scan):
    p, s = 1.5, 9.0
    sync = 2 * p + 2 * scan          # de sync staat halverwege de lijn, voor rood
    k = (("G", p - sync, scan), ("B", 2 * p + scan - sync, scan), ("R", s + p, scan))
    return Mode(naam, vis, 320, 256, "rgb", 3 * p + s + 3 * scan, s, sync, k)


def _pd(naam, vis, b, h, pixel):
    s, p, scan = 20.0, 2.08, b * pixel
    k = tuple((c, s + p + i * scan, scan) for i, c in enumerate(("Y0", "RY", "BY", "Y1")))
    return Mode(naam, vis, b, h, "pd", s + p + 4 * scan, s, 0.0, k)


MODES = {m.naam: m for m in (
    _martin("Martin M1", 44, 146.432),
    _martin("Martin M2", 40, 73.216),
    _scottie("Scottie S1", 60, 138.240),
    _scottie("Scottie S2", 56, 88.064),
    _scottie("Scottie DX", 76, 345.600),
    Mode("Robot 36", 8, 320, 240, "robot36", 150.0, 9.0, 0.0,
         (("Y", 12.0, 88.0), ("C", 106.0, 44.0))),
    _pd("PD90", 99, 320, 256, 0.532),
    _pd("PD120", 95, 640, 496, 0.190),
    _pd("PD160", 98, 512, 400, 0.382),
    _pd("PD180", 96, 640, 496, 0.286),
    _pd("PD240", 97, 640, 496, 0.382),
)}
VIS_MODES = {m.vis: m for m in MODES.values()}


# --------------------------------------------------------------------------- hulpjes

class Buffer:
    """Meegroeiende array met absolute monsternummers."""

    def __init__(self, dtype):
        self.a = np.zeros(1 << 16, dtype)
        self.n = 0
        self.basis = 0

    @property
    def eind(self):
        return self.basis + self.n

    def voeg_toe(self, x):
        if self.n + len(x) > len(self.a):
            nieuw = np.zeros(max(2 * len(self.a), self.n + len(x)), self.a.dtype)
            nieuw[:self.n] = self.a[:self.n]
            self.a = nieuw
        self.a[self.n:self.n + len(x)] = x
        self.n += len(x)

    def knip(self, begin):
        weg = min(int(begin) - self.basis, self.n)
        if weg > 0:
            self.a[:self.n - weg] = self.a[weg:self.n].copy()
            self.n -= weg
            self.basis += weg

    def pak(self, idx):
        """Waarden op absolute indexen; buiten bereik wordt op de rand geklemd."""
        return self.a[np.clip(np.asarray(idx) - self.basis, 0, max(self.n - 1, 0))]


@dataclass
class Segment:
    """Vanaf lijn `k0` begint de sync van lijn k op a + b*k (in monsters)."""
    k0: int
    a: float
    b: float


# --------------------------------------------------------------------------- decoder

class SSTVDecoder:
    """Streaming decoder. `gebeurtenis(soort, **gegevens)` meldt:
    start (mode, afwijking, via), beeld (img, lijn, totaal), klaar (img, mode, lijn, ...)."""

    def __init__(self, fs, gebeurtenis=lambda soort, **k: None):
        self.fs = float(fs)
        self.meld = gebeurtenis
        self.dec = max(1, int(round(fs / 12000)))
        self.fd = self.fs / self.dec
        n = int(self.fs * 0.0034) | 1
        t = np.arange(n) - n // 2
        fir = np.sinc(2 * 1100 / self.fs * t) * np.hamming(n)
        self.fir = fir / fir.sum()
        self.staart = np.zeros(n - 1, complex)
        self.n_in = 0
        self.dec_fase = 0
        self.vorige_z = 0j
        self.som = 0j
        self.z = Buffer(np.complex64)
        self.cum = Buffer(np.complex128)     # lopende som van z[n]*conj(z[n-1])
        self.vis_t = 0
        self.vis_beste = None
        self.mode = None
        self.wacht = None                    # (mode, begin) bij handmatige start
        self.niveau_db = -120.0

    def ms(self, x):
        return x * self.fd / 1000.0

    # -- invoer ---------------------------------------------------------------

    def verwerk(self, x):
        x = np.asarray(x, dtype=np.float64)
        stap = max(1, int(self.fs * 0.2))
        for i in range(0, len(x), stap):
            self._blok(x[i:i + stap])

    def _blok(self, x):
        rms = np.sqrt(np.mean(x * x)) if len(x) else 0.0
        self.niveau_db = 20 * np.log10(max(rms, 1e-6))
        n = np.arange(self.n_in, self.n_in + len(x), dtype=np.float64)
        self.n_in += len(x)
        meng = x * np.exp(-2j * np.pi * np.mod(n * (F_MIDDEN / self.fs), 1.0))
        geheel = np.concatenate([self.staart, meng])
        self.staart = geheel[len(geheel) - len(self.staart):]
        y = np.convolve(geheel, self.fir, "valid")
        z = y[self.dec_fase::self.dec]
        self.dec_fase = (self.dec_fase - len(y)) % self.dec
        if not len(z):
            return
        p = z * np.conj(np.concatenate([[self.vorige_z], z[:-1]]))
        self.vorige_z = z[-1]
        c = self.som + np.cumsum(p)
        self.som = c[-1]
        self.z.voeg_toe(z)
        self.cum.voeg_toe(c)

        self._zoek_vis()
        if self.wacht:
            self._zoek_fase()
        if self.mode:
            self._volg_beeld()
        elif not self.wacht:
            self._knip(self.z.eind - self.fd * 2)

    def _knip(self, begin):
        self.z.knip(begin)
        self.cum.knip(begin)

    # -- VIS-code -------------------------------------------------------------

    def _zoek_vis(self):
        """Zoekt 1900 Hz-leader gevolgd door startbit, 7 databits, pariteit en stopbit.
        De gemeten toonhoogte van de leader geeft meteen de afstemfout."""
        fd, hop = self.fd, max(1, int(self.fd * 0.005))
        nl, marge, nb = int(fd * 0.24), int(fd * 0.005), int(fd * 0.030)
        self.vis_t = max(self.vis_t, self.z.basis + nl + marge)
        ts = np.arange(self.vis_t, self.z.eind - int(fd * 0.300) - hop, hop)
        if len(ts):
            self.vis_t = int(ts[-1]) + hop
            w = self.z.pak(ts[:, None] - nl - marge + np.arange(nl))
            nfft = 1 << int(np.ceil(np.log2(nl * 1.4)))
            fr = np.fft.fftfreq(nfft, 1 / fd)
            band = np.flatnonzero(np.abs(fr - (F_LEADER - F_MIDDEN)) < 260)
            band = band[np.argsort(fr[band])]
            sp = np.abs(np.fft.fft(w, nfft, axis=1)[:, band]) ** 2
            top = np.argmax(sp, axis=1)
            deel = sp.max(axis=1) / (nl * (np.abs(w) ** 2).sum(axis=1) + 1e-20)
            for i in np.flatnonzero(deel > 0.18):
                j = int(top[i])
                f = fr[band[j]]
                if 0 < j < len(band) - 1:
                    l, m, r = np.sqrt(sp[i, j - 1:j + 2])
                    f += 0.5 * (l - r) / (l - 2 * m + r - 1e-20) * fd / nfft
                afw = f + F_MIDDEN - F_LEADER
                self._test_vis(int(ts[i]), afw, nb)
                self._test_vis(int(ts[i]) + hop // 2, afw, nb)
        if self.vis_beste and self.vis_t > self.vis_beste[1] + fd * 0.03:
            _, t, afw, mode = self.vis_beste
            self.vis_beste = None
            self.vis_t = int(t + fd * 0.30)
            self._begin(mode, t + fd * 0.300 + self.ms(mode.sync_begin), afw, "VIS-code")

    def _test_vis(self, t, afw, nb):
        n = np.arange(nb)
        blok = self.z.pak(t + (np.arange(10)[:, None] * self.fd * 0.030).astype(int) + n)
        tonen = np.exp(-2j * np.pi * np.outer(n, np.array([1100, 1200, 1300]) + afw - F_MIDDEN)
                       / self.fd)
        e = np.abs(blok @ tonen) ** 2 / (nb * (np.abs(blok) ** 2).sum(axis=1)[:, None] + 1e-20)
        if e[0].argmax() != 1 or e[9].argmax() != 1:
            return
        bits = e[1:9, 0] > e[1:9, 2]
        if bits.sum() % 2:
            return
        mode = VIS_MODES.get(int(sum(1 << i for i in range(7) if bits[i])))
        score = (e[0, 1] + e[9, 1] + np.maximum(e[1:9, 0], e[1:9, 2]).sum()) / 10
        if mode and score > 0.25 and (not self.vis_beste or score > self.vis_beste[0]):
            self.vis_beste = (score, t, afw, mode)

    # -- handmatige start -----------------------------------------------------

    def forceer(self, modenaam):
        """Begin nu met deze mode; lijnfase en afstemfout worden uit de syncs gehaald."""
        self.rond_af()
        self.wacht = (MODES[modenaam], self.z.eind)

    def _zoek_fase(self):
        mode, begin = self.wacht
        T, ns = self.ms(mode.lijn_ms), int(self.ms(mode.sync_ms))
        rijen = max(6, int(np.ceil(1500 / mode.lijn_ms)))
        if self.z.eind < begin + rijen * T + ns:
            return
        idx = begin + (np.arange(rijen)[:, None] * T).astype(int) + np.arange(int(T) + ns)
        z = self.z.pak(idx)
        e = np.cumsum(np.abs(z) ** 2, axis=1)
        e = e[:, ns:] - e[:, :-ns]
        n = np.arange(z.shape[1])
        beste = (-1.0, 0, 0.0)
        for afw in np.arange(-200, 201, 20.0):
            c = np.cumsum(z * np.exp(-2j * np.pi * n * (F_SYNC + afw - F_MIDDEN) / self.fd), axis=1)
            s = np.abs(c[:, ns:] - c[:, :-ns]) ** 2 / (ns * e + 1e-20)
            # in bijna elke lijn moet de sync er zijn, anders loopt er nog geen beeld
            s = s.mean(axis=0) * ((s > 0.3).mean(axis=0) > 0.8)
            j = int(s.argmax())
            if s[j] > beste[0]:
                beste = (s[j], j, afw)
        score, j, afw = beste
        if score < 0.30:                     # nog geen regelmatige sync: schuif op
            self.wacht = (mode, int(begin + 2 * T))
            self._knip(self.wacht[1] - self.fd)
            return
        self.wacht = None
        sync = begin + j
        if sync - self.ms(mode.sync_begin) < self.z.basis:
            sync += T
        self._begin(mode, sync, afw, "handmatig")
        self.afw_uit_sync = True

    # -- beeld volgen ---------------------------------------------------------

    def _begin(self, mode, sync0, afw, via):
        self.rond_af()
        self.wacht = None
        self.mode, self.afw, self.via = mode, float(afw), via
        self.afw_uit_sync = False
        self.seg = [Segment(0, float(sync0), self.ms(mode.lijn_ms))]
        self.fijn = []                       # segmenten na correctie van kleine sprongen
        self.lijn = 0
        self.volgende_fit = 4
        self.venster = 0.35                  # ms waarover een pixel wordt gemiddeld
        self.img = np.zeros((mode.hoogte, mode.breedte, 3), np.uint8)
        self.begintijd = datetime.now()
        self._knip(sync0 - self.ms(mode.sync_begin) - self.fd)
        self.meld("start", mode=mode.naam, afwijking=self.afw, via=via)

    def _pos(self, k):
        k = np.asarray(k)
        uit = np.zeros(k.shape)
        for s in self.fijn or self.seg:
            uit = np.where(k >= s.k0, s.a + s.b * k, uit)
        return uit

    def _volg_beeld(self):
        m = self.mode
        rest = self.ms(m.lijn_ms - m.sync_begin) + self.ms(3)
        oud = self.lijn
        while self.lijn < m.lijnen and self._pos(self.lijn) + rest <= self.z.eind:
            self.lijn += 1
            if self.lijn >= self.volgende_fit:
                self.volgende_fit = self.lijn + 8
                self._lijn_uit()
                self._kleine_sprongen()
                oud = 0
        if self.lijn == oud:
            return
        self._teken(max(0, oud - 2), self.lijn)
        self.meld("beeld", img=self.img, lijn=self.lijn, totaal=m.lijnen)
        if self.lijn >= m.lijnen or self._signaal_weg():
            self.rond_af()

    def _sync_score(self, pos, rel):
        """Per lijn en verschuiving: welk deel van het vermogen in een sync-lang venster
        is een zuivere toon op de (gecorrigeerde) syncfrequentie? 0..1"""
        ns = int(self.ms(self.mode.sync_ms))
        r0, r1 = int(np.min(rel)), int(np.max(rel))
        n = np.arange(r1 - r0 + ns + 1)
        z = self.z.pak(np.floor(pos).astype(int)[:, None] + r0 + n)
        c = np.cumsum(z * np.exp(-2j * np.pi * n * (F_SYNC + self.afw - F_MIDDEN) / self.fd), axis=1)
        e = np.cumsum(np.abs(z) ** 2, axis=1)
        i = np.asarray(rel) - r0
        # de ondergrens voorkomt delen door afrondfouten in (bijna) stille stukken
        grens = 1e-9 * e[:, -1:] + 1e-20
        return np.abs(c[:, i + ns] - c[:, i]) ** 2 / (ns * np.maximum(e[:, i + ns] - e[:, i], grens))

    def _lijn_uit(self):
        """Past begin en lijnduur aan op de gemeten syncs (scheefstand)."""
        self._zoek_sprong()
        s = self.seg[-1]
        ks = np.arange(s.k0, self.lijn)
        if len(ks) < 4:
            return
        stap = 3
        w = int(self.ms(15 if s.k0 == 0 and self.lijn < 16 else 6)) // stap * stap
        rel = np.arange(-w, w + 1, stap)
        M = self._sync_score(s.a + s.b * ks, rel)
        # grof: probeer combinaties van begin en verloop
        t = (ks - ks[0]) / max(1, ks[-1] - ks[0])
        max_verloop = min(w, max(3, int(0.0015 * s.b * len(ks))))
        beste = (M[:, len(rel) // 2].sum() * 1.02 + 1e-9, 0.0, 0.0)
        for d in np.arange(-max_verloop, max_verloop + 1, stap):
            j = np.arange(len(rel))[None, :] + np.rint(t * d / stap).astype(int)[:, None]
            goed = (j >= 0) & (j < len(rel))
            tot = np.where(goed, np.take_along_axis(M, np.clip(j, 0, len(rel) - 1), 1), 0).sum(axis=0)
            i = int(tot.argmax())
            if tot[i] > beste[0]:
                beste = (tot[i], float(rel[i]), float(d))
        _, begin, verloop = beste
        pos = s.a + s.b * ks + begin + verloop * t
        # fijn: kleinste kwadraten op de pieken vlak bij die lijn
        r = int(self.ms(1.5))
        rel = np.arange(-r, r + 1)
        F = self._sync_score(pos, rel)
        piek = np.floor(pos) + rel[F.argmax(axis=1)]
        gew = np.where(F.max(axis=1) > 0.35, F.max(axis=1) ** 2, 0)
        a, b = s.a + begin - verloop * ks[0] / max(1, ks[-1] - ks[0]), s.b
        b += verloop / max(1, ks[-1] - ks[0])
        for _ in range(3):
            if (gew > 0).sum() < 4:
                break
            if (gew > 0).sum() >= 12:
                b, a = np.polyfit(ks, piek, 1, w=np.sqrt(gew))
            else:
                a = np.average(piek - b * ks, weights=gew)
            rest = np.abs(piek - a - b * ks)
            gew = np.where(rest > max(self.ms(0.4), 2.5 * np.median(rest[gew > 0])), 0, gew)
        # hoe meer ruis (af te lezen aan de syncs), hoe langer middelen per pixel
        zuiver = float(np.clip(np.median(F.max(axis=1)), 0.2, 0.999))
        self.venster = float(np.clip(0.3 + 2.5 * (1 - zuiver) / zuiver, 0.35, 1.2))
        nominaal = self.ms(self.mode.lijn_ms)
        if abs(b / nominaal - 1) < 0.003:
            s.a, s.b = float(a), float(b)
        if self.afw_uit_sync:
            self._meet_afwijking()

    def _zoek_sprong(self):
        """Hapert de WebSDR-stream, dan verspringt de lijnfase; begin dan een nieuw segment."""
        s, n = self.seg[-1], 6
        if self.lijn - s.k0 < n + 2:
            return
        half = int(s.b / 2)
        ks = np.arange(self.lijn - n - 1, self.lijn - 1)
        rel = np.arange(-half, half, 4)
        S = self._sync_score(s.a + s.b * ks, rel)
        som = S.mean(axis=0)
        j = int(som.argmax())
        hier = som[np.abs(rel) <= self.ms(1.5)].max()
        if abs(rel[j]) < self.ms(2) or som[j] < 0.35 or som[j] < 1.6 * hier:
            return
        terug = np.arange(max(s.k0 + 1, self.lijn - 20), self.lijn)
        P = self._sync_score(s.a + s.b * terug, np.array([0, rel[j]]))
        # eerste lijn vanaf waar de nieuwe fase samen beter past dan de oude
        winst = np.cumsum((P[:, 1] - P[:, 0])[::-1])[::-1]
        k0 = int(terug[int(winst.argmax())])
        self.seg.append(Segment(k0, s.a + float(rel[j]), s.b))

    def _kleine_sprongen(self):
        """Vangt (ook veel) haperingen op, zoals extra audioblokjes van 128 monsters.

        Zoekt per lijn de sync rond de nominale lijntijden, met dynamisch programmeren: het pad
        volgt een vaste helling (klokfout) en betaalt voor elke sprong. Zonder sprongen blijft
        `seg` gelden; anders komt in `fijn` een segment per sprong, alle met dezelfde lijnduur."""
        self.fijn = []
        if self.lijn < 12:
            return
        ks, stap, T = np.arange(self.lijn), 2, self.ms(self.mode.lijn_ms)
        basis = self.seg[0].a + T * ks
        N = int(round(T / stap))             # toestand = plek binnen de lijn, rondlopend
        rel = np.arange(N) - N // 2
        M = self._sync_score(basis, rel * stap).astype(np.float32)
        graad = np.append(np.arange(-10, 11), 0)
        hell = graad * 0.00015 * T / stap
        hell[-1] = (self.seg[-1].b - T) / stap       # de helling die _lijn_uit al vond
        schuif = np.diff(np.rint(hell[:, None] * ks), axis=1, prepend=0).astype(int)
        blok = round(self.ms(128 / 48) / stap)
        # (verschuiving, prijs): een of twee audioblokjes te laat is de gewone hapering
        soorten = ((0, 0.0), (1, 0.15), (-1, 0.15), (blok, 0.35), (2 * blok, 0.6))
        tot = M[0] - 0.5 * (np.abs(rel) * stap > self.ms(15)) - 0.001 * np.abs(graad)[:, None]
        tot = tot.astype(np.float32)
        rand = 2 * blok + 2 + int(np.abs(schuif).max())
        vorig = np.zeros((len(ks), len(hell), N), np.int16)
        soort = np.zeros(vorig.shape, np.int8)
        for k in ks[1:]:
            ruim = np.concatenate([tot[:, -rand:], tot, tot[:, :rand]], axis=1)
            for h, d in enumerate(schuif[:, k]):
                top = int(tot[h].argmax())
                beste, wat = np.full(N, tot[h, top] - 0.7, np.float32), np.full(N, -1, np.int8)
                for n, (extra, prijs) in enumerate(soorten):
                    b0 = rand - d - extra
                    kand = ruim[h, b0:b0 + N] - prijs
                    beter = kand >= beste if n == 0 else kand > beste
                    np.copyto(beste, kand, where=beter)
                    wat[beter] = n
                soort[k, h], vorig[k, h] = wat, top
                ruim[h, rand:rand + N] = beste + M[k]
            tot = ruim[:, rand:rand + N].copy()
        h, j = np.unravel_index(int(tot.argmax()), tot.shape)
        pad, nieuw = np.zeros(len(ks), int), np.zeros(len(ks), bool)
        for k in ks[::-1]:
            pad[k], n = j, int(soort[k, h, j])
            if k:
                nieuw[k] = n < 0 or n > 2
                j = int(vorig[k, h, j]) if n < 0 else (j - schuif[h, k] - soorten[n][0]) % N
        if not nieuw.any():
            return
        delta = np.diff(pad) - schuif[h, 1:]
        delta = (delta + N // 2) % N - N // 2 + schuif[h, 1:]
        pos = basis + stap * (rel[pad[0]] + np.concatenate([[0], np.cumsum(delta)]))
        # fijn: kleinste kwadraten met een gezamenlijke lijnduur en een eigen begin per stuk
        r = int(self.ms(0.8))
        F = self._sync_score(pos, np.arange(-r, r + 1))
        piek, top = np.floor(pos) - r + F.argmax(axis=1), F.max(axis=1)
        deel = np.cumsum(nieuw)
        gew = np.where(top > 0.35, top ** 2, 0)
        b = T + hell[h] * stap
        for _ in range(3):
            som = np.maximum(np.bincount(deel, gew), 1e-9)
            dk = ks - (np.bincount(deel, gew * ks) / som)[deel]
            dp = piek - (np.bincount(deel, gew * piek) / som)[deel]
            if (gew * dk * dk).sum() > 50:
                b = (gew * dk * dp).sum() / (gew * dk * dk).sum()
            rest = np.abs(dp - b * dk)
            if not (gew > 0).any():
                break
            gew = np.where(rest > max(self.ms(0.4), 2.5 * np.median(rest[gew > 0])), 0, gew)
        for i in range(deel[-1] + 1):
            hier = deel == i
            g = gew[hier] if gew[hier].any() else np.ones(hier.sum())
            q = piek[hier] if gew[hier].any() else pos[hier]
            self.fijn.append(Segment(int(ks[hier][0]), float(np.average(q - b * ks[hier], weights=g)), float(b)))
        zuiver = float(np.clip(np.median(top), 0.2, 0.999))
        self.venster = float(np.clip(0.3 + 2.5 * (1 - zuiver) / zuiver, 0.35, 1.2))

    def _meet_afwijking(self):
        """Afstemfout uit de toonhoogte van alle syncs tot nu toe."""
        ns = int(self.ms(self.mode.sync_ms))
        z = self.z.pak(np.rint(self._pos(np.arange(self.lijn))).astype(int)[:, None] + np.arange(ns))
        sp = (np.abs(np.fft.fft(z * np.hanning(ns), 8192, axis=1)) ** 2).sum(axis=0)
        fr = np.fft.fftfreq(8192, 1 / self.fd) + F_MIDDEN
        sp[np.abs(fr - F_SYNC) > 260] = 0
        self.afw = float(fr[sp.argmax()] - F_SYNC)

    def _signaal_weg(self):
        n = int(np.ceil(15000 / self.mode.lijn_ms))
        if self.lijn < n + 4 or self.lijn % 4:
            return False
        r = int(self.ms(1))
        return self._sync_score(self._pos(np.arange(self.lijn - n, self.lijn)),
                                np.array([-r, 0, r])).max(axis=1).mean() < 0.17

    # -- pixels ---------------------------------------------------------------

    def _freq(self, begin, eind):
        """Gemiddelde frequentie tussen twee tijdstippen, gewogen met het vermogen."""
        def som(t):
            i = np.floor(t).astype(int)
            a = self.cum.pak(i - 1)
            return a + (self.cum.pak(i) - a) * (t - i)
        return np.angle(som(eind) - som(begin)) * self.fd / (2 * np.pi) + F_MIDDEN - self.afw

    def _scan(self, ks, begin, duur, breedte, kleur=False):
        rek = np.array([next(s.b for s in reversed(self.fijn or self.seg) if k >= s.k0) for k in ks])
        rek = (rek / self.ms(self.mode.lijn_ms))[:, None]
        px = duur / breedte
        half = max(px, self.venster * (1.5 if kleur else 1)) / 2
        t = begin + (np.arange(breedte) + 0.5) * px
        links = np.maximum(t - half, begin)
        rechts = np.minimum(t + half, begin + duur)
        pos = self._pos(ks)[:, None]
        f = self._freq(pos + self.ms(links) * rek, pos + self.ms(rechts) * rek)
        return np.clip((f - F_ZWART) / (F_WIT - F_ZWART) * 255, 0, 255)

    def _teken(self, k0, k1):
        m = self.mode
        ks = np.arange(k0, k1)
        if not len(ks):
            return
        v = {c: self._scan(ks, b, d, m.breedte, c in ("C", "RY", "BY")) for c, b, d in m.kanalen}
        if m.soort == "rgb":
            self.img[k0:k1] = np.rint(np.stack([v["R"], v["G"], v["B"]], axis=2))
        elif m.soort == "pd":
            self.img[2 * k0:2 * k1:2] = yuv_naar_rgb(v["Y0"], v["RY"], v["BY"])
            self.img[2 * k0 + 1:2 * k1:2] = yuv_naar_rgb(v["Y1"], v["RY"], v["BY"])
        else:                                # Robot 36: R-Y en B-Y om en om
            is_ry = self._robot_ry()[k0:k1]
            i = np.arange(len(ks))
            ry = np.clip(np.where(is_ry, i, i - 1), 0, len(ks) - 1)
            by = np.where(is_ry, i + 1, i)
            by = np.where(by >= len(ks), np.maximum(by - 2, 0), by)
            eerste = 0 if k0 == 0 else 1     # de eerste rij heeft zijn buurlijn niet
            self.img[k0 + eerste:k1] = yuv_naar_rgb(v["Y"], v["C"][ry], v["C"][by])[eerste:]

    def _robot_ry(self):
        """Welke lijnen dragen R-Y? Blijkt uit de scheidingstoon (1500 = R-Y, 2300 = B-Y),
        per segment beslist door alle lijnen samen."""
        ks = np.arange(self.lijn)
        pos = self._pos(ks)
        hoog = np.clip((self._freq(pos + self.ms(100.7), pos + self.ms(104.0)) - 1900) / 400, -1, 1)
        teken = np.where(ks % 2 == 0, -1, 1)
        uit = np.zeros(len(ks), bool)
        for i, s in enumerate(self.seg):
            eind = self.seg[i + 1].k0 if i + 1 < len(self.seg) else self.lijn
            deel = slice(s.k0, max(eind, s.k0))
            even_is_ry = (hoog[deel] * teken[deel]).sum() >= 0
            uit[deel] = (ks[deel] % 2 == 0) == even_is_ry
        return uit

    # -- afronden -------------------------------------------------------------

    def rond_af(self):
        """Sluit het lopende beeld af (ook een half beeld) en meldt het."""
        self.wacht = None
        if not self.mode:
            return
        m, self_lijn = self.mode, self.lijn
        if self_lijn:
            self._lijn_uit()
            self._lijn_uit()
            self._kleine_sprongen()
            self._teken(0, self_lijn)
        self.mode = None
        scheef = ((self.fijn or self.seg)[0].b / self.ms(m.lijn_ms) - 1) * 1e6
        self.meld("klaar", img=self.img.copy(), mode=m.naam, lijn=self_lijn, totaal=m.lijnen,
                  afwijking=self.afw, scheef_ppm=scheef, sprongen=len(self.fijn or self.seg) - 1,
                  tijd=self.begintijd)

    def sluit(self):
        """Einde van de invoer."""
        self.verwerk(np.zeros(int(self.fs * 0.5)))
        self.rond_af()


def yuv_naar_rgb(y, ry, by):
    y, ry, by = 1.164 * (y - 16), ry - 128.0, by - 128.0
    rgb = np.stack([y + 1.596 * ry, y - 0.813 * ry - 0.392 * by, y + 2.017 * by], axis=-1)
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)


# --------------------------------------------------------------------------- opslaan en WAV

def bewaar(img, modenaam, tijd=None, map_=UITVOERMAP):
    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    stam = f"sstv_{(tijd or datetime.now()):%Y-%m-%d_%H%M%S}_{modenaam.replace(' ', '-')}"
    pad, i = map_ / f"{stam}.png", 2
    while pad.exists():
        pad, i = map_ / f"{stam}_{i}.png", i + 1
    Image.fromarray(img).save(pad)
    return pad


def schrijf_wav(pad, x, fs):
    """Mono, 16 bits."""
    with wave.open(str(pad), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(fs))
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


class Geluid:
    """Onthoudt het geluid van het lopende beeld, plus een aanloop (met daarin de VIS-code)."""

    def __init__(self, fs, aanloop=10.0):
        self.max, self.blokken, self.n = int(fs * aanloop), [], 0

    def voeg_toe(self, x):
        self.blokken.append(x)
        self.n += len(x)

    def kort_in(self):
        while self.blokken and self.n - len(self.blokken[0]) >= self.max:
            self.n -= len(self.blokken.pop(0))

    def neem(self):
        x = np.concatenate(self.blokken) if self.blokken else np.zeros(0, np.float32)
        self.kort_in()
        return x


def genoeg(g):
    """Alleen beelden van minstens 5% bewaren; korter is vrijwel altijd een valse start."""
    return g["lijn"] >= 0.05 * g["totaal"]


def lees_wav(pad):
    with wave.open(str(pad), "rb") as w:
        fs, kan, br = w.getframerate(), w.getnchannels(), w.getsampwidth()
        ruw = w.readframes(w.getnframes())
    if br == 1:
        x = (np.frombuffer(ruw, np.uint8).astype(np.float64) - 128) / 128
    elif br == 3:
        b = np.frombuffer(ruw, np.uint8).reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8) / 2 ** 23
    else:
        x = np.frombuffer(ruw, {2: "<i2", 4: "<i4"}[br]) / float(2 ** (8 * br - 1))
    return fs, x.reshape(-1, kan).mean(axis=1)


# --------------------------------------------------------------------------- live audio

def audio_apparaten():
    """[(label, info)]: eerst de standaarduitvoer, dan andere uitvoer, dan ingangen."""
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    try:
        uit = list(p.get_loopback_device_info_generator())
        try:
            std = p.get_default_wasapi_loopback()["index"]
        except (OSError, LookupError):
            std = None
        uit.sort(key=lambda d: d["index"] != std)
        lijst = [("Systeemaudio: " + d["name"].replace(" [Loopback]", "")
                  + (" (standaard)" if d["index"] == std else ""), d) for d in uit]
        api = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if d["hostApi"] == api and d["maxInputChannels"] > 0 and not d.get("isLoopbackDevice"):
                lijst.append(("Ingang: " + d["name"], d))
        return lijst
    finally:
        p.terminate()


class Opname:
    """Neemt op via WASAPI en zet mono-blokken in `rij`."""

    def __init__(self, info, rij):
        import pyaudiowpatch as pa
        self.pa, self.p, self.rij = pa, pa.PyAudio(), rij
        self.fs, self.kan = int(info["defaultSampleRate"]), int(info["maxInputChannels"])
        self.stil = None
        if info.get("isLoopbackDevice"):
            self._speel_stilte(info)
        try:
            self.stream = self.p.open(format=pa.paFloat32, channels=self.kan, rate=self.fs, input=True,
                                      input_device_index=info["index"], frames_per_buffer=self.fs // 20,
                                      stream_callback=self._binnen)
        except OSError:
            self.stop()
            raise

    def _speel_stilte(self, info):
        # Windows levert geen loopback-data zolang niets speelt; onhoorbare stilte op
        # dezelfde uitvoer houdt de tijdlijn doorlopend.
        try:
            naam = info["name"].replace(" [Loopback]", "")
            for i in range(self.p.get_device_count()):
                d = self.p.get_device_info_by_index(i)
                if d["hostApi"] == info["hostApi"] and d["name"] == naam and d["maxOutputChannels"]:
                    kan = int(d["maxOutputChannels"])
                    self.stil = self.p.open(
                        format=self.pa.paFloat32, channels=kan, rate=self.fs, output=True,
                        output_device_index=i,
                        stream_callback=lambda _, n, *a: (bytes(4 * kan * n), self.pa.paContinue))
                    return
        except OSError:
            self.stil = None

    def _binnen(self, data, *_):
        self.rij.put(np.frombuffer(data, np.float32).reshape(-1, self.kan).mean(axis=1))
        return None, self.pa.paContinue

    def stop(self):
        for s in (getattr(self, "stream", None), self.stil):
            if s:
                s.stop_stream()
                s.close()
        self.p.terminate()


# --------------------------------------------------------------------------- venster

class Venster:
    def __init__(self, uitmap):
        import tkinter as tk
        from tkinter import filedialog, ttk
        from PIL import ImageTk
        self.tk, self.filedialog, self.ImageTk, self.uitmap = tk, filedialog, ImageTk, uitmap
        self.meldingen = queue.Queue()
        self.opdrachten = queue.Queue()
        self.draad = None
        self.stopvlag = threading.Event()

        self.root = r = tk.Tk()
        r.title("SSTV-decoder")
        r.protocol("WM_DELETE_WINDOW", self.sluit)
        boven = ttk.Frame(r, padding=8)
        boven.pack(fill="x")
        ttk.Label(boven, text="Audio:").grid(row=0, column=0, sticky="w")
        self.apparaat = ttk.Combobox(boven, state="readonly", width=58)
        self.apparaat.grid(row=0, column=1, columnspan=3, sticky="ew", padx=4)
        self.startknop = ttk.Button(boven, text="Start", command=self.start_stop)
        self.startknop.grid(row=0, column=4, padx=2)
        self.wavknop = ttk.Button(boven, text="WAV openen…", command=self.open_wav)
        self.wavknop.grid(row=0, column=5)
        ttk.Label(boven, text="VIS gemist?").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.modekeuze = ttk.Combobox(boven, state="readonly", width=14, values=list(MODES))
        self.modekeuze.current(0)
        self.modekeuze.grid(row=1, column=1, sticky="w", padx=4, pady=(6, 0))
        self.forceerknop = ttk.Button(boven, text="Nu starten in deze mode", state="disabled",
                                      command=lambda: self.opdrachten.put(self.modekeuze.get()))
        self.forceerknop.grid(row=1, column=2, sticky="w", pady=(6, 0))
        self.afrondknop = ttk.Button(boven, text="Beeld afronden", state="disabled",
                                     command=lambda: self.opdrachten.put(None))
        self.afrondknop.grid(row=1, column=4, columnspan=2, sticky="e", pady=(6, 0))
        self.wisknop = ttk.Button(boven, text="Scherm wissen", command=self.wis)
        self.wisknop.grid(row=1, column=3, sticky="e", padx=4, pady=(6, 0))
        boven.columnconfigure(3, weight=1)

        self.beeld = tk.Label(r, bg="#202020")
        self.beeld.pack(padx=8)
        self.wis_tot = self.getoond = 0.0        # deel (0..1) van het beeld: gewist / ontvangen
        self.wis()

        onder = ttk.Frame(r, padding=8)
        onder.pack(fill="x")
        ttk.Label(onder, text="Niveau").grid(row=0, column=0, sticky="w")
        self.balk = ttk.Progressbar(onder, maximum=60, length=200)
        self.balk.grid(row=0, column=1, sticky="w", padx=4)
        self.niveau = ttk.Label(onder, text="–", width=10)
        self.niveau.grid(row=0, column=2, sticky="w")
        self.spectrum = tk.Canvas(onder, width=330, height=50, bg="#101820", highlightthickness=0)
        self.spectrum.grid(row=0, column=3, rowspan=2, sticky="e")
        self.modelabel = ttk.Label(onder, text="Mode: –", font=("Segoe UI", 10, "bold"))
        self.modelabel.grid(row=1, column=0, columnspan=3, sticky="w")
        onder.columnconfigure(3, weight=1)
        self.status = ttk.Label(r, text="Kies het apparaat waarop de browser speelt en klik Start.",
                                padding=(8, 0, 8, 8))
        self.status.pack(fill="x")
        self.vul_apparaten()
        self.timer = r.after(80, self.werk_bij)

    def vul_apparaten(self):
        try:
            self.apparaten = audio_apparaten()
        except ImportError:
            self.apparaten = []
            self.status["text"] = "PyAudioWPatch ontbreekt: alleen WAV-bestanden mogelijk."
        except OSError as e:
            self.apparaten = []
            self.status["text"] = f"Geen audioapparaten gevonden ({e})."
        self.apparaat["values"] = [a[0] for a in self.apparaten]
        if self.apparaten:
            self.apparaat.current(0)
        else:
            self.startknop["state"] = "disabled"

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
        while not self.opdrachten.empty():
            self.opdrachten.get()
        self.draad = threading.Thread(target=self._veilig, args=(doel, *args), daemon=True)
        self.draad.start()
        self.startknop.config(text="Stop", state="normal")
        self.wavknop["state"] = self.apparaat["state"] = "disabled"
        self.forceerknop["state"] = self.afrondknop["state"] = "normal"
        self.modelabel["text"] = "Mode: –"
        self.status["text"] = "Luistert… wacht op een SSTV-signaal (VIS-code)."

    def sluit(self):
        self.stopvlag.set()
        if self.draad:
            self.draad.join(timeout=3)
        while not self.meldingen.empty():        # een half beeld nog bewaren
            self.verwerk_melding(*self.meldingen.get())
        self.root.after_cancel(self.timer)
        self.root.destroy()

    # -- werkdraad

    def _veilig(self, doel, *args):
        try:
            doel(*args)
        except Exception as e:                   # tonen in plaats van stil stoppen
            self.meldingen.put(("fout", {"tekst": f"{type(e).__name__}: {e}"}))
        self.meldingen.put(("gestopt", {}))

    def _meld(self, soort, **g):
        if soort == "beeld":
            g["img"] = g["img"].copy()
        self.meldingen.put((soort, g))

    def _opdracht(self, dec):
        while not self.opdrachten.empty():
            naam = self.opdrachten.get()
            if naam is None:
                dec.rond_af()
            else:
                dec.forceer(naam)
                self._meld("zoekt", mode=naam)

    def _meet(self, dec):
        z = dec.z.pak(np.arange(dec.z.eind - 1024, dec.z.eind)) * np.hanning(1024)
        f = np.fft.fftfreq(1024, 1 / dec.fd) + F_MIDDEN
        o = np.argsort(f)
        f, s = f[o], 20 * np.log10(np.abs(np.fft.fft(z))[o] + 1e-6)
        k = (f > 900) & (f < 2600)
        self.meldingen.put(("meter", {"db": dec.niveau_db, "f": f[k], "s": s[k]}))

    def _draai_live(self, info):
        rij = queue.Queue()
        opname = Opname(info, rij)
        try:
            geluid = Geluid(opname.fs)

            def meld(soort, **g):
                if soort == "klaar":
                    g.update(geluid=geluid.neem(), fs=opname.fs)
                self._meld(soort, **g)

            dec = SSTVDecoder(opname.fs, meld)
            while not self.stopvlag.is_set():
                self._opdracht(dec)
                try:
                    blok = [rij.get(timeout=0.2)]
                except queue.Empty:
                    continue
                while not rij.empty():
                    blok.append(rij.get())
                blok = np.concatenate(blok)
                geluid.voeg_toe(blok)
                dec.verwerk(blok)
                if not dec.mode:
                    geluid.kort_in()
                self._meet(dec)
            dec.rond_af()
        finally:
            opname.stop()

    def _draai_wav(self, pad):
        fs, x = lees_wav(pad)
        dec = SSTVDecoder(fs, self._meld)
        for i in range(0, len(x), fs // 2):      # ca. 25x zo snel als echt
            if self.stopvlag.is_set():
                break
            self._opdracht(dec)
            dec.verwerk(x[i:i + fs // 2])
            self._meet(dec)
            time.sleep(0.02)
        dec.sluit()

    # -- weergave

    def wis(self):
        """Maakt alleen het scherm leeg. Een lopend beeld gaat door (nieuwe lijnen blijven
        verschijnen) en wordt compleet bewaard."""
        self.wis_tot = self.getoond
        self.toon(np.full((496, 640, 3), 32, np.uint8))

    def toon(self, img):
        im = Image.fromarray(img)
        if im.width <= 320:
            im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
        self.foto = self.ImageTk.PhotoImage(im)
        self.beeld.config(image=self.foto)

    def verwerk_melding(self, soort, g):
        if soort in ("start", "klaar", "gestopt"):
            self.wis_tot = self.getoond = 0.0
        if soort == "start":
            self.modelabel["text"] = f"Mode: {g['mode']} ({g['via']})"
        elif soort == "zoekt":
            self.modelabel["text"] = f"Mode: {g['mode']} (handmatig)"
            self.status["text"] = "Zoekt de lijnsync…"
        elif soort == "klaar":
            tekst = (f"{g['lijn']}/{g['totaal']} lijnen, afstemfout {g['afwijking']:+.0f} Hz, "
                     f"scheefstand {g['scheef_ppm']:+.0f} ppm")
            if genoeg(g):
                self.toon(g["img"])
                pad = bewaar(g["img"], g["mode"], g["tijd"], self.uitmap)
                tekst = f"Bewaard: {pad.name}  ({tekst})"
                if "geluid" in g:                # alleen live; een WAV-bestand is er al
                    try:
                        schrijf_wav(pad.with_suffix(".wav"), g["geluid"], g["fs"])
                    except OSError as e:
                        tekst += f"  Geluid niet bewaard: {e}"
            self.status["text"] = tekst
        elif soort == "fout":
            self.status["text"] = "Fout: " + g["tekst"]
        elif soort == "gestopt":
            self.draad = None
            self.startknop.config(text="Start", state="normal" if self.apparaten else "disabled")
            self.wavknop["state"] = "normal"
            self.apparaat["state"] = "readonly"
            self.forceerknop["state"] = self.afrondknop["state"] = "disabled"
            if self.status["text"].startswith(("Luistert", "Zoekt")):
                self.status["text"] = "Gestopt."

    def werk_bij(self):
        laatste = {}
        while not self.meldingen.empty():
            soort, g = self.meldingen.get()
            if soort in ("beeld", "meter"):
                laatste[soort] = g
            else:
                laatste.pop("beeld", None)
                self.verwerk_melding(soort, g)
        if "beeld" in laatste:
            g = laatste["beeld"]
            self.getoond = g["lijn"] / g["totaal"]
            g["img"][:round(self.wis_tot * len(g["img"]))] = 32
            self.toon(g["img"])
            self.status["text"] = f"Ontvangt lijn {g['lijn']} van {g['totaal']}"
        if "meter" in laatste:
            g = laatste["meter"]
            self.balk["value"] = max(0, g["db"] + 60)
            self.niveau["text"] = "stil" if g["db"] < -90 else f"{g['db']:.0f} dBFS"
            self.teken_spectrum(g["f"], g["s"])
        self.timer = self.root.after(80, self.werk_bij)

    def teken_spectrum(self, f, s):
        c = self.spectrum
        c.delete("all")
        x = (f - 900) / 1700 * 330
        for hz, kleur in ((1200, "#e05050"), (1500, "#808080"), (2300, "#d0d0d0")):
            px = (hz - 900) / 1700 * 330
            c.create_line(px, 0, px, 50, fill=kleur, dash=(2, 2))
            c.create_text(px + 2, 6, text=str(hz), fill=kleur, anchor="w", font=("Segoe UI", 7))
        y = 48 - np.clip((s - s.max() + 50) / 50, 0, 1) * 40 * (s.max() > -60)
        c.create_line(*np.column_stack([x, y]).ravel().tolist(), fill="#60c0ff")


# --------------------------------------------------------------------------- opdrachtregel

def decodeer_wav(pad, mode=None, uitmap=UITVOERMAP):
    fs, x = lees_wav(pad)
    paden = []

    def meld(soort, **g):
        if soort == "start":
            print(f"{g['mode']} via {g['via']}, afstemfout {g['afwijking']:+.0f} Hz")
        elif soort == "klaar" and genoeg(g):
            paden.append(bewaar(g["img"], g["mode"], g["tijd"], uitmap))
            print(f"{g['lijn']}/{g['totaal']} lijnen, scheefstand {g['scheef_ppm']:+.0f} ppm: {paden[-1]}")

    dec = SSTVDecoder(fs, meld)
    if mode:
        dec.forceer(mode)
    dec.verwerk(x)
    dec.sluit()
    return paden


def main():
    ap = argparse.ArgumentParser(description="SSTV-decoder voor systeemaudio (WebSDR) en WAV")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--mode", choices=list(MODES), help="mode opgeven als de VIS-code ontbreekt (met --wav)")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor de PNG's")
    ap.add_argument("--lijst", action="store_true", help="toon de audioapparaten")
    a = ap.parse_args()
    if a.lijst:
        for label, d in audio_apparaten():
            print(f"{label}  [{int(d['defaultSampleRate'])} Hz, {d['maxInputChannels']} kan.]")
    elif a.wav:
        if not decodeer_wav(a.wav, a.mode, a.map):
            print("Geen SSTV-beeld gevonden.")
    else:
        try:                                     # scherp venster bij schermschaling
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
        Venster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

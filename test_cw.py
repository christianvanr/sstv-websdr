"""Test cw_decoder.py met zelf gemaakte morse.

    python test_cw.py

SNR is gemeten in 3 kHz bandbreedte, zoals je die in een SSB- of CW-filter van een WebSDR hoort.
"Hand" seint als een mens: elk element en elke pauze tot 25% te lang of te kort.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import cw_decoder as cw

TEKST = ("CQ CQ CQ DE PA0ABC PA0ABC K = R TNX FER CALL UR RST 599 5NN NAME JAN QTH AMSTERDAM "
         "HW? 73 <AR> PA0ABC DE ON4XYZ <KN> THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 1234567890 /")


def seinen(tekst, wpm, fs=48000, toon=700, hand=0.0, farnsworth=None, zaad=0):
    rng = np.random.default_rng(zaad)
    dit = 1.2 / wpm
    ruimte = 1.2 / (farnsworth or wpm)
    stukken = []                                 # (aan, duur)
    for w, woord in enumerate(tekst.split()):
        if w:
            stukken.append((0, 7 * ruimte))
        i = 0
        while i < len(woord):
            if woord[i] == "<":
                j = woord.index(">", i) + 1
                teken, i = woord[i:j], j
            else:
                teken, i = woord[i], i + 1
            if stukken and stukken[-1][0]:
                stukken.append((0, 3 * ruimte))
            for k, e in enumerate(cw.NAAR_MORSE[teken]):
                if k:
                    stukken.append((0, dit))
                stukken.append((1, dit * (1 if e == "." else 3)))
    x = [np.zeros(int(fs * 0.5))]
    for aan, d in stukken:
        d *= 1 + hand * rng.uniform(-1, 1)
        n = int(d * fs)
        if aan:
            t = np.arange(n) / fs
            r = np.minimum(1, np.minimum(t, t[::-1]) / 0.004)  # zachte flanken
            x.append(np.sin(2 * np.pi * toon * t) * r)
        else:
            x.append(np.zeros(n))
    x.append(np.zeros(int(fs * 0.8)))
    return np.concatenate(x)


def maak(wpm, fs=48000, snr=None, fading=False, websdr=False, zaad=0, **k):
    x = seinen(TEKST, wpm, fs=fs, zaad=zaad, **k) * 0.3
    if fading:                                    # QSB: 12 dB op en neer, om de 4 s
        x *= 10 ** (-0.6 * (1 + np.sin(2 * np.pi * np.arange(len(x)) / fs / 4)) / 2)
    if snr is not None:
        x += np.random.default_rng(100 + zaad).normal(0, 0.3 / np.sqrt(2) / 10 ** (snr / 20)
                                                       * np.sqrt(fs / 2 / 3000), len(x))
    if websdr:                                    # 300-2700 Hz filter
        f = np.fft.rfftfreq(len(x), 1 / fs)
        x = np.fft.irfft(np.fft.rfft(x) * ((f > 300) & (f < 2700)), len(x))
    return x


def afstand(a, b):
    a, b = a.split(), b.split()                  # per woord? nee: per teken, spaties tellen mee
    a, b = " ".join(a), " ".join(b)
    v = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        w = [i]
        for j, cb in enumerate(b, 1):
            w.append(min(v[j] + 1, w[j - 1] + 1, v[j - 1] + (ca != cb)))
        v = w
    return v[-1]


def decodeer(x, fs=48000):
    uit = []
    d = cw.CwDecoder(fs, uit.append)
    for i in range(0, len(x), fs // 20):
        d.verwerk(x[i:i + fs // 20])
    d.sluit()
    return "".join(uit), d


def geval(a):
    naam, k, eis = a
    fs = k.get("fs", 48000)
    tekst, d = decodeer(maak(**k), fs)
    fout = afstand(TEKST, tekst) / len(TEKST)
    ok = fout <= eis
    extra = f" ({tekst[:60]}…)" if not ok else ""
    return naam, ok, f"{100 * fout:.1f}% fout (max {100 * eis:.0f}%), {d.wpm:.0f} wpm, toon {d.toon_hz:.0f} Hz{extra}"


def ruis(zaad):
    fs = 48000
    x = np.random.default_rng(zaad).normal(0, 0.05, fs * 60)
    tekst, _ = decodeer(x, fs)
    n = len(tekst.replace(" ", ""))
    return f"1 minuut ruis, zaad {zaad}", n <= 5, f"{n} valse tekens"


def main():
    soorten = [
        ("12 wpm, schoon", dict(wpm=12), 0), ("20 wpm, schoon", dict(wpm=20), 0),
        ("30 wpm, 1000 Hz, 44,1 kHz", dict(wpm=30, toon=1000, fs=44100), 0),
        ("40 wpm, schoon", dict(wpm=40), 0), ("8 wpm, 450 Hz", dict(wpm=8, toon=450), 0),
        ("18 wpm Farnsworth 10", dict(wpm=18, farnsworth=10), 0.01),
        ("20 wpm, 10 dB", dict(wpm=20, snr=10), 0.01), ("25 wpm, 3 dB", dict(wpm=25, snr=3), 0.03),
        ("20 wpm, 0 dB", dict(wpm=20, snr=0), 0.08),
        ("20 wpm, hand 25%, 10 dB", dict(wpm=20, hand=0.25, snr=10), 0.05),
        ("15 wpm, hand 25%", dict(wpm=15, hand=0.25, zaad=3), 0.05),
        ("22 wpm, fading 12 dB, 10 dB", dict(wpm=22, fading=True, snr=10), 0.03),
        ("fading 12 dB, 6 dB (ter informatie)", dict(wpm=22, fading=True, snr=6), 1),
        ("25 wpm, WebSDR-filter, 6 dB", dict(wpm=25, websdr=True, snr=6), 0.03),
        ("-3 dB (ter informatie)", dict(wpm=20, snr=-3), 1),
        ("-6 dB (ter informatie)", dict(wpm=20, snr=-6), 1),
    ]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        taken = [ex.submit(geval, s) for s in soorten] + [ex.submit(ruis, z) for z in range(3)]
        uitslag = [t.result() for t in taken]
    for naam, ok, tekst in uitslag:
        print("ok  " if ok else "FOUT", naam, tekst)
    fout = sum(not u[1] for u in uitslag)
    print("alles geslaagd" if not fout else f"{fout} fout")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

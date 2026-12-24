"""Test fax_decoder.py met zelf gemaakte weerfax-uitzendingen.

    python test_fax.py

SNR is gemeten in 3 kHz bandbreedte. "Klok" bootst een geluidskaart of WebSDR na die iets te snel of
te langzaam loopt (geeft scheve beelden), "verstemd" een ontvanger die er een stukje naast zit.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw

import fax_decoder as fx


def testbeeld(breedte, hoogte):
    img = Image.new("L", (breedte, hoogte), 255)
    d = ImageDraw.Draw(img)
    for x in range(0, breedte, breedte // 12):
        d.line([(x, 0), (x, hoogte)], fill=0, width=3)
    d.line([(0, 0), (breedte, hoogte)], fill=0, width=4)
    d.rectangle([breedte // 2, hoogte // 4, breedte // 2 + breedte // 6, hoogte // 2], fill=60)
    for i in range(10):
        d.rectangle([i * breedte // 10, hoogte - 20, (i + 1) * breedte // 10, hoogte], fill=i * 28)
    d.text((breedte // 8, hoogte // 3), "PA0ABC WEERFAX TEST 1013 HPA", fill=0)
    return np.asarray(img, float) / 255


def uitzending(beeld, lpm=120, ioc=576, fs=48000, fase_s=20, puls_wit=True, starttoon=True,
               ppm=0, verstemd=0, snr=None, zaad=0):
    fz = fs * (1 + ppm * 1e-6)                    # zender loopt op zijn eigen klok
    T = 60 / lpm
    stukken = [np.full(int(fz * 1.0), 0.5)]
    sq = lambda f, s: (np.sin(2 * np.pi * f * np.arange(int(fz * s)) / fz) > 0).astype(float)
    if starttoon:
        stukken.append(sq(fx.TONEN[f"start{ioc}"], 5))
    W = beeld.shape[1]
    fase = np.where(np.arange(W) < 0.05 * W, 1.0, 0.0)
    rijen = [fase if puls_wit else 1 - fase] * int(fase_s / T) + list(beeld)
    # lijnen op de echte, niet afgeronde lijnduur
    n = int(len(rijen) * T * fz)
    pos = np.arange(n) / (T * fz)
    k = pos.astype(int)
    stukken.append(np.array(rijen)[k, np.minimum(((pos - k) * W).astype(int), W - 1)])
    stukken += [sq(450, 5), np.zeros(int(fz * 3))]
    v = np.concatenate(stukken)
    f = 1500 + 800 * v + verstemd
    x = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / fz)
    if snr is not None:
        x += np.random.default_rng(zaad).normal(0, 0.3 / np.sqrt(2) / 10 ** (snr / 20) * np.sqrt(fs / 2 / 3000), len(x))
    return x


def vergelijk(uit, bron, lpm, fase_s):
    """-> (overeenkomst, verschuiving links in % van de breedte, verschil boven/onder in %)"""
    alles = np.asarray(uit, float) / 255
    n0 = int(fase_s * lpm / 60)
    if alles.shape[1] != bron.shape[1]:
        return 0.0, 99.0, 99.0
    # het aantal faselijnen boven het beeld hangt af van waar de starttoon precies eindigde
    beste = None
    for n in range(max(0, n0 - 3), n0 + 4):
        a = alles[n:n + len(bron)]
        if len(a) < len(bron) * 0.9:
            continue
        r = np.corrcoef(a.ravel(), bron[:len(a)].ravel())[0, 1]
        if beste is None or r > beste[0]:
            beste = (r, a)
    if beste is None:
        return 0.0, 99.0, 99.0
    a = beste[1]
    b = bron[:len(a)]

    def schuif(x, y):
        X, Y = np.fft.rfft(x - x.mean()), np.fft.rfft(y - y.mean())
        c = np.fft.irfft(X * np.conj(Y), len(x))
        s = int(np.argmax(c))
        return s if s < len(x) // 2 else s - len(x)
    h = len(a) // 2
    s1, s2 = schuif(a[:h].mean(0), b[:h].mean(0)), schuif(a[h:].mean(0), b[h:].mean(0))
    r = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    W = bron.shape[1]
    return float(r), 100 * abs(s1) / W, 100 * abs(s2 - s1) / W


def geval(arg):
    naam, k, eis = arg
    lpm, ioc, fs, fase_s = k.get("lpm", 120), k.get("ioc", 576), k.get("fs", 48000), k.get("fase_s", 20)
    k = dict(k)
    vast = k.pop("vast", None)
    bron = testbeeld(fx.BREEDTE[ioc], k.pop("hoogte", 120))
    x = uitzending(bron, **k)
    beelden, starts = [], []
    d = fx.FaxDecoder(fs, lambda s, **g: (s == "klaar" and beelden.append(g)) or (s == "start" and starts.append(g)),
                      vast)
    for i in range(0, len(x), fs // 4):
        d.verwerk(x[i:i + fs // 4])
    d.sluit()
    if len(beelden) != 1:
        return naam, eis is None, f"{len(beelden)} beelden in plaats van 1"
    g = beelden[0]
    r, links, scheef = vergelijk(g["beeld"], bron, lpm, fase_s)
    ok = eis is None or (g["lpm"] == lpm and r >= eis and links <= 1.0 and scheef <= 0.5
                         and g["reden"] == "stoptoon")
    return naam, ok, (f"r {r:.3f} (min {eis}), {g['lpm']} lpm, linkerrand {links:.1f}%, scheef {scheef:.1f}%, "
                      f"{g['beeld'].height} lijnen, {g['reden']}; {starts[0]['uitleg']}")


def ruis(zaad):
    fs = 48000
    x = np.random.default_rng(zaad).normal(0, 0.05, fs * 60)
    beelden = []
    d = fx.FaxDecoder(fs, lambda s, **g: s == "klaar" and beelden.append(g))
    for i in range(0, len(x), fs // 4):
        d.verwerk(x[i:i + fs // 4])
    d.sluit()
    return f"1 minuut ruis, zaad {zaad}", not beelden, f"{len(beelden)} valse beelden"


def main():
    soorten = [
        ("120 lpm, schoon", dict(), 0.97),
        ("60 lpm, puls zwart, 44,1 kHz", dict(lpm=60, puls_wit=False, fs=44100, hoogte=60), 0.97),
        ("90 lpm", dict(lpm=90, hoogte=90), 0.97),
        ("240 lpm, IOC 288", dict(lpm=240, ioc=288, hoogte=200), 0.95),
        ("klok +150 ppm", dict(ppm=150, hoogte=240), 0.95),
        ("klok -300 ppm", dict(ppm=-300, hoogte=240), 0.95),
        ("verstemd +120 Hz", dict(verstemd=120), 0.95),
        ("verstemd -150 Hz, 10 dB", dict(verstemd=-150, snr=10), 0.85),
        ("SNR 10 dB", dict(snr=10), 0.85),
        ("SNR 3 dB", dict(snr=3), 0.55),
        ("SNR 0 dB (ter informatie)", dict(snr=0), None),
        ("10 s fasesignaal, vast 120", dict(fase_s=12, vast=120), 0.97),
    ]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        taken = [ex.submit(geval, s) for s in soorten] + [ex.submit(ruis, z) for z in range(2)]
        uitslag = [t.result() for t in taken]
    for naam, ok, tekst in uitslag:
        print("ok  " if ok else "FOUT", naam, tekst)
    fout = sum(not u[1] for u in uitslag)
    print("alles geslaagd" if not fout else f"{fout} fout")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

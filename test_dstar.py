"""Test dstar_decoder.py met zelf gemaakte D-STAR-uitzendingen.

    python test_dstar.py

De uitzending gaat als GMSK door een nagebootste FM-ontvanger met ruis op het radiosignaal
(C/N in 12,5 kHz). "WebSDR" is daarna het geluidsfilter zoals gemeten in echte opnames: alleen
300 tot 3500 Hz. Protocolgetallen zijn gecontroleerd met de broncode van MMDVM (G4KLX).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import dstar_decoder as ds

TEKST = "Groeten uit Utrecht!"
DPRS = b"PA0ABC-7>API51,DSTAR*:!5205.40N/00507.20E>D-STAR test\r"


def header(my="PA0ABC", ur="CQCQCQ", rpt1="PI1UTR B", rpt2="PI1UTR G", achter="ID51"):
    v = lambda s, n: s.ljust(n).encode()
    h = b"\x40\0\0" + v(rpt2, 8) + v(rpt1, 8) + v(ur, 8) + v(my, 8) + v(achter, 4)
    return h + ds.crc_x25(h).to_bytes(2, "little")


def blokken(h, gps):
    t = TEKST.ljust(20).encode()
    uit = [bytes([0x40 + i]) + t[5 * i:5 * i + 5] for i in range(4)]
    hh = h + b"ffff"
    uit += [bytes([0x55 if i < 8 else 0x51]) + hh[5 * i:5 * i + 5] for i in range(9)]
    if gps:
        g = b"$$CRC%04X," % ds.crc_x25(DPRS) + DPRS
        uit += [bytes([0x30 + len(g[i:i + 5])]) + g[i:i + 5].ljust(5, b"f") for i in range(0, len(g), 5)]
    return uit


def bitstroom(super_=5, gps=False, rng=None, extra=7, **k):
    h = header(**k)
    rij = blokken(h, gps)
    data = b"".join(rij[i % len(rij)] for i in range(10 * super_ + 10))
    delen, j = [np.tile([1, 0], 20), ds.FRAMESYNC, ds.codeer_header(h)], 0
    for f in range(21 * super_ + extra):
        delen.append(rng.integers(0, 2, 72))
        if f % 21 == 0:
            delen.append(ds.DATASYNC)
        else:
            delen.append(ds.bits_van(bytes(a ^ b for a, b in zip(data[j:j + 3], ds.TREKKEN))))
            j += 3
    return np.concatenate(delen + [ds.EINDE, [0]]).astype(float)


def audio(bits, fs=48000, cn=None, websdr=False, deemph=False, keer=False, ppm=0, afwijking=0, knip=0, rng=None):
    hoog = 48000
    per = hoog / 4800 * (1 + ppm * 1e-6)
    n = int(len(bits) * per)
    s = bits[np.minimum((np.arange(n) / per).astype(int), len(bits) - 1)] * 2 - 1
    t = np.arange(-20, 21) / 10                   # Gauss, BT 0,5
    g = np.exp(-2 * (np.pi * 0.5 * t) ** 2 / np.log(2))
    s = np.convolve(s, g / g.sum(), "same")[int(knip * hoog):]
    stil = hoog // 2
    draag = np.concatenate([np.zeros(stil), np.exp(2j * np.pi * np.cumsum(1200 * s + afwijking) / hoog), np.zeros(stil)])
    ruis = 10 ** (-(cn if cn is not None else 50) / 20) * np.sqrt(hoog / 12500 / 2)
    draag = draag + ruis * (rng.normal(size=len(draag)) + 1j * rng.normal(size=len(draag)))
    k = np.arange(-60, 61)
    lp = np.sinc(2 * 6250 / hoog * k) * np.hamming(121)
    draag = np.convolve(draag, lp / lp.sum(), "same")
    x = np.angle(draag[1:] * np.conj(draag[:-1])) * hoog / 2 / np.pi / 6000
    f = np.fft.rfftfreq(len(x), 1 / hoog)
    H = np.ones(len(f), complex)
    if websdr:
        H *= 1 / (1 + (250 / np.maximum(f, 1)) ** 12) / (1 + (f / 3500) ** 16)
    if deemph:
        H /= 1 + 1j * f / 400
    x = np.fft.irfft(np.fft.rfft(x) * H, len(x))
    x *= 0.2 / np.std(x)
    if fs != hoog:
        x = np.interp(np.arange(int(len(x) * fs / hoog)) * hoog / fs, np.arange(len(x)), x)
    return -x if keer else x


def decodeer(x, fs=48000):
    uit = []
    d = ds.DStarDecoder(fs, uit.append)
    for i in range(0, len(x), fs // 20):
        d.verwerk(x[i:i + fs // 20])
    d.sluit()
    return uit


def geval(a):
    naam, k, eis = a
    k = dict(k)
    gps = k.pop("gps", False)
    n = 10
    kop = bericht = plek = onjuist = 0
    for zaad in range(n):
        rng = np.random.default_rng(zaad)
        x = audio(bitstroom(super_=7 if gps else 5, gps=gps, rng=rng), rng=rng, **k)
        uit = decodeer(x, k.get("fs", 48000))
        soort = lambda s: [m for m in uit if m.soort == s]
        kop += any(m.van == "PA0ABC/ID51" and m.naar == "CQCQCQ" and m.via == "PI1UTR B → PI1UTR G" for m in soort("Oproep"))
        bericht += any(m.tekst == TEKST for m in soort("Bericht"))
        plek += any(m.lat and abs(m.lat - 52.09) < 1e-3 and abs(m.lon - 5.12) < 1e-3 for m in soort("Positie"))
        onjuist += sum(m.van not in ("PA0ABC/ID51", "?") for m in uit) + sum(m.tekst != TEKST for m in soort("Bericht"))
        onjuist += abs(len(soort("Einde")) - 1) if eis else 0
    ok = kop >= eis and bericht >= eis and (not gps or plek >= eis) and (not eis or not onjuist)
    return naam, ok, f"roepnaam {kop}/{n}, bericht {bericht}/{n}" + (f", positie {plek}/{n}" if gps else "") + f", onjuist {onjuist}"


def ruis(zaad):
    t = time.time()
    x = np.random.default_rng(zaad).normal(0, 0.1, 48000 * 60)
    uit = decodeer(x)
    return f"1 minuut ruis, zaad {zaad}", not uit, f"{len(uit)} valse meldingen, rekentijd {(time.time() - t) / 0.6:.0f}% van echte tijd"


def vast():
    h = header()
    yield "scrambler als MMDVM", ds.bytes_van(ds.SCRAMBLER[:24]) == ds.TREKKEN, ""
    # MMDVM INTERLEAVE_TABLE_TX: gecodeerde bits 0..13 komen op deze plaatsen (byte*8+bit-4)
    tab = [(0, 4), (4, 0), (7, 4), (11, 0), (14, 4), (18, 0), (21, 4), (25, 0), (28, 4), (32, 0), (35, 4), (39, 0), (42, 4), (45, 7)]
    waar = np.argsort(ds.VOLGORDE)
    yield "interleaving als MMDVM", all(waar[i] == b * 8 + c - 4 for i, (b, c) in enumerate(tab)), ""
    yield "vulling als MMDVM", bytes(a ^ b for a, b in zip(b"fff", ds.TREKKEN)) == b"\x16\x29\xf5", ""
    c = ds.codeer_header(h) * 2.0 - 1
    c[np.random.default_rng(1).choice(660, 20, replace=False)] *= -1
    yield "header met 20 bitfouten", ds.lees_header_bits(c) == h, ""


def main():
    W = dict(websdr=True)
    soorten = [("schoon", {}, 10), ("op zijn kop, 44,1 kHz", dict(keer=True, fs=44100), 10),
               ("WebSDR", W, 10), ("WebSDR met de-emphasis", dict(deemph=True, **W), 10),
               ("WebSDR, positie", dict(gps=True, **W), 10),
               ("WebSDR, begin gemist", dict(knip=0.6, **W), 10),
               ("WebSDR, klok +150 ppm", dict(ppm=150, **W), 10),
               ("WebSDR, 1 kHz verstemd", dict(afwijking=1000, **W), 10),
               ("WebSDR, C/N 15 dB", dict(cn=15, **W), 9),
               ("WebSDR de-emphasis, C/N 15 dB", dict(cn=15, deemph=True, **W), 9),
               ("WebSDR, C/N 12 dB (ter informatie)", dict(cn=12, **W), 0),
               ("WebSDR, C/N 10 dB (ter informatie)", dict(cn=10, **W), 0)]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        taken = [ex.submit(geval, s) for s in soorten] + [ex.submit(ruis, z) for z in range(3)]
        uitslag = list(vast()) + [t.result() for t in taken]
    for naam, ok, tekst in uitslag:
        print("ok  " if ok else "FOUT", naam, tekst)
    fout = sum(not u[1] for u in uitslag)
    print("alles geslaagd" if not fout else f"{fout} fout")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

"""Test ft8_decoder.py met zelf gemaakte FT8-signalen.

    python test_ft8.py

SNR is gemeten in 2,5 kHz bandbreedte, zoals gebruikelijk bij FT8.
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import ft8_decoder as f

BERICHTEN = ["CQ PA0ABC JO22", "PA0ABC DL1XYZ JO31", "DL1XYZ PA0ABC -12", "PA0ABC DL1XYZ R-07",
             "DL1XYZ PA0ABC RR73", "PA0ABC DL1XYZ 73", "CQ DX K1ABC FN42", "CQ F8IJV/P IN97",
             "G4ABC/P PA9XYZ R JO22", "CQ 145 ON4XX JO20", "ZS6AB 3DA0XY +05", "PA0ABC G1A RRR"]


def _roep(c):
    if c in ("DE", "QRZ", "CQ"):
        return ("DE", "QRZ", "CQ").index(c), 0
    if c.startswith("CQ "):
        if c[3:].isdigit():
            return 3 + int(c[3:]), 0
        n = 0
        for k in c[3:]:
            n = n * 27 + f.LETTERS.index(k)
        return 1003 + n, 0
    p = c.endswith(("/P", "/R"))
    s = (c[:-2] if p else c).replace("3DA0", "3D0")
    s = (s if s[2].isdigit() else " " + s).ljust(6)
    n = 0
    for k, t in zip(s, (f.ALFA, f.ALFA[1:], f.ALFA[1:11], f.LETTERS, f.LETTERS, f.LETTERS)):
        n = n * len(t) + t.index(k)
    return f.NTOKENS + f.MAX22 + n, int(p)


def pak(tekst):
    """Standaardbericht -> 77 bits."""
    w = tekst.split()
    vak = r"[A-R]{2}\d\d"
    if w[0] == "CQ" and len(w) > 2 and not re.fullmatch(vak, w[2]):
        w = [" ".join(w[:2])] + w[2:]
    (a, pa), (b, pb), x, r = _roep(w[0]), _roep(w[1]), " ".join(w[2:]), 0
    if x.startswith("R "):
        r, x = 1, x[2:]
    if x in ("", "RRR", "RR73", "73"):
        g = f.MAXGRID + 1 + ("", "RRR", "RR73", "73").index(x)
    elif re.fullmatch(vak, x):
        g = ((ord(x[0]) - 65) * 18 + ord(x[1]) - 65) * 100 + int(x[2:])
    else:
        r, g = int(x[0] == "R"), f.MAXGRID + 35 + int(x.lstrip("R"))
    return [int(k) for k in f"{a:028b}{pa}{b:028b}{pb}{r}{g:015b}{2 if '/P' in tekst else 1:03b}"]


def signaal(bits, freq, fs):
    """GFSK op elke bemonstering, los van de golfvorm in de decoder."""
    tn = f.codeer(bits)
    n = int(79 * 0.16 * fs)
    t = np.arange(n) / fs / 0.16
    k = np.pi * np.sqrt(2 / np.log(2)) * 2
    u = np.linspace(-1.5, 1.5, 601)
    erf = np.vectorize(f.math.erf)
    puls = (erf(k * (u + .5)) - erf(k * (u - .5))) / 2
    toon = np.zeros(n)
    for i, v in enumerate(tn):
        toon += v * np.interp(t - i - .5, u, puls, 0, 0)
    return np.sin(2 * np.pi * np.cumsum(freq + 6.25 * toon) / fs)


def stroom(lijst, fs, duur, snr_ruis=0.02, zaad=1):
    """lijst: (begin s, Hz, SNR dB, bits)"""
    x = np.random.default_rng(zaad).normal(0, snr_ruis, int(duur * fs))
    for t0, freq, snr, bits in lijst:
        a = snr_ruis * np.sqrt(2 * 10 ** (snr / 10) * 2500 / (fs / 2))
        s, i = a * signaal(bits, freq, fs), int(t0 * fs)
        x[i:i + len(s)] += s[:len(x) - i]
    return x.astype(np.float32)


def decodeer(x, fs, blok=None):
    uit = []
    d = f.Ft8Decoder(fs, uit.append)
    for i in range(0, len(x), blok or len(x)):
        d.verwerk(x[i:i + (blok or len(x))])
    d.sluit()
    return uit


def t_berichten(_):
    fout = [(t, g) for t in BERICHTEN if (g := f.lees_bericht(pak(t), f.Roepnamen())[0]) != t]
    vrij = 0
    for k in "TNX BOB 73 GL".ljust(13):
        vrij = vrij * 42 + f.VRIJ.index(k)
    g = f.lees_bericht([int(k) for k in f"{vrij:071b}000000"], f.Roepnamen())
    if g != ("TNX BOB 73 GL", "0.0"):
        fout.append(g)
    n58 = 0                                          # lange roepnaam, daarna als hash
    for k in "PA0ABC/MM".rjust(11):
        n58 = n58 * 38 + f.ALFA_SLASH.index(k)
    namen = f.Roepnamen()
    a = f.lees_bericht([int(k) for k in f"{0:012b}{n58:058b}0001100"], namen)[0]
    h = f.Roepnamen.hash22("PA0ABC/MM")
    b = f.lees_bericht([int(k) for k in f"{f.NTOKENS + h:028b}0" + "".join(map(str, pak("DE DL1XYZ 73")[29:]))], namen)[0]
    if (a, b) != ("CQ PA0ABC/MM", "<PA0ABC/MM> DL1XYZ 73"):
        fout.append((a, b))
    leeg = [t for t in BERICHTEN if not f.uitleg(t, "1")[0]]
    return "berichten lezen en uitleggen", not fout and not leeg, f"{fout} {leeg}"


def t_snr(arg):
    snr, minimaal = arg
    goed = 0
    for deel in range(3):
        rng = np.random.default_rng(deel)
        lijst = [(1 + rng.uniform(0, 1), 400 + 220 * i, snr, pak(t)) for i, t in enumerate(BERICHTEN)]
        teksten = [b.tekst for b in decodeer(stroom(lijst, 12000, 16, zaad=deel), 12000)]
        goed += sum(t in teksten for t in BERICHTEN)
        if vreemd := set(teksten) - set(BERICHTEN):
            return f"{snr} dB", False, f"vals: {vreemd}"
    return f"{snr} dB", goed >= minimaal, f"{goed} van 36 (minimaal {minimaal})"


def t_live(arg):
    """Vier tijdvakken in kleine blokken; de klok loopt `klok` s uit de pas."""
    fs, klok = arg
    lijst, waar = [], []
    for v in range(4):
        for i in range(5):
            t = BERICHTEN[(v * 5 + i) % 12]
            t0, fr, snr = 15 * v + klok + 0.2 * i, 500 + 430 * i, (-15, -5, 5, -10, 0)[i]
            lijst.append((t0, fr, snr, pak(t)))
            waar.append((t, t0, fr, snr))
    uit = decodeer(stroom(lijst, fs, 62 + klok, zaad=4), fs, fs // 20)
    goed = sum(any(b.tekst == t and abs(b.begin - t0) < .05 and abs(b.freq - fr) < 1.5 and abs(b.snr - snr) <= 3
                   for b in uit) for t, t0, fr, snr in waar)
    return f"live, {fs} Hz, {klok} s uit de pas", goed == len(waar) == len(uit), f"{goed} van {len(waar)}, totaal {len(uit)}"


def t_overlap(_):
    """Een zwak signaal onder een sterk signaal."""
    lijst = [(1.0, 1000, 5, pak(BERICHTEN[0])), (1.3, 1018, -8, pak(BERICHTEN[1])), (0.8, 1500, 10, pak(BERICHTEN[2]))]
    uit = {b.tekst for b in decodeer(stroom(lijst, 12000, 15), 12000)}
    return "zwak onder sterk", uit == set(BERICHTEN[:3]), str(uit)


def t_ruis(zaad):
    rng = np.random.default_rng(zaad)
    x = rng.normal(0, 0.1, 12000 * 150)
    if zaad % 2:                                     # met fluittonen en pulsen
        t = np.arange(len(x)) / 12000
        x += 0.1 * np.sin(2 * np.pi * 900 * t) + 0.3 * (np.sin(2 * np.pi * 700 * t) * (t % 0.24 < 0.08))
    uit = decodeer(x, 12000)
    return f"2,5 min ruis, zaad {zaad}", not uit, str([b.tekst for b in uit])


def main():
    werk = [(t_berichten, 0), (t_overlap, 0)]
    werk += [(t_snr, a) for a in ((-10, 36), (-18, 34), (-20, 28))]
    werk += [(t_live, a) for a in ((48000, 0.5), (44100, 3.7), (48000, 9.9), (12000, 13.0))]
    werk += [(t_ruis, z) for z in range(4)]
    fout = 0
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        for t in [ex.submit(g, a) for g, a in werk]:
            naam, ok, tekst = t.result()
            fout += not ok
            print(f"{'ok  ' if ok else 'FOUT'} {naam:36} {tekst}", flush=True)
    print(f"{len(werk) - fout} van {len(werk)} geslaagd")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

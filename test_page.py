"""Test page_decoder.py met zelf gemaakte POCSAG-uitzendingen.

    python test_page.py

"WebSDR" bootst het FM-geluid van een ontvanger na: lage tonen onder 300 Hz weg en hoge tonen
gedempt (de-emphasis). SNR is gemeten in 3 kHz bandbreedte, na die bewerking.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import page_decoder as pg

BERICHTEN = [(1234567, 3, "PA0ABC: test van de page-decoder, 73!"), (200, 0, "0612-345 (7)"),
             (2007664, 3, "Tweede bericht {met} rare tekens ~ en een langere tekst om batches te vullen"),
             (88, 2, "")]


def woorden(adres, functie, tekst):
    if functie == 0:
        bits = [pg.CIJFERS.index(c) >> j & 1 for c in tekst for j in range(4)]
        vul = [0, 0, 1, 1]                        # spatie
    else:
        bits, vul = [ord(c) >> j & 1 for c in tekst for j in range(7)], [0]
    while len(bits) % 20:
        bits += vul
    uit = [pg.codewoord((adres >> 3) << 2 | functie)]
    for i in range(0, len(bits), 20):
        uit.append(pg.codewoord(1 << 20 | int("".join(map(str, bits[i:i + 20])), 2)))
    return adres & 7, uit


def bitstroom(berichten):
    rij = []
    for b in berichten:
        vak, w = woorden(*b)
        while len(rij) % 16 != 2 * vak:
            rij.append(pg.LEEG)
        rij += w
    rij.append(pg.LEEG)
    while len(rij) % 16:
        rij.append(pg.LEEG)
    alles = [k for i in range(0, len(rij), 16) for k in [pg.SYNC] + rij[i:i + 16]]
    return np.array([1, 0] * 288 + [w >> k & 1 for w in alles for k in range(31, -1, -1)])


def audio(bits, baud, fs=48000, websdr=False, snr=None, keer=False, ppm=0, zaad=1):
    per = fs / baud * (1 + ppm * 1e-6)
    x = np.where(bits[np.minimum((np.arange(int(len(bits) * per)) / per).astype(int), len(bits) - 1)], -1.0, 1.0)
    x = np.concatenate([np.zeros(fs // 2), -x if keer else x, np.zeros(fs // 2)])
    f = np.fft.rfftfreq(len(x), 1 / fs)
    H = 1 / (1 + (f / 4000) ** 8)
    if websdr:
        H = H * (1j * f / 300 / (1 + 1j * f / 300)) / (1 + 1j * f / 400)
    x = np.fft.irfft(np.fft.rfft(x) * H, len(x))
    x *= 0.2 / np.sqrt(np.mean(x[fs // 2:-fs // 2] ** 2))
    if snr is not None:
        x += np.random.default_rng(zaad).normal(0, 0.2 / 10 ** (snr / 20) * np.sqrt(fs / 6000), len(x))
    return x


def decodeer(x, fs=48000):
    uit = []
    d = pg.PageDecoder(fs, uit.append)
    for i in range(0, len(x), fs // 20):
        d.verwerk(x[i:i + fs // 20])
    d.sluit()
    return uit


def geval(a):
    naam, baud, k, eis = a
    goed = onjuist = 0
    for zaad in range(5):
        uit = decodeer(audio(bitstroom(BERICHTEN), baud, zaad=zaad, **k), k.get("fs", 48000))
        verwacht = [(r, f, t or "(alleen een pieptoon)") for r, f, t in BERICHTEN]
        kreeg = [(b.adres, b.functie, b.tekst) for b in uit]
        goed += sum(v in kreeg for v in verwacht)
        onjuist += sum(v not in verwacht for v in kreeg) + len(kreeg) - len(set(kreeg))
    return f"{baud} baud, {naam}", goed >= eis and (not eis or not onjuist), f"{goed}/20 goed, {onjuist} onjuist"


def ruis(zaad):
    uit = decodeer(np.random.default_rng(zaad).normal(0, 0.1, 48000 * 60))
    return f"1 minuut ruis, zaad {zaad}", not uit, f"{len(uit)} valse berichten"


def main():
    # deze twee woorden liggen vast in de norm en controleren dus de foutcorrectie-berekening
    vast = [("norm: sync en leeg woord", pg.codewoord(pg.SYNC >> 11) == pg.SYNC
             and pg.codewoord(pg.LEEG >> 11) == pg.LEEG, ""),
            ("2 bitfouten hersteld", all(pg.herstel(pg.SYNC ^ 1 << a ^ 1 << b)[0] == pg.SYNC
                                        for a in range(32) for b in range(a)), "")]
    soorten = [("schoon", {}, 20), ("op zijn kop, 44,1 kHz", dict(keer=True, fs=44100), 20),
               ("WebSDR", dict(websdr=True), 20), ("WebSDR, 20 dB", dict(websdr=True, snr=20), 19),
               ("klok 2000 ppm, 15 dB", dict(ppm=2000, snr=15), 19),
               ("WebSDR, 15 dB (ter informatie)", dict(websdr=True, snr=15), 0),
               ("10 dB (ter informatie)", dict(snr=10), 0)]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        taken = [ex.submit(geval, (n, b, k, e)) for n, k, e in soorten for b in pg.BAUDS]
        taken += [ex.submit(ruis, z) for z in range(4)]
        uitslag = vast + [t.result() for t in taken]
    for naam, ok, tekst in uitslag:
        print("ok  " if ok else "FOUT", naam, tekst)
    fout = sum(not u[1] for u in uitslag)
    print("alles geslaagd" if not fout else f"{fout} fout")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

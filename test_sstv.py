"""Test sstv_decoder.py met signalen van pySSTV (een onafhankelijke encoder).

    pip install pysstv
    python test_sstv.py            alle gevallen, parallel
    python test_sstv.py --wav M    schrijf testsignaal van mode M naar test_M.wav

Per geval wordt het gedecodeerde beeld vergeleken met het origineel: gemiddelde absolute
fout (MAE, 0-255) en correlatie. SNR is gemeten in 3 kHz bandbreedte (SSB).
"""
import os
import sys
import tempfile
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # de gevallen lopen al parallel
import numpy as np
from PIL import Image, ImageDraw
from pysstv import color

import sstv_decoder as sd

FS = 48000


def scottie(basis, scan):
    """pySSTV zendt Scottie met 1,5 ms te korte kleurlijnen en zonder de eerste sync;
    hier de timing van de Dayton-paper."""
    class Scottie(basis):
        SCAN = scan

        def gen_image_tuples(self):
            yield 1200, 9.0
            yield from super().gen_image_tuples()

        def before_channel(self, c):
            if c is color.Color.red:
                yield 1200, 9.0
            yield 1500, 1.5

        def after_channel(self, c):
            return []
    return Scottie


ENC = {"Martin M1": color.MartinM1, "Martin M2": color.MartinM2,
       "Scottie S1": scottie(color.ScottieS1, 138.24), "Scottie S2": scottie(color.ScottieS2, 88.064),
       "Scottie DX": scottie(color.ScottieDX, 345.6), "Robot 36": color.Robot36,
       "PD90": color.PD90, "PD120": color.PD120, "PD160": color.PD160, "PD180": color.PD180,
       "PD240": color.PD240}


def testbeeld(b, h):
    y, x = np.mgrid[0:h, 0:b]
    a = np.zeros((h, b, 3))
    a[..., 0] = 255 * x / b
    a[..., 1] = 255 * y / h
    a[..., 2] = 255 * (1 - x / b)
    balk = np.array([[255, 255, 255], [255, 255, 0], [0, 255, 255], [0, 255, 0], [255, 0, 255],
                     [255, 0, 0], [0, 0, 255], [0, 0, 0]])
    k = y < h // 4
    a[k] = balk[(x * 8 // b)[k]]
    im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.ellipse([b * .35, h * .35, b * .65, h * .85], outline="white", width=max(2, b // 100))
    d.line([0, h, b, h // 4], fill="yellow", width=max(2, b // 160))
    d.text((b * .4, h * .55), "PA0TEST", fill="white", font_size=h // 14)
    return im


class StudioYUV:
    """pySSTV gebruikt JPEG-YCbCr; SSTV volgens de Dayton-paper gebruikt 16-235."""

    def __init__(self, im):
        self.im = im

    def __getattr__(self, n):
        return getattr(self.im, n)

    def convert(self, soort):
        if soort != "YCbCr":
            return self.im.convert(soort)
        r, g, b = np.moveaxis(np.asarray(self.im, float), 2, 0) / 256
        yuv = np.stack([16 + 65.738 * r + 129.057 * g + 25.064 * b,
                        128 - 37.945 * r - 74.494 * g + 112.439 * b,
                        128 + 112.439 * r - 94.154 * g - 18.285 * b], axis=2)
        return Image.fromarray(np.rint(yuv).astype(np.uint8), "YCbCr")


def signaal(naam, afwijking=0.0, ppm=0.0, snr=None, zonder_vis=False, gat=None, blokjes=0,
            aanloop=1.0, zaad=1):
    """pySSTV levert (frequentie, ms); hier alleen de sinus, afwijkingen en ruis."""
    m, cls = sd.MODES[naam], ENC[naam]
    orig = testbeeld(m.breedte, m.hoogte)
    zend = orig.resize((cls.WIDTH, cls.HEIGHT), Image.BOX)
    enc = cls(zend if m.soort == "rgb" else StudioYUV(zend), FS, 16)
    f, ms = np.array(list(enc.gen_freq_bits()), float).T
    eind = np.cumsum(ms) * FS / 1000 * (1 + ppm * 1e-6)
    n = np.arange(int(eind[-1]))
    fr = f[np.searchsorted(eind, n, side="right")] + afwijking
    x = 0.3 * np.sin(2 * np.pi * np.cumsum(fr) / FS)
    if zonder_vis:                      # val halverwege lijn 20 in
        x = x[int((610 + 300 + 20.5 * m.lijn_ms) * FS / 1000):]
    if gat:                             # hapering: stuk audio kwijt
        i = int(gat[0] * len(x))
        x = np.delete(x, slice(i, i + int(gat[1] * FS)))
    if blokjes:                         # korte haperingen: stille blokjes van 128 monsters extra
        plek = np.random.default_rng(zaad).integers(FS, len(x), blokjes)
        x = np.insert(x, np.repeat(np.sort(plek), 128), 0.0)
    x = np.concatenate([np.zeros(int(aanloop * FS)), x, np.zeros(FS // 2)])
    if snr is not None:
        sigma = 0.3 / np.sqrt(2) / 10 ** (snr / 20) * np.sqrt(FS / 2 / 3000)
        x = x + np.random.default_rng(zaad).normal(0, sigma, len(x))
    return np.asarray(orig), x


def decodeer(x, forceer=None, fs=FS):
    klaar = []
    d = sd.SSTVDecoder(fs, lambda s, **g: klaar.append(g) if s == "klaar" else None)
    if forceer:
        d.forceer(forceer)
    for i in range(0, len(x), 4800):    # blokken zoals live
        d.verwerk(x[i:i + 4800])
    d.sluit()
    return klaar


def vergelijk(a, b):
    a, b = a.astype(float), b.astype(float)
    return np.abs(a - b).mean(), np.corrcoef(a.ravel(), b.ravel())[0, 1]


# (omschrijving, signaalopties, minimale correlatie)
GEVALLEN = [
    ("schoon", {}, 0.97),
    ("+90 Hz, +400 ppm, 20 dB", dict(afwijking=90, ppm=400, snr=20), 0.95),
    ("-120 Hz, -800 ppm, 10 dB", dict(afwijking=-120, ppm=-800, snr=10), 0.85),
    ("zonder VIS, +60 Hz, 20 dB", dict(zonder_vis=True, afwijking=60, ppm=200, snr=20), 0.94),
]


def geval(arg):
    naam, titel, opt, drempel = arg
    orig, x = signaal(naam, **opt)
    k = decodeer(x, naam if opt.get("zonder_vis") else None)
    if len(k) != 1 or k[0]["mode"] != naam:
        return naam, titel, False, f"{[(g['mode'], g['lijn']) for g in k]}"
    g, img = k[0], k[0]["img"]
    if opt.get("zonder_vis"):           # beeld begint later: zoek de verschoven rij
        n = 2 if sd.MODES[naam].soort == "pd" else 1
        rij = min(range(18 * n, 23 * n), key=lambda r: vergelijk(orig[r:-30], img[:len(orig) - r - 30])[0])
        orig, img = orig[rij:-30], img[:len(orig) - rij - 30]
    mae, r = vergelijk(orig, img)
    uit = Path("testresultaten")
    uit.mkdir(exist_ok=True)
    Image.fromarray(g["img"]).save(uit / f"{naam.replace(' ', '-')}_{[c[0] for c in GEVALLEN].index(titel) if titel in [c[0] for c in GEVALLEN] else 'blokjes' if opt.get('blokjes') else 'gat'}.png")
    return naam, titel, r >= drempel, (f"MAE {mae:5.1f}  r {r:.3f}  afstemfout {g['afwijking']:+7.1f} Hz  "
                                       f"scheef {g['scheef_ppm']:+7.1f} ppm  lijnen {g['lijn']} "
                                       f"sprongen {g['sprongen']}")


def ruis(zaad):
    """Vijf minuten ruis mag geen beeld opleveren."""
    k = decodeer(np.random.default_rng(zaad).normal(0, 0.1, FS * 300))
    return "ruis", f"5 min, zaad {zaad}", not k, f"{len(k)} valse starts"


def wav_dubbel(_):
    """Twee beelden achter elkaar in een stereo-WAV van 44,1 kHz, via de opdrachtregelroute."""
    global FS
    FS, oud = 44100, FS
    try:
        delen = [signaal(n, snr=25, afwijking=40) for n in ("Robot 36", "Martin M2")]
    finally:
        FS = oud
    x = np.concatenate([d[1] for d in delen])
    with tempfile.TemporaryDirectory() as t:
        pad = Path(t) / "dubbel.wav"
        schrijf_wav(pad, np.repeat(x[:, None], 2, axis=1), 44100)
        paden = sd.decodeer_wav(pad, uitmap=t)
        r = [vergelijk(d[0], np.asarray(Image.open(p)))[1] for d, p in zip(delen, paden)]
        namen = [p.name for p in paden]
    return "WAV", "2 beelden, 44,1 kHz", len(r) == 2 and min(r) > 0.95, f"r {np.round(r, 3)} {namen}"


def schrijf_wav(pad, x, fs):
    with wave.open(str(pad), "wb") as w:
        w.setnchannels(x.shape[1] if x.ndim == 2 else 1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    if "--wav" in sys.argv:
        naam = sys.argv[sys.argv.index("--wav") + 1]
        _, x = signaal(naam, afwijking=50, snr=25)
        schrijf_wav(f"test_{naam.replace(' ', '-')}.wav", x, FS)
        return
    werk = [(n, t, o, d) for t, o, d in GEVALLEN for n in ENC]
    werk += [(n, "hapering 0,13 s", dict(gat=(0.5, 0.13), snr=25), 0.80)
             for n in ("Martin M1", "Scottie S1", "Robot 36", "PD120")]
    werk += [(n, "25 blokjes van 2,7 ms", dict(blokjes=25, snr=25), 0.90)
             for n in ("Martin M1", "Martin M2", "Scottie S1", "Robot 36", "PD90", "PD120")]
    werk += [(n, "45 blokjes, 6 dB", dict(blokjes=45, snr=6), d)
             for n, d in (("Martin M1", 0.87), ("Martin M2", 0.86), ("Scottie S1", 0.87), ("Robot 36", 0.75))]
    fout = 0
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        taken = [ex.submit(ruis, z) for z in range(2)] + [ex.submit(wav_dubbel, 0)] + [ex.submit(geval, w) for w in werk]
        for t in taken:
            naam, titel, ok, tekst = t.result()
            fout += not ok
            print(f"{'ok  ' if ok else 'FOUT'} {naam:11} {titel:26} {tekst}", flush=True)
    print(f"{len(taken) - fout} van {len(taken)} geslaagd")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

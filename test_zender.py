"""Test sstv_zender.py: foto naar geluid, terug door de decoder, en vergelijken.

    python test_zender.py

De tonen worden ook vergeleken met pySSTV, een onafhankelijke encoder.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import sstv_zender as z
from sstv_decoder import MODES
from test_sstv import ENC, StudioYUV, decodeer, testbeeld, vergelijk


def rondreis(arg):
    naam, fs, vox, snr = arg
    m = MODES[naam]
    beeld = z.maak_beeld(testbeeld(1000, 800), m, "PA0TEST", "Groeten uit Nederland")
    x = 0.5 * z.maak_geluid(beeld, m, fs, vox)
    lengte = abs(len(x) / fs - 0.6 - z.duur(m, vox)) < 0.02
    if snr:
        x = x + np.random.default_rng(1).normal(0, 0.5 / 2 ** .5 / 10 ** (snr / 20) * (fs / 6000) ** .5, len(x))
    k = decodeer(x, fs=fs)
    titel = f"{fs} Hz{', VOX' if vox else ''}{f', {snr} dB' if snr else ''}"
    if len(k) != 1 or k[0]["mode"] != naam or k[0]["lijn"] != m.lijnen:
        return naam, titel, False, str([(g["mode"], g["lijn"]) for g in k])
    mae, r = vergelijk(np.asarray(beeld), k[0]["img"])
    return naam, titel, lengte and r > (0.95 if not snr else 0.9), (
        f"MAE {mae:.1f}  r {r:.3f}  {k[0]['afwijking']:+.1f} Hz  {k[0]['scheef_ppm']:+.1f} ppm")


def tegen_pysstv(naam):
    """Frequentieverloop van beide encoders op dezelfde tijdstippen."""
    m, cls = MODES[naam], ENC[naam]
    beeld = z.maak_beeld(testbeeld(1000, 800), m)
    if beeld.size != (cls.WIDTH, cls.HEIGHT):
        beeld = beeld.resize((cls.WIDTH, cls.HEIGHT)).resize(beeld.size, 0)
    klein = beeld.resize((cls.WIDTH, cls.HEIGHT), 0)
    f1, d1 = z.tonen(beeld, m)
    f2, d2 = np.array(list(cls(klein if m.soort == "rgb" else StudioYUV(klein), 48000, 16).gen_freq_bits()), float).T
    e1, e2 = np.cumsum(d1), np.cumsum(d2)
    t = np.arange(0.05, min(e1[-1], e2[-1]), 0.1)
    v = np.abs(f1[np.searchsorted(e1, t)] - f2[np.searchsorted(e2, t)])
    ok = abs(e1[-1] - e2[-1]) < 12 and np.median(v) < 8
    return naam, "tegen pySSTV", ok, f"duur {e1[-1]:.1f} / {e2[-1]:.1f} ms, verschil mediaan {np.median(v):.1f} Hz"


def main():
    werk = [(rondreis, (n, 48000, False, None)) for n in MODES]
    werk += [(rondreis, (n, 44100, True, 15)) for n in ("Martin M1", "Scottie S1", "Robot 36", "PD120")]
    werk += [(tegen_pysstv, n) for n in MODES]
    fout = 0
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        for t in [ex.submit(f, a) for f, a in werk]:
            naam, titel, ok, tekst = t.result()
            fout += not ok
            print(f"{'ok  ' if ok else 'FOUT'} {naam:11} {titel:22} {tekst}", flush=True)
    print(f"{len(werk) - fout} van {len(werk)} geslaagd")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

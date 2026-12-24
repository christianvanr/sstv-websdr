#!/usr/bin/env python3
"""Analyseert een opname: spectrogram, kenmerken en een poging met elke decoder.

    python analyse.py opnames\\opname_....wav

Schrijft een spectrogram (PNG) naast de opname en een verslag op het scherm.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sstv_decoder import lees_wav


def spectrogram(x, fs, pad, fmax=6000):
    n = 1024
    stap = max(n // 4, len(x) // 1800)
    vensters = np.lib.stride_tricks.sliding_window_view(x, n)[::stap] * np.hanning(n)
    s = 20 * np.log10(np.abs(np.fft.rfft(vensters, axis=1)) + 1e-9)
    s = s[:, : int(fmax / fs * n)]
    lo, hi = np.percentile(s, 5), np.percentile(s, 99.7)
    v = np.clip((s - lo) / (hi - lo + 1e-9), 0, 1)
    kleur = np.stack([np.clip(2.5 * v - 1.2, 0, 1), np.clip(2.2 * v - 0.4, 0, 1) * (v < 0.95) + (v >= 0.95),
                      np.clip(1.6 * v, 0, 1) * (v < 0.6) + np.clip(2 - 2 * v, 0, 1) * (v >= 0.6)], axis=2)
    im = Image.fromarray((kleur[:, ::-1].transpose(1, 0, 2) * 255).astype(np.uint8))
    im = im.resize((max(600, min(1800, im.width)), 400))
    k = Image.new("RGB", (im.width + 50, im.height + 24), "white")
    k.paste(im, (50, 0))
    d = ImageDraw.Draw(k)
    for f in range(0, fmax + 1, 1000):
        y = im.height - f / fmax * im.height
        d.line([(44, y), (50, y)], fill="black")
        d.text((2, max(0, y - 6)), f"{f} Hz", fill="black")
    duur = len(x) / fs
    for i in range(6):
        t = duur * i / 5
        d.text((50 + i / 5 * (im.width - 30), im.height + 6), f"{t:.1f} s", fill="black")
    k.save(pad)


def kenmerken(x, fs):
    uit = []
    duur = len(x) / fs
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
    uit.append(f"Duur {duur:.1f} s, {fs} Hz, gemiddeld niveau {rms:.0f} dBFS, piek "
               f"{20 * np.log10(np.abs(x).max() + 1e-9):.0f} dBFS")
    # momenten met signaal: blokken van 20 ms die duidelijk boven het rustniveau uitkomen
    b = int(fs * 0.02)
    e = 10 * np.log10(np.mean(x[: len(x) // b * b].reshape(-1, b) ** 2, axis=1) + 1e-12)
    rust = np.percentile(e, 20)
    aan = e > rust + 6
    if aan.any() and not aan.all():
        wissel = np.flatnonzero(np.diff(aan.astype(int)))
        stukken = np.split(np.arange(len(aan)), wissel + 1)
        sal = [(s[0] * 0.02, len(s) * 0.02) for s in stukken if aan[s[0]] and len(s) >= 3]
        if sal:
            lengtes = sorted(round(l, 2) for _, l in sal)
            uit.append(f"{len(sal)} uitzending(en) boven de ruis; duur van {lengtes[0]} tot {lengtes[-1]} s"
                       + (f", gemiddeld om de {np.mean(np.diff([t for t, _ in sal])):.1f} s" if len(sal) > 2 else ""))
    else:
        uit.append("Geen duidelijke pauzes: continu signaal of continu ruis.")
    # spectrum van de luidste momenten
    deel = x[: len(aan) * b][np.repeat(aan, b)] if aan.any() and not aan.all() else x
    n = 8192
    if len(deel) >= n:
        w = np.lib.stride_tricks.sliding_window_view(deel, n)[:: n // 2] * np.hanning(n)
        p = (np.abs(np.fft.rfft(w, axis=1)) ** 2).mean(axis=0)
        f = np.fft.rfftfreq(n, 1 / fs)
        k = (f > 100) & (f < 8000)
        p, f = p[k], f[k]
        tot = np.cumsum(p) / p.sum()
        uit.append(f"90% van het vermogen tussen {f[np.searchsorted(tot, 0.05)]:.0f} en "
                   f"{f[np.searchsorted(tot, 0.95)]:.0f} Hz")
        db = 10 * np.log10(p + 1e-20)
        pieken = [i for i in range(2, len(db) - 2) if db[i] == db[i - 2:i + 3].max() and db[i] > np.median(db) + 15]
        pieken = sorted(pieken, key=lambda i: -db[i])[:6]
        if pieken:
            uit.append("Duidelijke tonen bij " + ", ".join(f"{f[i]:.0f} Hz" for i in sorted(pieken)))
    return uit


def decoders(pad):
    import dstar_decoder
    import packet_decoder
    import page_decoder
    import sstv_decoder
    uit = []
    for naam, maak in (("APRS/packet", packet_decoder.decodeer_wav), ("POCSAG/page", page_decoder.decodeer_wav),
                       ("D-STAR", dstar_decoder.decodeer_wav),
                       ("SSTV", sstv_decoder.decodeer_wav)):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()) as tekst:
            r = maak(pad, uitmap=t) if naam != "SSTV" else maak(pad, None, t)
            gevonden = len(r)
        regels = [r for r in tekst.getvalue().splitlines() if r.strip()]
        if gevonden:
            uit.append(f"{naam}: {gevonden} gevonden")
            uit += ["    " + r for r in regels[:12]]
        else:
            uit.append(f"{naam}: niets")
    return uit


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pad = Path(sys.argv[1])
    fs, x = lees_wav(pad)
    x = x - x.mean()
    png = pad.with_suffix(".png")
    spectrogram(x, fs, png)
    print(f"== {pad.name}")
    for r in kenmerken(x, fs) + decoders(pad):
        print(r)
    print(f"Spectrogram: {png}")


if __name__ == "__main__":
    main()

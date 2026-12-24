"""Test alles_decoder.py: herkent hij elk signaal, ook na omschakelen, en verzint hij niets?

    python test_alles.py

Gebruikt de signalen van de andere tests (nodig: pysstv). Staan er opnames van echte SSTV-beelden in
`ontvangen`, dan worden die ook zonder hun begin geprobeerd.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import alles_decoder as al

FS = 48000


def signaal(naam, zaad=1):
    rng = np.random.default_rng(zaad)
    if naam == "packet":
        import test_packet as t
        return t.reeks(10, snr=15)[0]
    if naam == "page":
        import test_page as t
        return np.concatenate([t.audio(t.bitstroom(t.BERICHTEN), 1200, snr=20, websdr=True, zaad=i) for i in (1, 2)])
    if naam == "dstar":
        import test_dstar as t
        return t.audio(t.bitstroom(5, rng=rng), rng=rng, websdr=True)
    if naam == "fax":
        import test_fax as t
        return t.uitzending(t.testbeeld(1809, 80), snr=20)
    if naam == "cw":
        import test_cw as t
        return t.maak(20, snr=10, websdr=True, zaad=zaad)[:FS * 40]
    if naam == "ft8":
        import test_ft8 as t
        lijst = [(1 + 15 * r, 500 + 300 * i, -8, t.pak(b)) for r in (0, 1) for i, b in enumerate(t.BERICHTEN[:6])]
        return t.stroom(lijst, FS, 31, zaad=zaad) * 3
    if naam == "spraak":                         # klinkers met wisselende toonhoogte, in lettergrepen
        n = FS * 60
        t = np.arange(n) / FS
        f0 = 120 + 30 * np.sin(2 * np.pi * 0.4 * t) + 15 * np.sin(2 * np.pi * 1.7 * t)
        fase = 2 * np.pi * np.cumsum(f0) / FS
        form = 500 + 250 * np.sin(2 * np.pi * 1.1 * t)
        x = sum(np.sin(k * fase) * np.exp(-((k * f0 - form) / 300) ** 2) for k in range(1, 20))
        return 0.3 * x * (np.sin(2 * np.pi * 2.3 * t) > -0.3) + rng.normal(0, 0.005, n)
    if naam == "smalle ruis":
        f = np.fft.rfftfreq(FS * 60, 1 / FS)
        return np.fft.irfft(np.fft.rfft(rng.normal(0, 0.3, FS * 60)) * ((f > 500) & (f < 900)))
    if naam == "toon":
        return 0.2 * np.sin(2 * np.pi * 1200 * np.arange(FS * 60) / FS) + rng.normal(0, 0.005, FS * 60)
    if naam == "ruis":
        return rng.normal(0, 0.1, FS * 120)
    return sstv(naam)


def sstv(mode, snr=20):
    import test_sstv as t
    m = al.MODES[mode]
    im = t.testbeeld(m.breedte, m.hoogte)
    if m.soort != "rgb":
        im = t.StudioYUV(im)
    x = np.fromiter(t.ENC[mode](im, FS, 16).gen_samples(), float) / 32768 * 0.5
    return x + np.random.default_rng(7).normal(0, 0.5 / np.sqrt(2) / 10 ** (snr / 20) * np.sqrt(FS / 6000), len(x))


def soorten(uit):
    return {s for s, _ in uit}


def t_enkel(naam):
    s = "sstv" if naam in al.MODES else naam
    uit = al.decodeer(signaal(naam), FS)
    return f"herkent {naam}", soorten(uit) == {s}, f"{len(uit)} meldingen: {', '.join(sorted(soorten(uit)))}"


def t_niets(naam):
    uit = al.decodeer(signaal(naam), FS)
    return f"verzint niets bij {naam}", not uit, str([(s, str(g)[:80]) for s, g in uit]) if uit else ""


def t_midden(mode):
    """Begint 30% ver in het beeld, dus zonder VIS-code; hooguit een minuut."""
    x = sstv(mode)
    uit = al.decodeer(np.concatenate([np.random.default_rng(2).normal(0, 0.02, FS * 5), x[int(len(x) * 0.3):][:FS * 60]]), FS)
    klaar = [g for s, g in uit if s == "sstv" and g["wat"] == "klaar"]
    ok = soorten(uit) == {"sstv"} and len(klaar) == 1 and klaar[0]["mode"] == mode
    return f"midden in {mode}", ok, "; ".join(f"{g['mode']} {g['lijn']}/{g['totaal']} lijnen" for g in klaar) or "niets"


def t_schakel(volgorde):
    """Zonder pauze van het ene naar het andere signaal, zoals bij het verdraaien van de WebSDR."""
    delen = []
    for n in volgorde:
        x = signaal(n)
        if n in al.MODES:
            x = x[:FS * 50]                      # weggedraaid voordat het beeld klaar is
        delen.append(x / np.sqrt(np.mean(x ** 2)) * 0.1)
    uit = al.decodeer(np.concatenate(delen), FS)
    wil = {"sstv" if n in al.MODES else n for n in volgorde}
    beelden = [g["mode"] for s, g in uit if s == "sstv" and g["wat"] == "start"]
    ok = soorten(uit) == wil and beelden == [n for n in volgorde if n in al.MODES]
    return "omschakelen " + " > ".join(volgorde), ok, ", ".join(sorted(soorten(uit))) + f", beelden {beelden}"


def t_kenmerk(_):
    """Een morse-roepnaam tussen FM-ruis en stilte, zoals een repeater die zendt."""
    import test_cw as t
    r = np.random.default_rng(3)
    x = np.concatenate([r.normal(0, 0.2, FS * 6), t.seinen("DE PI1DFT", 18, toon=800) * 0.2, r.normal(0, 0.2, FS * 6)])
    uit = al.decodeer(x, FS)
    tekst = uit[0][1] if soorten(uit) == {"cw"} else ""
    return "morse-roepnaam van een repeater", "PI1DFT" in tekst, repr(tekst) + " " + str(soorten(uit))


def t_ruisrand(_):
    """Na wegdraaien hoort er geen ruis onder het beeld te staan."""
    x = sstv("Martin M1")[:FS * 40]
    uit = al.decodeer(np.concatenate([x, np.random.default_rng(4).normal(0, 0.1, FS * 30)]), FS)
    g = next(g for s, g in uit if s == "sstv" and g["wat"] == "klaar")
    echt = (40 - 0.91) / 0.446446                # lijnen in het signaal, na de begincode
    return "geen ruis na wegdraaien", echt - 8 < g["lijn"] < echt + 8 and not g["img"][g["lijn"]:].any(), f"{g['lijn']} van {echt:.0f} lijnen"


def t_twijfel(_):
    """Een los FT8-bericht midden in een beeld is verzonnen; twee kort na elkaar zijn echt."""
    from types import SimpleNamespace as B
    uit = []
    d = al.AllesDecoder(FS, lambda s, g: uit.append(g.begin))
    d.beelden = [[100, 200]]
    for t in (50, 120, 160, 165, 180, 190, 210):
        d._ft8(B(begin=t))
    d.stop()
    return "los FT8-bericht in een beeld", uit == [50, 160, 165, 180, 190, 210], str(uit)


def t_echt(pad):
    fs, x = al.lees_wav(pad)
    wil = pad.stem.split("_")[3].replace("-", " ")
    uit = al.decodeer(x[fs * 30:fs * 90], fs)
    start = [g["mode"] for s, g in uit if s == "sstv" and g["wat"] == "start"]
    return f"echte opname zonder begin {pad.stem}", wil in start and soorten(uit) == {"sstv"}, f"{start} {soorten(uit)}"


def main():
    taken = [(t_schakel, v) for v in (("ft8", "Martin M1", "packet", "cw"), ("fax", "Scottie S1", "ft8", "dstar"),
                                      ("cw", "page", "Robot 36", "fax"), ("dstar", "PD120", "cw", "ft8", "page"))]
    taken += [(t_midden, m) for m in al.MODES]
    taken += [(t_enkel, n) for n in ("packet", "page", "dstar", "fax", "cw", "ft8", "Martin M1", "Robot 36")]
    taken += [(t_niets, n) for n in ("ruis", "smalle ruis", "toon", "spraak")] + [(t_kenmerk, 0), (t_twijfel, 0), (t_ruisrand, 0)]
    echt = sorted(Path(al.UITVOERMAP).glob("sstv_*_[MS]*-[MS]1.wav"), key=lambda p: -p.stat().st_size)[:6]
    taken += [(t_echt, p) for p in echt]
    fout = 0
    with ProcessPoolExecutor(max(1, min(11, (os.cpu_count() or 2) * 2 // 3))) as ex:
        for r in [ex.submit(f, a) for f, a in taken]:
            naam, ok, tekst = r.result()
            fout += not ok
            print("ok  " if ok else "FOUT", naam, "-", tekst, flush=True)
    print("alles geslaagd" if not fout else f"{fout} fout")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

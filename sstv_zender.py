#!/usr/bin/env python3
"""Maakt van een foto een SSTV-geluid: afspelen naar een zender, of bewaren als WAV.

    python sstv_zender.py                                   venster
    python sstv_zender.py foto.jpg --wav uit.wav --mode "Martin M1" --roepnaam PA0ABC

De modes en hun tijden komen uit sstv_decoder.py, dus zender en ontvanger gebruiken dezelfde.
"""
from __future__ import annotations

import argparse
import os
import queue
import re
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from sstv_decoder import MODES, schrijf_wav

ZENDMAP = Path(__file__).resolve().parent / "verzenden"
VOX = [(f, 100.0) for f in (1900, 1500, 1900, 1500, 2300, 1500, 2300, 1500)]


# --------------------------------------------------------------------------- beeld

def _schrijf(d, tekst, b, h, onder):
    """Tekst met zwarte rand, zo groot mogelijk maar niet breder dan het beeld."""
    if not tekst:
        return
    maat = max(10, h // 8)
    while True:
        try:
            font = ImageFont.truetype("arialbd.ttf", maat)
        except OSError:
            font = ImageFont.load_default(maat)
        rand = max(1, maat // 12)
        l, t, r, o = d.textbbox((0, 0), tekst, font=font, stroke_width=rand)
        if r - l <= b * 0.96 or maat <= 8:
            break
        maat -= 1
    y = h - (o - t) - h // 40 if onder else h // 40
    d.text(((b - (r - l)) / 2 - l, y - t), tekst, font=font, fill="white",
           stroke_width=rand, stroke_fill="black")


def maak_beeld(foto, mode, roepnaam="", tekst="", hele_foto=False):
    """De foto op maat van de mode, precies zoals hij verzonden wordt."""
    maat = (mode.breedte, mode.hoogte)
    foto = ImageOps.exif_transpose(foto)
    if foto.mode in ("RGBA", "LA", "P", "PA"):       # doorzichtig wordt wit
        foto = foto.convert("RGBA")
        foto = Image.alpha_composite(Image.new("RGBA", foto.size, "white"), foto)
    foto = foto.convert("RGB")
    im = (ImageOps.pad if hele_foto else ImageOps.fit)(foto, maat, Image.LANCZOS)
    d = ImageDraw.Draw(im)
    _schrijf(d, roepnaam.strip(), *maat, onder=False)
    _schrijf(d, tekst.strip(), *maat, onder=True)
    return im


def rgb_naar_yuv(rgb):
    """Omgekeerde van yuv_naar_rgb in de decoder (Y 16-235)."""
    r, g, b = np.moveaxis(np.asarray(rgb, float), 2, 0) / 256
    return (16 + 65.738 * r + 129.057 * g + 25.064 * b,
            128 + 112.439 * r - 94.154 * g - 18.285 * b,
            128 - 37.945 * r - 74.494 * g + 112.439 * b)


# --------------------------------------------------------------------------- signaal

def tonen(beeld, mode, vox=False):
    """(frequenties in Hz, duren in ms) van de hele uitzending, inclusief VIS-code."""
    f, ms = [], []

    def toon(freq, duur):
        f.append(np.array([freq], float))
        ms.append(np.array([duur], float))

    def scan(rij, duur):
        f.append(1500 + 800 * np.clip(rij, 0, 255) / 255)
        ms.append(np.full(len(rij), duur / len(rij)))

    for t in VOX if vox else ():
        toon(*t)
    toon(1900, 300), toon(1200, 10), toon(1900, 300), toon(1200, 30)
    bits = [mode.vis >> i & 1 for i in range(7)]
    for bit in bits + [sum(bits) % 2]:
        toon(1100 if bit else 1300, 30)
    toon(1200, 30)

    a = np.asarray(beeld, float)
    if mode.soort == "rgb":
        vlak = {"R": a[..., 0], "G": a[..., 1], "B": a[..., 2]}
    else:                                            # twee beeldregels delen hun kleur
        y, ry, by = rgb_naar_yuv(a)
        ry, by = (np.add(k[0::2], k[1::2]) / 2 for k in (ry, by))
        vlak = {"Y0": y[0::2], "Y1": y[1::2], "RY": ry, "BY": by}

    if mode.sync_begin:                              # Scottie: extra sync voor de eerste lijn
        toon(1200, mode.sync_ms)
    # kanalen staan t.o.v. het begin van de sync; hier op volgorde binnen de lijn
    delen = sorted([(mode.sync_begin, mode.sync_ms, None)]
                   + [(mode.sync_begin + b, d, c) for c, b, d in mode.kanalen])
    for k in range(mode.lijnen):
        nu = 0.0
        for begin, duur, kanaal in delen:
            if begin - nu > 1e-9:
                if kanaal == "C":                    # Robot 36: 1500 = R-Y, 2300 = B-Y
                    toon(2300 if k % 2 else 1500, 4.5)
                    toon(1900, begin - nu - 4.5)
                else:
                    toon(1500, begin - nu)
            if kanaal is None:
                toon(1200, duur)
            elif kanaal == "C":
                scan(vlak["BY" if k % 2 else "RY"][k // 2], duur)
            elif kanaal == "Y":
                scan(y[k], duur)
            else:
                scan(vlak[kanaal][k], duur)
            nu = begin + duur
        if mode.lijn_ms - nu > 1e-9:
            toon(1500, mode.lijn_ms - nu)
    return np.concatenate(f), np.concatenate(ms)


def maak_geluid(beeld, mode, fs=48000, vox=False):
    """Geluid met doorlopende fase, sterkte 1, met 0,3 s stilte eromheen."""
    f, ms = tonen(beeld, mode, vox)
    eind = np.cumsum(ms) * fs / 1000
    n = int(eind[-1])
    # fase op elk monster: exact opgeteld over de tonen, dus zonder afrondingsfout per pixel
    fase = np.interp(np.arange(n), np.concatenate([[0], eind]),
                     np.concatenate([[0], np.cumsum(f * ms / 1000)]))
    x = np.sin(2 * np.pi * fase).astype(np.float32)
    r = int(0.005 * fs)
    x[:r] *= np.linspace(0, 1, r, dtype=np.float32)
    x[-r:] *= np.linspace(1, 0, r, dtype=np.float32)
    stil = np.zeros(int(0.3 * fs), np.float32)
    return np.concatenate([stil, x, stil])


def duur(mode, vox=False):
    return 0.91 + 0.8 * vox + (mode.lijnen * mode.lijn_ms + (mode.sync_ms if mode.sync_begin else 0)) / 1000


# --------------------------------------------------------------------------- afspelen

def uitvoer_apparaten():
    """[(naam, info)] van de WASAPI-uitvoer, de standaarduitvoer eerst."""
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    try:
        api = p.get_host_api_info_by_type(pa.paWASAPI)
        std = api["defaultOutputDevice"]
        uit = [d for d in map(p.get_device_info_by_index, range(p.get_device_count()))
               if d["hostApi"] == api["index"] and d["maxOutputChannels"] > 0]
        uit.sort(key=lambda d: d["index"] != std)
        return [(d["name"] + (" (standaard)" if d["index"] == std else ""), d) for d in uit]
    finally:
        p.terminate()


def speel(x, info, stop, sterkte=lambda: 0.5, voortgang=lambda deel: None):
    """Speelt x af tot het einde of tot `stop`. Geeft True als alles gespeeld is."""
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    try:
        fs, kan = int(info["defaultSampleRate"]), int(info["maxOutputChannels"])
        s = p.open(format=pa.paFloat32, channels=kan, rate=fs, output=True,
                   output_device_index=info["index"], frames_per_buffer=fs // 20)
        try:
            blok = fs // 20
            for i in range(0, len(x), blok):
                if stop.is_set():
                    return False
                b = x[i:i + blok] * np.float32(sterkte())
                s.write(np.repeat(b[:, None], kan, axis=1).astype(np.float32).tobytes())
                voortgang(min(1.0, (i + blok) / len(x)))
            s.stop_stream()                          # speelt de buffer leeg
            return True
        finally:
            s.close()
    finally:
        p.terminate()


# --------------------------------------------------------------------------- venster

class Venster:
    def __init__(self, foto=None, map_=ZENDMAP):
        import tkinter as tk
        from tkinter import ttk
        self.map = Path(map_)
        self.foto, self.naam, self.beeld = None, "", None
        self.meldingen, self.stopvlag, self.draad = queue.Queue(), threading.Event(), None
        self.root = r = tk.Tk()
        s = r.winfo_fpixels("1i") / 96
        self.kijk = (int(480 * s), int(384 * s))
        r.title("SSTV verzenden")
        r.resizable(False, False)
        r.protocol("WM_DELETE_WINDOW", self.sluit)
        f = ttk.Frame(r, padding=12)
        f.pack(fill="both")
        self.doek = tk.Canvas(f, width=self.kijk[0], height=self.kijk[1], bg="#202020", highlightthickness=0)
        self.doek.grid(row=0, column=0, columnspan=4, pady=(0, 8))

        def label(rij, tekst):
            ttk.Label(f, text=tekst).grid(row=rij, column=0, sticky="w", pady=2, padx=(0, 8))

        label(1, "Foto:")
        self.kies = ttk.Button(f, text="Foto openen…", command=self.open_foto)
        self.kies.grid(row=1, column=1, sticky="w")
        self.hele = tk.BooleanVar(r, False)
        self.heel = ttk.Checkbutton(f, text="Hele foto, met zwarte randen", variable=self.hele, command=self.ververs)
        self.heel.grid(row=1, column=2, columnspan=2, sticky="w")
        label(2, "Mode:")
        self.modes = list(MODES)
        self.mode = ttk.Combobox(f, state="readonly", width=24,
                                 values=[f"{m.naam} ({self._tijd(duur(m))})" for m in MODES.values()])
        self.mode.current(0)
        self.mode.grid(row=2, column=1, sticky="w")
        self.mode.bind("<<ComboboxSelected>>", lambda e: self.ververs())
        self.vox = tk.BooleanVar(r, False)
        self.voxknop = ttk.Checkbutton(f, text="Begintoon voor VOX", variable=self.vox)
        self.voxknop.grid(row=2, column=2, columnspan=2, sticky="w")
        self.roep, self.tekst = tk.StringVar(r), tk.StringVar(r)
        label(3, "Roepnaam (boven):")
        self.v_roep = ttk.Entry(f, textvariable=self.roep, width=26)
        self.v_roep.grid(row=3, column=1, sticky="w")
        label(4, "Tekst (onder):")
        self.v_tekst = ttk.Entry(f, textvariable=self.tekst)
        self.v_tekst.grid(row=4, column=1, columnspan=3, sticky="ew")
        for v in (self.roep, self.tekst):
            v.trace_add("write", lambda *_: self.ververs())
        label(5, "Afspelen op:")
        self.apparaat = ttk.Combobox(f, state="readonly")
        self.apparaat.grid(row=5, column=1, columnspan=3, sticky="ew", pady=2)
        label(6, "Sterkte:")
        self.volume = 0.3
        self.schuif = ttk.Scale(f, from_=1, to=100, command=self._volume)
        self.schuif.grid(row=6, column=1, columnspan=2, sticky="ew")
        self.vol = ttk.Label(f, width=6)
        self.vol.grid(row=6, column=3, sticky="w", padx=6)
        self.schuif.set(30)
        k = ttk.Frame(f)
        k.grid(row=7, column=0, columnspan=4, sticky="ew", pady=(10, 4))
        self.knop = ttk.Button(k, text="▶ Afspelen", command=self.start_stop, state="disabled")
        self.knop.pack(side="left")
        self.wav = ttk.Button(k, text="Bewaar als WAV", command=self.bewaar_wav, state="disabled")
        self.wav.pack(side="left", padx=6)
        ttk.Button(k, text="Map openen", command=self.open_map).pack(side="right")
        self.balk = ttk.Progressbar(f, maximum=1)
        self.balk.grid(row=8, column=0, columnspan=4, sticky="ew", pady=4)
        self.status = ttk.Label(f, text="Open een foto.", wraplength=self.kijk[0])
        self.status.grid(row=9, column=0, columnspan=4, sticky="w")
        try:
            self.apparaten = uitvoer_apparaten()
        except (ImportError, OSError) as e:
            self.apparaten = []
            self.status["text"] = f"Geen audio-uitvoer ({e}). Bewaren als WAV kan wel."
        self.apparaat["values"] = [a[0] for a in self.apparaten]
        if self.apparaten:
            self.apparaat.current(0)
        if foto:
            self.laad(foto)
        self.timer = r.after(100, self.werk_bij)

    @staticmethod
    def _tijd(s):
        return f"{int(s) // 60}:{int(s) % 60:02d}"

    def _volume(self, v):
        self.volume = float(v) / 100
        self.vol["text"] = f"{float(v):.0f}%"

    def _mode(self):
        return MODES[self.modes[self.mode.current()]]

    def open_foto(self):
        from tkinter import filedialog
        pad = filedialog.askopenfilename(parent=self.root, title="Foto kiezen", filetypes=[
            ("Foto's", "*.jpg *.jpeg *.png *.bmp *.gif *.webp *.tif *.tiff"), ("Alle bestanden", "*.*")])
        if pad:
            self.laad(pad)

    def laad(self, pad):
        try:
            with Image.open(pad) as im:
                im.load()
                self.foto = ImageOps.exif_transpose(im)
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            self.status["text"] = f"Deze foto kan ik niet openen: {e}"
            return
        self.naam = Path(pad).stem
        self.status["text"] = "Zo wordt het beeld verzonden."
        self.wav["state"] = "normal"
        self.knop["state"] = "normal" if self.apparaten else "disabled"
        self.ververs()

    def ververs(self):
        if self.foto is None:
            return
        from PIL import ImageTk
        self.beeld = maak_beeld(self.foto, self._mode(), self.roep.get(), self.tekst.get(), self.hele.get())
        self.tk_beeld = ImageTk.PhotoImage(ImageOps.contain(self.beeld, self.kijk))
        self.doek.delete("all")
        self.doek.create_image(self.kijk[0] // 2, self.kijk[1] // 2, image=self.tk_beeld)

    def open_map(self):
        self.map.mkdir(parents=True, exist_ok=True)
        os.startfile(self.map)

    def _bezig(self, aan):
        self.knop["text"] = "■ Stoppen" if aan else "▶ Afspelen"
        self.knop["state"] = "normal" if self.apparaten else "disabled"
        for w in (self.kies, self.heel, self.voxknop, self.v_roep, self.v_tekst, self.wav):
            w["state"] = "disabled" if aan else "normal"
        for w in (self.mode, self.apparaat):
            w["state"] = "disabled" if aan else "readonly"

    def start_stop(self):
        if self.draad:
            self.stopvlag.set()
            return
        info = self.apparaten[self.apparaat.current()][1]
        self._begin(self._speel, info)
        self.status["text"] = f"Speelt af in {self._mode().naam}…"

    def bewaar_wav(self):
        naam = re.sub(r"[^\w-]+", "-", self.naam).strip("-")[:40]
        pad = self.map / f"sstv_{datetime.now():%Y-%m-%d_%H%M%S}_{self._mode().naam.replace(' ', '-')}_{naam}.wav"
        self._begin(self._bewaar, pad)
        self.knop["state"] = "disabled"
        self.status["text"] = "Geluid maken…"

    def _begin(self, doel, *arg):
        self.stopvlag.clear()
        self._bezig(True)
        self.draad = threading.Thread(target=self._veilig, daemon=True,
                                      args=(doel, self.beeld, self._mode(), self.vox.get(), *arg))
        self.draad.start()

    def _veilig(self, doel, *arg):
        try:
            tekst = doel(*arg)
        except Exception as e:                       # tonen in plaats van stil stoppen
            tekst = f"Fout: {type(e).__name__}: {e}"
        self.meldingen.put(("klaar", tekst))

    def _speel(self, beeld, mode, vox, info):
        x = maak_geluid(beeld, mode, int(info["defaultSampleRate"]), vox)
        heel = speel(x, info, self.stopvlag, lambda: self.volume, lambda d: self.meldingen.put(("deel", d)))
        return "Klaar, het hele beeld is afgespeeld." if heel else "Gestopt."

    def _bewaar(self, beeld, mode, vox, pad):
        pad.parent.mkdir(parents=True, exist_ok=True)
        schrijf_wav(pad, 0.8 * maak_geluid(beeld, mode, 48000, vox), 48000)
        return f"Bewaard: {pad.name}"

    def werk_bij(self):
        while not self.meldingen.empty():
            soort, g = self.meldingen.get()
            if soort == "deel":
                self.balk["value"] = g
            else:
                self.draad = None
                self.balk["value"] = 0
                self._bezig(False)
                self.status["text"] = g
        self.timer = self.root.after(100, self.werk_bij)

    def sluit(self):
        self.stopvlag.set()
        if self.draad:
            self.draad.join(timeout=3)
        self.root.after_cancel(self.timer)
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="Foto naar SSTV-geluid")
    ap.add_argument("foto", nargs="?", help="de foto")
    ap.add_argument("--wav", type=Path, help="schrijf dit WAV-bestand, zonder venster")
    ap.add_argument("--mode", choices=list(MODES), default="Martin M1")
    ap.add_argument("--roepnaam", default="")
    ap.add_argument("--tekst", default="")
    ap.add_argument("--vox", action="store_true", help="begintoon voor VOX")
    a = ap.parse_args()
    if a.wav:
        if not a.foto:
            ap.error("geef een foto op")
        m = MODES[a.mode]
        with Image.open(a.foto) as im:
            schrijf_wav(a.wav, 0.8 * maak_geluid(maak_beeld(im, m, a.roepnaam, a.tekst), m, vox=a.vox), 48000)
        print(f"{a.wav} ({duur(m, a.vox):.0f} s)")
        return
    try:                                             # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster(a.foto).root.mainloop()


if __name__ == "__main__":
    main()

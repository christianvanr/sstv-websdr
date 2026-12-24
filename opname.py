#!/usr/bin/env python3
"""Neemt de systeemaudio (bijv. een WebSDR in de browser) op als WAV-bestand.

    python opname.py

De bestanden komen in de map "opnames", met datum, tijd, frequentie en mode in de naam.
Analyseren: python analyse.py opnames\\<bestand>.wav
"""
from __future__ import annotations

import queue
import re
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from sstv_decoder import Opname, audio_apparaten

OPNAMEMAP = Path(__file__).resolve().parent / "opnames"
MAX_MINUTEN = 15


def bestandsnaam(frequentie, mode, tijd=None, map_=OPNAMEMAP):
    deel = lambda t: re.sub(r"[^0-9A-Za-z.,-]+", "", t.replace(" ", "-")).replace(",", ".")
    stukken = [f"opname_{(tijd or datetime.now()):%Y-%m-%d_%H%M%S}"]
    if deel(frequentie):
        stukken.append(deel(frequentie) + ("MHz" if not re.search("[A-Za-z]", deel(frequentie)) else ""))
    if deel(mode):
        stukken.append(deel(mode).upper())
    return Path(map_) / ("_".join(stukken) + ".wav")


class Schrijver:
    """Schrijft mono 16-bit WAV terwijl de opname loopt, zodat er niets in het geheugen blijft."""

    def __init__(self, pad, fs):
        pad.parent.mkdir(parents=True, exist_ok=True)
        self.pad, self.fs, self.n, self.piek, self.geknipt = pad, fs, 0, 0.0, 0
        self.w = wave.open(str(pad), "wb")
        self.w.setnchannels(1)
        self.w.setsampwidth(2)
        self.w.setframerate(fs)

    def schrijf(self, x):
        self.piek = max(self.piek, float(np.abs(x).max(initial=0)))
        self.geknipt += int((np.abs(x) >= 0.999).sum())
        self.w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        self.n += len(x)

    def sluit(self):
        self.w.close()
        return self.n / self.fs


class Venster:
    def __init__(self, map_=OPNAMEMAP):
        import tkinter as tk
        from tkinter import ttk
        self.map = Path(map_)
        self.rij, self.meldingen = queue.Queue(), queue.Queue()
        self.stopvlag, self.draad = threading.Event(), None
        self.root = r = tk.Tk()
        s = r.winfo_fpixels("1i") / 96
        r.title("Opname van de systeemaudio")
        r.resizable(False, False)
        r.protocol("WM_DELETE_WINDOW", self.sluit)
        f = ttk.Frame(r, padding=12)
        f.pack(fill="both")
        ttk.Label(f, text="Audio:").grid(row=0, column=0, sticky="w")
        self.apparaat = ttk.Combobox(f, state="readonly", width=52)
        self.apparaat.grid(row=0, column=1, columnspan=3, sticky="ew", pady=2)
        ttk.Label(f, text="Frequentie (MHz):").grid(row=1, column=0, sticky="w")
        self.freq = ttk.Entry(f, width=14)
        self.freq.grid(row=1, column=1, sticky="w", pady=2)
        ttk.Label(f, text="Mode:").grid(row=1, column=2, sticky="e", padx=(8, 4))
        self.mode = ttk.Combobox(f, width=8, values=["FM", "AM", "USB", "LSB", "CW"])
        self.mode.set("FM")
        self.mode.grid(row=1, column=3, sticky="w")
        self.knop = ttk.Button(f, text="● Opnemen", command=self.start_stop)
        self.knop.grid(row=2, column=0, sticky="w", pady=(10, 4))
        self.tijd = ttk.Label(f, text="0:00", font=("Segoe UI", 14, "bold"))
        self.tijd.grid(row=2, column=1, sticky="w", pady=(10, 4))
        ttk.Button(f, text="Map openen", command=self.open_map).grid(row=2, column=3, sticky="e", pady=(10, 4))
        ttk.Label(f, text="Niveau").grid(row=3, column=0, sticky="w")
        self.balk = ttk.Progressbar(f, maximum=60, length=int(260 * s))
        self.balk.grid(row=3, column=1, columnspan=2, sticky="w")
        self.niveau = ttk.Label(f, text="–", width=10)
        self.niveau.grid(row=3, column=3, sticky="w")
        self.status = ttk.Label(f, text="Stem af, vul de frequentie in en klik Opnemen.",
                                wraplength=int(470 * s))
        self.status.grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 0))
        try:
            self.apparaten = audio_apparaten()
        except (ImportError, OSError) as e:
            self.apparaten = []
            self.status["text"] = f"Geen audioapparaten ({e})."
            self.knop["state"] = "disabled"
        self.apparaat["values"] = [a[0] for a in self.apparaten]
        if self.apparaten:
            self.apparaat.current(0)
        self.begin = None
        self.timer = r.after(100, self.werk_bij)

    def open_map(self):
        import os
        self.map.mkdir(parents=True, exist_ok=True)
        os.startfile(self.map)

    def start_stop(self):
        if self.draad:
            self.stopvlag.set()
            return
        self.stopvlag.clear()
        info = self.apparaten[self.apparaat.current()][1]
        pad = bestandsnaam(self.freq.get(), self.mode.get(), map_=self.map)
        self.draad = threading.Thread(target=self._neem_op, args=(info, pad), daemon=True)
        self.draad.start()
        self.begin = time.time()
        self.knop["text"] = "■ Stoppen"
        self.apparaat["state"] = "disabled"
        self.status["text"] = f"Neemt op naar {pad.name}"

    def _neem_op(self, info, pad):
        schrijver = opname = None
        try:
            opname = Opname(info, self.rij)
            schrijver = Schrijver(pad, opname.fs)
            while not self.stopvlag.is_set() and schrijver.n < MAX_MINUTEN * 60 * opname.fs:
                try:
                    x = self.rij.get(timeout=0.2)
                except queue.Empty:
                    continue
                schrijver.schrijf(x)
                rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0
                self.meldingen.put(("niveau", 20 * np.log10(max(rms, 1e-6))))
            fout = None
        except Exception as e:                   # tonen in plaats van stil stoppen
            fout = f"Fout: {type(e).__name__}: {e}"
        finally:
            if opname:
                opname.stop()
            while not self.rij.empty():
                x = self.rij.get()
                if schrijver:
                    schrijver.schrijf(x)
        duur = schrijver.sluit() if schrijver else 0
        self.meldingen.put(("klaar", (fout, pad, duur, schrijver)))

    def werk_bij(self):
        while not self.meldingen.empty():
            soort, g = self.meldingen.get()
            if soort == "niveau":
                self.balk["value"] = max(0, g + 60)
                self.niveau["text"] = "stil" if g < -90 else f"{g:.0f} dBFS"
                continue
            fout, pad, duur, w = g
            self.draad, self.begin = None, None
            self.knop["text"] = "● Opnemen"
            self.apparaat["state"] = "readonly"
            if fout:
                self.status["text"] = fout
            else:
                let = []
                if w and w.geknipt:
                    let.append("let op: te hard, het signaal is afgekapt; zet Windows zachter")
                elif w and w.piek < 0.01:
                    let.append("let op: bijna stil; staat het geluid van de browser aan?")
                self.status["text"] = (f"Bewaard: {pad.name} ({int(duur // 60)}:{int(duur % 60):02d})"
                                       + "".join(f" – {t}" for t in let))
        if self.begin:
            d = time.time() - self.begin
            self.tijd["text"] = f"{int(d // 60)}:{int(d % 60):02d}"
        self.timer = self.root.after(100, self.werk_bij)

    def sluit(self):
        self.stopvlag.set()
        if self.draad:
            self.draad.join(timeout=3)
        self.werk_bij()
        self.root.after_cancel(self.timer)
        self.root.destroy()


if __name__ == "__main__":
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster().root.mainloop()

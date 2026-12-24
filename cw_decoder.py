#!/usr/bin/env python3
"""CW-decoder (morse) voor de systeemaudio van Windows, bijv. een WebSDR op je koptelefoon.

    python cw_decoder.py                    venster
    python cw_decoder.py --wav opname.wav   WAV-bestand decoderen zonder venster

Zoekt zelf de toon (250-1500 Hz) en de seinsnelheid (ongeveer 6-60 woorden per minuut).
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from sstv_decoder import UITVOERMAP, Opname, audio_apparaten, lees_wav

MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H",
    "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P",
    "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z", ".----": "1", "..---": "2", "...--": "3", "....-": "4", ".....": "5",
    "-....": "6", "--...": "7", "---..": "8", "----.": "9", "-----": "0", ".-.-.-": ".", "--..--": ",",
    "..--..": "?", "-..-.": "/", "-...-": "=", ".-.-.": "<AR>", "...-.-": "<SK>", "-.--.": "<KN>",
    ".-...": "<AS>", "-.-.--": "!", "---...": ":", ".----.": "'", "-....-": "-", ".--.-.": "@",
    "-.--.-": ")", ".-..-.": '"', "...-.": "<SN>", "........": "<HH>",
}
NAAR_MORSE = {v: k for k, v in MORSE.items()}


class CwDecoder:
    """Streaming decoder; roept `teken(str)` aan voor elk teken, een spatie tussen woorden."""

    STAP = 0.005                                 # s tussen metingen

    def __init__(self, fs, teken=print):
        self.teken = teken
        self.dec = max(1, round(fs / 8000))
        self.fd = fs / self.dec
        n = int(fs * 0.002) | 1
        t = np.arange(n) - n // 2
        self.fir = np.sinc(2 * 2500 / fs * t) * np.hamming(n)
        self.fir /= self.fir.sum()
        self.staart = np.zeros(n - 1)
        self.fase = 0
        self.hop = round(self.fd * self.STAP)
        self.ms = 1000 * self.hop / self.fd
        self.N = round(self.fd * 0.02)
        self.venster = np.hanning(self.N)
        f = np.fft.rfftfreq(512, 1 / self.fd)
        self.b0, self.b1 = np.searchsorted(f, 250), np.searchsorted(f, 1500)
        self.freqs = f[self.b0:self.b1]
        self.buf = np.zeros(0)
        self.gem = None
        self.toon = None
        self.hoog, self.ruis = 0.0, 0.0
        self.aan, self.wissel = False, 0
        self.k = 0                               # meting nummer
        self.begin = 0                           # begin van de huidige toon of pauze
        self.vorige_pauze = 0
        self.dit = 60.0                          # ms
        self.tonen, self.elem, self.woord_klaar = [], [], True
        self.pauzes = []                         # pauzes na een letter, voor Farnsworth-seinen
        self.verval = 600.0                      # ms waarin het topniveau zakt (fading volgen)
        self.niveau_db, self.snr_db = -120.0, 0.0

    # ------------------------------------------------------------------ meetwaarden
    @property
    def wpm(self):
        return 1200 / self.dit

    @property
    def toon_hz(self):
        return None if self.toon is None else float(self.freqs[self.toon])

    @property
    def signaal(self):
        return self.hoog > 3 * np.sqrt(self.ruis + 1e-30)

    # ------------------------------------------------------------------ verwerking
    def verwerk(self, x):
        x = np.asarray(x, float)
        if not len(x):
            return
        self.niveau_db = 20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-6))
        g = np.concatenate([self.staart, x])
        self.staart = g[len(g) - len(self.staart):]
        y = np.convolve(g, self.fir, "valid")[self.fase::self.dec]
        self.fase = (self.fase - len(g) + len(self.staart)) % self.dec
        self.buf = np.concatenate([self.buf, y])
        if len(self.buf) < self.N:
            return
        m = (len(self.buf) - self.N) // self.hop + 1
        F = np.lib.stride_tricks.sliding_window_view(self.buf, self.N)[::self.hop][:m] * self.venster
        P = np.abs(np.fft.rfft(F, 512, axis=1)[:, self.b0:self.b1]) ** 2
        self.buf = self.buf[m * self.hop:]
        for p in P:
            self._meting(p)

    def _meting(self, p):
        self.k += 1
        a = self.ms / 1500
        self.gem = p.copy() if self.gem is None else self.gem + (p - self.gem) * a
        piek = int(np.argmax(self.gem))
        if self.toon is None or abs(piek - self.toon) <= 1 or self.gem[piek] > 1.6 * self.gem[self.toon]:
            self.toon = piek
        i = self.toon
        amp = float(np.sqrt(p[max(0, i - 1):i + 2].sum()))
        self.ruis += (3 * float(np.median(p)) - self.ruis) * (0.05 if self.ruis else 1)
        ra = float(np.sqrt(self.ruis))
        if amp > self.hoog:
            self.hoog += (amp - self.hoog) * 0.5
        else:
            self.hoog *= np.exp(-self.ms / self.verval)
        self.hoog = max(self.hoog, ra)
        self.snr_db = 20 * np.log10(max(self.hoog, 1e-30) / max(ra, 1e-30))
        if self.signaal:
            drempel = ra + (self.hoog - ra) * (0.42 if self.aan else 0.58)
            nieuw = amp > drempel
        else:
            nieuw = False
        if nieuw != self.aan:
            self.wissel += 1
            if self.wissel >= 2:
                eind = self.k - 1
                duur = (eind - self.begin) * self.ms
                if self.aan:
                    self._toon(duur, eind)
                else:
                    if duur >= 2 * self.dit:
                        self.pauzes = (self.pauzes + [duur])[-20:]
                    self.vorige_pauze, self.begin = self.begin, eind
                self.aan, self.wissel = nieuw, 0
        else:
            self.wissel = 0
        if not self.aan:
            pauze = (self.k - self.begin) * self.ms
            if self.elem and pauze >= 2 * self.dit:
                self._letter()
            if not self.woord_klaar and pauze >= self.woordgrens:
                self.teken(" ")
                self.woord_klaar = True

    def _toon(self, duur, eind):
        if duur < max(8.0, 0.3 * self.dit):      # tik van ruis: de pauze loopt door
            self.begin = self.vorige_pauze
            return
        self.begin = eind
        if duur > max(400.0, 12 * self.dit):      # draaggolf of afstemmen
            if self.elem:
                self._letter()
            return
        self.tonen = (self.tonen + [duur])[-16:]
        self._schat_snelheid()
        self.elem = (self.elem + [duur])[-8:]   # pas bij het einde van de letter beslissen

    def _schat_snelheid(self):
        r = sorted(self.tonen)
        if len(r) >= 4:
            q = [r[j + 1] / r[j] for j in range(1, len(r) - 2)]   # elke groep minstens 2
            if q and max(q) > 1.7:
                j = 1 + int(np.argmax(q))
                schat = (sum(r[:j + 1]) + sum(r[j + 1:]) / 3) / len(r)
                ver = not 0.67 < schat / self.dit < 1.5
                self.dit += (schat - self.dit) * (1.0 if ver else 0.5)   # bij de start meteen
                self.dit = float(np.clip(self.dit, 18, 200))
                return
        m = self.tonen[-1]
        doel = m if m < 2 * self.dit else m / 3
        self.dit = float(np.clip(self.dit + (doel - self.dit) * 0.2, 18, 200))

    @property
    def woordgrens(self):
        """5 dits, of langer als de letters ruim uit elkaar staan (Farnsworth)."""
        if len(self.pauzes) >= 3:
            return max(5 * self.dit, 1.6 * float(np.percentile(self.pauzes, 30)))
        return 5 * self.dit

    def _letter(self):
        code = "".join("." if d < 2 * self.dit else "-" for d in self.elem)
        self.teken(MORSE.get(code, "*"))
        self.elem, self.woord_klaar = [], False

    def sluit(self):
        self.verwerk(np.zeros(int(self.fd * self.dec * 1.5)))
        if self.elem:
            self._letter()


# --------------------------------------------------------------------------- logboek

class Logboek:
    """Schrijft de tekst per regel met tijd naar ontvangen/cw_JJJJ-MM-DD.txt."""

    def __init__(self, map_=UITVOERMAP):
        self.map, self.regel, self.tijd, self.laatst = Path(map_), "", None, 0.0

    def voeg_toe(self, t):
        if not self.regel:
            self.tijd = datetime.now()
        self.regel += t
        self.laatst = time.time()
        if len(self.regel) > 90 and t == " ":
            self.schrijf()

    def misschien(self):
        if self.regel and time.time() - self.laatst > 8:
            self.schrijf()

    def schrijf(self):
        tekst = " ".join(self.regel.split())
        self.regel = ""
        if not tekst:
            return None
        self.map.mkdir(parents=True, exist_ok=True)
        pad = self.map / f"cw_{self.tijd:%Y-%m-%d}.txt"
        with open(pad, "a", encoding="utf-8") as f:
            f.write(f"{self.tijd:%H:%M:%S}  {tekst}\n")
        return pad


# --------------------------------------------------------------------------- venster

class Venster:
    def __init__(self, uitmap=UITVOERMAP):
        import tkinter as tk
        from tkinter import filedialog, ttk
        self.tk, self.filedialog = tk, filedialog
        self.uitmap, self.log = Path(uitmap), Logboek(uitmap)
        self.meldingen, self.stopvlag, self.draad = queue.Queue(), threading.Event(), None
        self.dec = None
        self.root = r = tk.Tk()
        s = r.winfo_fpixels("1i") / 96
        r.title("CW-decoder (morse)")
        r.protocol("WM_DELETE_WINDOW", self.sluit)
        boven = ttk.Frame(r, padding=8)
        boven.pack(fill="x")
        ttk.Label(boven, text="Audio:").pack(side="left")
        self.apparaat = ttk.Combobox(boven, state="readonly", width=55)
        self.apparaat.pack(side="left", padx=4)
        self.startknop = ttk.Button(boven, text="Start", command=self.start_stop)
        self.startknop.pack(side="left", padx=2)
        self.wavknop = ttk.Button(boven, text="WAV openen…", command=self.open_wav)
        self.wavknop.pack(side="left", padx=2)
        ttk.Button(boven, text="Scherm wissen", command=self.wis).pack(side="right")
        midden = ttk.Frame(r, padding=(8, 0))
        midden.pack(fill="both", expand=True)
        self.tekst = tk.Text(midden, wrap="word", font=("Consolas", 16), height=14, width=70,
                             state="disabled")
        balk = ttk.Scrollbar(midden, command=self.tekst.yview)
        self.tekst["yscrollcommand"] = balk.set
        balk.pack(side="right", fill="y")
        self.tekst.pack(side="left", fill="both", expand=True)
        onder = ttk.Frame(r, padding=8)
        onder.pack(fill="x")
        ttk.Label(onder, text="Niveau").pack(side="left")
        self.balk = ttk.Progressbar(onder, maximum=60, length=int(120 * s))
        self.balk.pack(side="left", padx=4)
        self.niveau = ttk.Label(onder, text="–", width=9)
        self.niveau.pack(side="left")
        self.info = ttk.Label(onder, text="", width=42)
        self.info.pack(side="left", padx=8)
        self.status = ttk.Label(onder, text="Kies het apparaat waarop je browser speelt en klik Start.")
        self.status.pack(side="left")
        try:
            self.apparaten = audio_apparaten()
        except (ImportError, OSError) as e:
            self.apparaten = []
            self.status["text"] = f"Geen audioapparaten ({e})."
        self.apparaat["values"] = [a[0] for a in self.apparaten]
        if self.apparaten:
            self.apparaat.current(0)
        else:
            self.startknop["state"] = "disabled"
        r.update_idletasks()
        b, h = r.winfo_reqwidth(), r.winfo_reqheight()
        r.geometry(f"+{max(0, (r.winfo_screenwidth() - b) // 2)}+{max(0, (r.winfo_screenheight() - h) // 3)}")
        self.timer = r.after(100, self.werk_bij)

    # ------------------------------------------------------------------ acties
    def start_stop(self):
        if self.draad:
            self.stopvlag.set()
            return
        self._start(self._live, self.apparaten[self.apparaat.current()][1])
        self.status["text"] = "Luistert…"

    def open_wav(self):
        pad = self.filedialog.askopenfilename(filetypes=[("WAV", "*.wav"), ("Alles", "*.*")])
        if pad and not self.draad:
            self._start(self._wav, pad)
            self.status["text"] = f"Leest {Path(pad).name}…"

    def _start(self, doel, arg):
        self.stopvlag.clear()
        self.draad = threading.Thread(target=self._veilig, args=(doel, arg), daemon=True)
        self.draad.start()
        self.startknop["text"] = "Stop"
        self.wavknop["state"] = self.apparaat["state"] = "disabled"

    def _veilig(self, doel, arg):
        try:
            doel(arg)
            self.meldingen.put(("klaar", None))
        except Exception as e:                   # tonen in plaats van stil stoppen
            self.meldingen.put(("klaar", f"Fout: {type(e).__name__}: {e}"))

    def _live(self, info):
        rij = queue.Queue()
        opname = Opname(info, rij)
        try:
            self.dec = CwDecoder(opname.fs, lambda t: self.meldingen.put(("teken", t)))
            while not self.stopvlag.is_set():
                try:
                    self.dec.verwerk(rij.get(timeout=0.2))
                except queue.Empty:
                    pass
            self.dec.sluit()
        finally:
            opname.stop()

    def _wav(self, pad):
        fs, x = lees_wav(pad)
        self.dec = CwDecoder(fs, lambda t: self.meldingen.put(("teken", t)))
        for i in range(0, len(x), fs // 5):
            if self.stopvlag.is_set():
                break
            self.dec.verwerk(x[i:i + fs // 5])
        self.dec.sluit()

    def wis(self):
        self.tekst["state"] = "normal"
        self.tekst.delete("1.0", "end")
        self.tekst["state"] = "disabled"

    # ------------------------------------------------------------------ bijwerken
    def werk_bij(self):
        nieuw = ""
        while not self.meldingen.empty():
            soort, g = self.meldingen.get()
            if soort == "teken":
                nieuw += g
                self.log.voeg_toe(g)
            else:
                self.draad = None
                self.startknop["text"] = "Start"
                self.wavknop["state"] = "normal"
                self.apparaat["state"] = "readonly"
                pad = self.log.schrijf()
                self.status["text"] = g or (f"Gestopt; tekst bewaard in {pad.name}." if pad else "Gestopt.")
        if nieuw:
            onderaan = self.tekst.yview()[1] > 0.99
            self.tekst["state"] = "normal"
            self.tekst.insert("end", nieuw)
            self.tekst["state"] = "disabled"
            if onderaan:
                self.tekst.see("end")
        self.log.misschien()
        d = self.dec
        if d and self.draad:
            self.balk["value"] = max(0, d.niveau_db + 60)
            self.niveau["text"] = "stil" if d.niveau_db < -90 else f"{d.niveau_db:.0f} dBFS"
            if d.signaal and d.toon_hz:
                self.info["text"] = f"Toon {d.toon_hz:.0f} Hz   {d.wpm:.0f} wpm   signaal {d.snr_db:.0f} dB"
            else:
                self.info["text"] = "Geen morse gehoord"
        self.timer = self.root.after(100, self.werk_bij)

    def sluit(self):
        self.stopvlag.set()
        if self.draad:
            self.draad.join(timeout=3)
        self.log.schrijf()
        self.root.after_cancel(self.timer)
        self.root.destroy()


def decodeer_wav(pad, uitmap=UITVOERMAP):
    fs, x = lees_wav(pad)
    tekst = []
    d = CwDecoder(fs, tekst.append)
    for i in range(0, len(x), fs // 5):
        d.verwerk(x[i:i + fs // 5])
    d.sluit()
    t = " ".join("".join(tekst).split())
    if t:
        log = Logboek(uitmap)
        log.voeg_toe(t)
        log.schrijf()
        print(t)
    return t


def main():
    ap = argparse.ArgumentParser(description="CW-decoder (morse)")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor het logbestand")
    a = ap.parse_args()
    if a.wav:
        decodeer_wav(a.wav, a.map)
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

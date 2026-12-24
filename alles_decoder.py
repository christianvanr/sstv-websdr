#!/usr/bin/env python3
"""Alles-in-één: herkent zelf wat er klinkt en decodeert het.

    python alles_decoder.py                    venster
    python alles_decoder.py --wav opname.wav   WAV-bestand decoderen zonder venster

SSTV, FT8, packet/APRS, POCSAG, D-STAR, weerfax en morse luisteren tegelijk mee naar hetzelfde geluid.
Wie iets leest dat klopt (controlesom, beeldcode, lijnsync, ...) bepaalt wat er in beeld komt. Zo hoeft er
niets gekozen te worden als de ontvanger op iets anders wordt gezet.
"""
from __future__ import annotations

import argparse
import os
import queue
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import cw_decoder
import dstar_decoder
import fax_decoder
import ft8_decoder
import packet_decoder
import page_decoder
import sstv_decoder
from sstv_decoder import F_MIDDEN, F_SYNC, MODES, UITVOERMAP, Geluid, Opname, genoeg, lees_wav, schrijf_wav

NAMEN = {"sstv": "SSTV", "ft8": "FT8", "packet": "Packet/APRS", "page": "Page", "dstar": "D-STAR",
         "fax": "Weerfax", "cw": "Morse"}
# zo lang (s) blijft een signaal 'aan' na het laatste bericht; beelden zijn aan zolang ze lopen
NABLIJF = {"ft8": 35, "packet": 30, "page": 30, "dstar": 10, "cw": 10}


# --------------------------------------------------------------------------- SSTV zonder begincode

class SstvOveral(sstv_decoder.SSTVDecoder):
    """Start ook midden in een beeld: elke mode heeft een eigen lijnduur, dus de herhaling van de
    syncpuls (1200 Hz) verraadt de mode."""
    BLIK, STAP, BEWAAR = 8.0, 2.0, 13.0          # s

    def __init__(self, fs, gebeurtenis):
        super().__init__(fs, gebeurtenis)
        self.vrij = 0                            # geluid van een afgerond beeld telt niet meer mee
        self.volgende_blik = int(self.BLIK * self.fd)
        self.vermoeden, self.ruislijnen = None, 0

    def _knip(self, begin):
        if not self.mode:
            begin = min(begin, self.z.eind - self.BEWAAR * self.fd)
        super()._knip(begin)

    def _signaal_weg(self):
        """Steekt de syncpuls de laatste 15 s nog boven de rest van de lijn uit? Bij een sterk signaal dat
        ineens wegvalt (weggedraaid) worden ook de lijnen met ruis afgetrokken."""
        n = int(np.ceil(15000 / self.mode.lijn_ms))
        if self.lijn < n + 4 or self.lijn % 4:
            return False
        pos, r, T = self._pos(np.arange(self.lijn)), int(self.ms(1)), self.ms(self.mode.lijn_ms)
        k0 = int(np.argmax(pos - 0.8 * T > self.z.basis))
        top = lambda deel: self._sync_score(pos[k0:] - deel * T, np.array([-r, 0, r])).max(axis=1)
        c = top(0) - np.mean([top(d) for d in (0.15, 0.3, 0.45, 0.6, 0.75)], axis=0)
        eerder = float(np.median(c[:-n])) if len(c) > n else 0.0
        sterk = eerder > 0.4
        if c[-n:].mean() > (0.25 * eerder if sterk else 0.08):
            return False
        if sterk:
            glad = np.convolve(c, np.ones(4) / 4, "valid")
            goed = np.flatnonzero(glad > 0.5 * eerder)
            self.ruislijnen = max(0, self.lijn - (k0 + int(goed[-1]) + 4))
        return True

    def rond_af(self):
        if self.mode:
            self.vrij, self.vermoeden = self.z.eind, None
        super().rond_af()

    def _blok(self, x):
        super()._blok(x)
        if self.mode or self.z.eind < self.volgende_blik:
            return
        self.volgende_blik = self.z.eind + int(self.STAP * self.fd)
        begin = self.z.eind - int(self.BLIK * self.fd)
        if begin < max(self.vrij, self.z.basis):
            return
        r = self._zoek_lijnen(begin)
        # twee keer achter elkaar dezelfde mode, dan pas is het zeker
        if r and self.vermoeden == r[0].naam:
            mode, sync, afw = r
            if sync - self.ms(mode.sync_begin) < self.z.basis:
                sync += self.ms(mode.lijn_ms)
            self._begin(mode, sync, afw, "lijnsync")
            self.afw_uit_sync = True
            self.vermoeden = None
        else:
            self.vermoeden = r[0].naam if r else None

    def _zoek_lijnen(self, begin):
        """-> (mode, plaats van de eerste sync, afstemfout) of None"""
        fd = self.fd
        z = self.z.pak(np.arange(begin, self.z.eind))
        hop, ns, n = max(1, round(fd / 1000)), int(fd * 0.0045), np.arange(len(z))
        idx = np.arange(0, len(z) - ns, hop)
        e = np.concatenate([[0], np.cumsum(np.abs(z) ** 2)])
        vloer = 1e-3 * e[-1] / len(z) * ns + 1e-12
        E = e[idx + ns] - e[idx] + vloer
        beste = None
        for afw in range(-150, 151, 50):
            c = np.concatenate([[0], np.cumsum(z * np.exp(-2j * np.pi * n * (F_SYNC + afw - F_MIDDEN) / fd))])
            s = np.abs(c[idx + ns] - c[idx]) ** 2 / (ns * E)
            gem = float(s.mean())
            if gem > 0.4:                        # een doorlopende toon is geen sync
                continue
            d = np.maximum.reduce([np.roll(s, k) for k in (-2, -1, 0, 1, 2)])
            for m in MODES.values():
                T = m.lijn_ms * fd / 1000 / hop
                k = int((len(s) - 3) // T)
                M = d[(np.arange(k)[:, None] * T + np.arange(int(T))).astype(int)]
                score = M.mean(axis=0) * ((M > 0.45).mean(axis=0) >= 0.8)
                j = int(score.argmax())
                # meer lijnen in dezelfde tijd is sterker bewijs (een veelvoud past ook altijd)
                if score[j] > (0.6 if k >= 10 else 0.7) and score[j] > gem + 0.35 and (
                        not beste or score[j] > beste[0] + (0.1 if k < beste[1] else -0.03)):
                    eerste = int(np.argmax((M[:-1, j] > 0.45) & (M[1:, j] > 0.45)))
                    beste = (float(score[j]), k, m, begin + (j + eerste * T) * hop, afw)
        return beste and beste[2:]


# --------------------------------------------------------------------------- morse met keuring

class CwKeur(cw_decoder.CwDecoder):
    """De morse-decoder maakt van elk piepend geluid letters. Deze laat ze pas door als het echt op
    morse lijkt: een enkele toon, met streepjes die drie keer zo lang zijn als de punten."""

    def __init__(self, fs, tekst):
        super().__init__(fs, self._teken)
        self.tekst = tekst
        self.goed, self.wacht, self.letters, self.duren = False, "", [], []
        self.nb = int(fs // 10)
        f = np.fft.rfftfreq(self.nb, 1 / fs)
        self.sf = np.flatnonzero((f > 200) & (f < 3000))
        self.sfreq, self.sp, self.srest = f[self.sf], None, np.zeros(0)

    def verwerk(self, x):
        g = np.concatenate([self.srest, np.asarray(x, float)])
        m = len(g) // self.nb
        for r in g[:m * self.nb].reshape(m, self.nb):
            p = np.abs(np.fft.rfft(r * np.hanning(self.nb))[self.sf]) ** 2
            self.sp = p if self.sp is None else self.sp + (p - self.sp) * 0.04     # ca. 2,5 s
        self.srest = g[m * self.nb:]
        super().verwerk(x)

    def _zuiver(self):
        """Welk deel van het geluid (zonder de ruisvloer) zit in de ene toon?"""
        if self.sp is None or self.toon is None:
            return 0.0
        q = np.clip(self.sp - 1.5 * np.median(self.sp), 0, None)
        return float(q[np.abs(self.sfreq - self.toon_hz) < 60].sum() / (q.sum() + 1e-30))

    def _toon(self, duur, eind):
        oud = self.tonen
        super()._toon(duur, eind)
        if self.tonen is not oud:
            self.duren = (self.duren + [duur])[-16:]

    def _teken(self, c):
        if c == " ":
            if self.goed:
                self.tekst(c)
            elif self.wacht:
                self.wacht += c
            return
        self.letters = (self.letters + [c])[-10:]
        d = np.array(self.duren) / self.dit
        rest = float(np.mean(np.minimum(np.abs(np.log2(d)), np.abs(np.log2(d / 3))))) if len(d) else 9.0
        fout = sum(k in ("*", "<HH>") for k in self.letters) / len(self.letters)
        kort = sum(k in "ETI" for k in self.letters) / len(self.letters)
        zuiver = self._zuiver()
        if self.goed:
            if zuiver < 0.5 or fout > 0.45 or rest > 0.65:
                self.goed, self.wacht, self.letters = False, "", []
            else:
                self.tekst(c)
            return
        if zuiver < 0.4:
            self.wacht, self.letters, self.duren = "", [], []
            return
        self.wacht = (self.wacht + c)[-40:]
        if (len(self.letters) >= 5 and len(d) >= 12 and zuiver > 0.6 and rest < 0.32 and fout <= 0.2
                and kort <= 0.8):
            self.goed = True
            self.tekst(self.wacht)
            self.wacht = ""


# --------------------------------------------------------------------------- alles samen

class AllesDecoder:
    """Streaming decoder. `meld(soort, gegevens)` met soort:
    ft8, packet, page, dstar   een bericht van die decoder
    cw                         tekst (str) die erbij komt
    sstv, fax                  dict met 'wat' (start, beeld, klaar) en verdere gegevens"""

    def __init__(self, fs, meld, geluid=False):
        self.fs, self.meld, self.n, self.niveau_db = int(fs), meld, 0, -120.0
        self.laatst = {}                         # soort -> moment (s) van het laatste teken van leven
        self.geluid = Geluid(fs) if geluid else None
        self.fax_start, self.fax_rijen = None, []
        self.beelden = []                        # [begin, eind] in s van SSTV-beelden
        self.twijfel, self.ft8_zeker = [], -1e9  # FT8-berichten midden in een beeld
        self.sstv = SstvOveral(fs, self._sstv)
        self.fax = fax_decoder.FaxDecoder(fs, self._fax)
        self.cw = CwKeur(fs, lambda t: self._bericht("cw", t))
        self.rest = [packet_decoder.PacketDecoder(fs, lambda p: self._bericht("packet", p)),
                     page_decoder.PageDecoder(fs, lambda b: self._bericht("page", b)),
                     dstar_decoder.DStarDecoder(fs, lambda m: self._bericht("dstar", m))]
        # FT8 rekent in stoten van een paar seconden en krijgt daarom een eigen draad
        self.ft8 = ft8_decoder.Ft8Decoder(fs, self._ft8)
        self.ft8_rij, self.ft8_fout, self.weg = queue.Queue(), None, False
        self.ft8_draad = threading.Thread(target=self._ft8_werk, daemon=True)
        self.ft8_draad.start()

    @property
    def tijd(self):
        return self.n / self.fs

    def _bericht(self, soort, g):
        self.laatst[soort] = self.tijd
        self.meld(soort, g)

    def _ft8(self, b):
        # Dwars door een beeld heen verzint FT8 heel soms een bericht. Een los bericht daar telt daarom
        # pas als er binnen een halve minuut nog een komt.
        lijst = [b]
        if any(x <= b.begin <= y for x, y in self.beelden[-20:]) and b.begin - self.ft8_zeker > 31:
            lijst = self.twijfel = [t for t in self.twijfel if abs(b.begin - t.begin) < 31] + [b]
            if len(lijst) < 2:
                return
            self.twijfel = []
        self.ft8_zeker = b.begin
        for t in lijst:
            self.meld("ft8", t)
        # het bericht komt later dan de uitzending; tel vanaf het einde daarvan
        self.laatst["ft8"] = max(self.laatst.get("ft8", 0.0), b.begin + 12.6)

    def _ft8_werk(self):
        try:
            while (x := self.ft8_rij.get()) is not None:
                if not self.weg:
                    self.ft8.verwerk(x)
            if not self.weg:
                self.ft8.sluit()
        except Exception as e:                   # doorgeven aan de draad die verwerk() aanroept
            self.ft8_fout = e

    def _sstv(self, soort, **g):
        if soort == "start":
            self.laatst["sstv"] = self.tijd
            self.beelden.append([self.tijd, float("inf")])
            self.fax.rond_af("SSTV begonnen")    # een begincode of lijnsync van SSTV is geen weerkaart
        elif soort == "beeld":
            g["img"] = g["img"].copy()
        elif soort == "klaar":
            self.laatst.pop("sstv", None)
            self.beelden[-1][1] = self.tijd
            if n := self.sstv.ruislijnen:        # weggedraaid: ruis onder het beeld weghalen
                self.sstv.ruislijnen = 0
                g["lijn"] -= n
                g["img"][round(g["lijn"] / g["totaal"] * len(g["img"])):] = 0
            if self.geluid:
                g.update(geluid=self.geluid.neem(), fs=self.fs)
        self.meld("sstv", {"wat": soort, **g})

    def _fax(self, soort, **g):
        if soort == "start":
            self.laatst["fax"] = self.tijd
            self.fax_start, self.fax_rijen = datetime.now(), []
        elif soort == "regel":
            self.fax_rijen.append(g["pixels"])
            if len(self.fax_rijen) % 4:
                return
            g = {"img": np.array(self.fax_rijen, np.uint8), "lijn": len(self.fax_rijen)}
            soort = "beeld"
        elif soort == "klaar":
            g = {"img": np.asarray(g["beeld"]), "lijn": len(self.fax_rijen), "lpm": g["lpm"], "tijd": self.fax_start}
        elif soort == "status":
            self.laatst["fax"] = self.tijd
        self.meld("fax", {"wat": soort, **g})

    def verwerk(self, x):
        if self.ft8_fout:
            raise self.ft8_fout
        if not len(x):
            return
        if self.geluid:
            self.geluid.voeg_toe(x)
        self.n += len(x)
        self.ft8_rij.put(x)
        self.sstv.verwerk(x)
        self.fax.verwerk(x)
        self.cw.verwerk(x)
        for d in self.rest:
            d.verwerk(x)
        self.niveau_db = self.fax.niveau_db
        if self.geluid and not self.sstv.mode:
            self.geluid.kort_in()

    def actief(self):
        """Wat er nu te horen is, het nieuwste eerst."""
        t, uit = self.tijd, {}
        for s, w in list(self.laatst.items()):
            if s == "sstv" or s == "fax" and self.fax.staat != "wacht":
                uit[s] = w
            elif s != "fax" and t - w < NABLIJF[s]:
                uit[s] = w
        return sorted(uit, key=lambda s: -uit[s])

    def sluit(self):
        """Einde van de invoer: alles nog uitlezen."""
        self.ft8_rij.put(None)
        for d in (self.sstv, self.fax, self.cw, *self.rest):
            d.sluit()
        self.ft8_draad.join()
        if self.ft8_fout:
            raise self.ft8_fout

    def stop(self):
        """Direct stoppen; een lopend beeld wordt nog gemeld."""
        self.weg = True
        self.ft8_rij.put(None)
        self.sstv.rond_af()
        self.fax.rond_af("gestopt")


# --------------------------------------------------------------------------- opslaan

LOG = {"ft8": ft8_decoder, "packet": packet_decoder, "page": page_decoder, "dstar": dstar_decoder}


def rij(soort, g):
    """-> (tijd, soort, van of bericht, inhoud) voor de lijst"""
    links, rechts = {
        "ft8": lambda: (g.tekst, f"{g.betekenis or 'vrije tekst'}  ({g.snr} dB)"),
        "packet": lambda: (g.van, f"{g.soort}: {g.tekst}"),
        "page": lambda: (f"adres {g.adres:07d}", g.tekst),
        "dstar": lambda: (g.van, f"{g.soort}: {g.tekst}"),
    }[soort]()
    return f"{g.tijd:%H:%M:%S}", NAMEN[soort], links, rechts


def bewaar_beeld(soort, g, uitmap):
    """-> pad, of None als er te weinig van het beeld is"""
    if soort == "fax":
        return fax_decoder.bewaar(Image.fromarray(g["img"]), g["tijd"], uitmap)
    if not genoeg(g):
        return None
    pad = sstv_decoder.bewaar(g["img"], g["mode"], g["tijd"], uitmap)
    if "geluid" in g:
        schrijf_wav(pad.with_suffix(".wav"), g["geluid"], g["fs"])
    return pad


# --------------------------------------------------------------------------- venster

class Venster(packet_decoder.Venster):
    TITEL = "Alles-in-één decoder"
    KOLOMMEN = (("tijd", "Tijd", 70), ("signaal", "Signaal", 95), ("van", "Van / bericht", 175),
                ("inhoud", "Betekenis", 380))
    UIT, AAN = "#d8d8d8", "#2e9e4f"

    def __init__(self, uitmap):
        super().__init__(uitmap)
        import tkinter as tk
        from tkinter import ttk
        from PIL import ImageTk
        self.ImageTk, r = ImageTk, self.root
        self.schaal = schaal = r.winfo_fpixels("1i") / 96
        b = min(int(1260 * schaal), int(r.winfo_screenwidth() * 0.96))
        h = min(int(640 * schaal), int(r.winfo_screenheight() * 0.85))
        r.geometry(f"{b}x{h}+{(r.winfo_screenwidth() - b) // 2}+{int(20 * schaal)}")
        midden = self.lijst.master
        kop = ttk.Frame(r, padding=(8, 0, 8, 8))
        kop.pack(fill="x", before=midden)
        self.nu = ttk.Label(kop, text="Nog niet gestart", font=("Segoe UI", 15, "bold"))
        self.nu.pack(side="left")
        self.lampen = {}
        for s in reversed(NAMEN):
            self.lampen[s] = tk.Label(kop, text=NAMEN[s], bg=self.UIT, fg="#606060", padx=8, pady=3)
            self.lampen[s].pack(side="right", padx=2)
        rechts = ttk.Frame(r, padding=(0, 0, 8, 0))
        rechts.pack(side="right", fill="y", before=midden)
        self.vak, self.laatste_beeld = int(420 * schaal), None
        self.beeld = tk.Label(rechts, bg="#202020")
        self.beeld.pack()
        self.beeldtekst = ttk.Label(rechts, text="Hier komen SSTV-beelden en weerkaarten.",
                                    wraplength=self.vak)
        self.beeldtekst.pack(anchor="w", pady=6)
        self.toon(np.full((4, 5), 32, np.uint8))
        self.cw_rij, self.logboek = None, cw_decoder.Logboek(uitmap)
        r.bind("<Configure>", self.maat)

    def maat(self, e):
        """Het beeld krijgt een derde van de breedte, zodat de lijst leesbaar blijft."""
        if e.widget is self.root:
            vak = int(min(max(e.width / 3, 200 * self.schaal), 700 * self.schaal, e.height * 0.75))
            if abs(vak - self.vak) > 4:
                self.vak = vak
                self.beeldtekst.config(wraplength=vak)
                self.toon(self.laatste_beeld)

    # -- bediening

    def start(self, doel, *args):
        super().start(doel, *args)
        self.nu["text"] = "Luistert…"

    def wis(self):
        super().wis()
        self.cw_rij = None
        self.toon(np.full((4, 5), 32, np.uint8))
        self.beeldtekst["text"] = ""

    def gekozen(self, _):
        g = self._huidig()
        if isinstance(g, Path):
            self.ruw["text"] = str(g)
            self.kaartknop["state"] = "disabled"
            try:
                self.toon(np.asarray(Image.open(g)))
                self.beeldtekst["text"] = g.name + "  (dubbelklik in de lijst om te openen)"
            except OSError:
                self.beeldtekst["text"] = f"{g.name} is er niet meer."
        elif isinstance(g, str):
            self.ruw["text"], self.kaartknop["state"] = g, "disabled"
        else:
            super().gekozen(_)

    def kaart(self):
        g = self._huidig()
        if isinstance(g, Path):
            if g.exists():
                os.startfile(g)
        elif not isinstance(g, str):
            super().kaart()

    # -- werkdraad

    def _meld(self, soort, g):
        self.meldingen.put((soort, g))

    def _stand(self, dec):
        self.meldingen.put(("stand", (dec.niveau_db, dec.actief(), dec.tijd)))

    def _draai_live(self, info):
        rij_ = queue.Queue()
        opname = Opname(info, rij_)
        dec = None
        try:
            dec = AllesDecoder(opname.fs, self._meld, geluid=True)
            while not self.stopvlag.is_set():
                try:
                    blok = [rij_.get(timeout=0.2)]
                except queue.Empty:
                    continue
                while not rij_.empty() or sum(map(len, blok)) < opname.fs // 5:
                    try:
                        blok.append(rij_.get(timeout=0.2))
                    except queue.Empty:
                        break
                dec.verwerk(np.concatenate(blok))
                self._stand(dec)
        finally:
            opname.stop()
            if dec:
                dec.stop()

    def _draai_wav(self, pad):
        fs, x = lees_wav(pad)
        dec = AllesDecoder(fs, self._meld)
        for i in range(0, len(x), fs):
            if self.stopvlag.is_set():
                dec.stop()
                return
            dec.verwerk(x[i:i + fs])
            self._stand(dec)
        dec.sluit()
        self._stand(dec)

    # -- weergave

    def toon(self, img):
        self.laatste_beeld = img
        im = Image.fromarray(img)
        k = min(self.vak / im.width, self.vak / im.height)
        im = im.convert("RGB").resize((max(1, int(im.width * k)), max(1, int(im.height * k))))
        self.foto = self.ImageTk.PhotoImage(im)
        self.beeld.config(image=self.foto)

    def regel(self, waarden, g):
        onderaan = self.lijst.yview()[1] >= 0.999
        k = self.lijst.insert("", "end", values=waarden)
        self.pakketten[k] = g
        if len(self.pakketten) > 2000:
            oud = self.lijst.get_children()[0]
            self.lijst.delete(oud)
            self.pakketten.pop(oud)
        if onderaan:
            self.lijst.see(k)
        self.aantal += 1
        return k

    def morse(self, t):
        self.logboek.voeg_toe(t)
        tekst = " ".join(self.logboek.regel.split())
        if self.cw_rij is None or not self.lijst.exists(self.cw_rij):
            if not tekst:
                return
            self.cw_rij = self.regel((f"{datetime.now():%H:%M:%S}", NAMEN["cw"], "", ""), "")
        if tekst:
            self.lijst.set(self.cw_rij, "inhoud", tekst)
            self.pakketten[self.cw_rij] = tekst
        else:                                    # regel vol en weggeschreven
            self.cw_rij = None

    def beeldmelding(self, soort, g):
        wat, naam = g["wat"], NAMEN[soort]
        if wat == "start":
            uitleg = {"VIS-code": "", "lijnsync": ", midden in het beeld begonnen"}.get(g.get("via"), "")
            self.beeldtekst["text"] = f"{naam} {g.get('mode') or str(g.get('lpm')) + ' lijnen/min'}{uitleg}"
        elif wat == "status":
            self.beeldtekst["text"] = g["tekst"]
        elif wat == "klaar":
            try:
                pad = bewaar_beeld(soort, g, self.uitmap)
            except OSError as e:
                self.status["text"] = f"Beeld niet bewaard: {e}"
                return
            if pad:
                self.toon(g["img"])
                deel = f"{g['lijn']} van {g['totaal']} lijnen" if soort == "sstv" else f"{g['lijn']} lijnen"
                self.regel((f"{g['tijd']:%H:%M:%S}", naam, g.get("mode") or f"{g['lpm']} lijnen/min",
                            f"Beeld bewaard: {pad.name} ({deel})"), pad)
                self.beeldtekst["text"] = f"{pad.name} ({deel})"
            else:
                self.beeldtekst["text"] = "Beeld was te kort om te bewaren."

    def stand(self, db, actief, tijd):
        self.balk["value"] = max(0, db + 60)
        self.niveau["text"] = "stil" if db < -90 else f"{db:.0f} dBFS"
        for s, lamp in self.lampen.items():
            aan = s in actief
            lamp.config(bg=self.AAN if aan else self.UIT, fg="white" if aan else "#606060")
        if actief:
            self.nu["text"] = "Nu: " + NAMEN[actief[0]]
        elif db < -90:
            self.nu["text"] = "Stil: er speelt geen geluid"
        elif tijd < 40:
            self.nu["text"] = "Luistert…"
        else:
            self.nu["text"] = "Geluid, maar niets herkend"

    def leeg_meldingen(self):
        beelden, stand = {}, None
        while not self.meldingen.empty():
            soort, g = self.meldingen.get()
            if soort == "stand":
                stand = g
            elif soort in ("sstv", "fax"):
                if g["wat"] == "beeld":
                    beelden = {soort: g}         # alleen het nieuwste tekenen
                else:
                    beelden = {}
                    self.beeldmelding(soort, g)
            elif soort == "cw":
                self.morse(g)
            elif soort in LOG:
                self.regel(rij(soort, g), g)
                pad = LOG[soort].schrijf_log(g, self.uitmap)
                self.status["text"] = f"{self.aantal} regels ontvangen, bewaard in {pad.name}"
            else:                                # gestopt
                self.logboek.schrijf()
                self.cw_rij = self.draad = stand = None
                self.startknop.config(text="Start", state="normal" if self.apparaten else "disabled")
                self.wavknop["state"], self.apparaat["state"] = "normal", "readonly"
                self.status["text"] = g or f"Gestopt, {self.aantal} regels ontvangen."
                self.stand(-120, [], 0)
                self.nu["text"] = "Gestopt"
        for soort, g in beelden.items():
            self.toon(g["img"])
            self.status["text"] = f"{NAMEN[soort]}: lijn {g['lijn']}" + (f" van {g['totaal']}" if "totaal" in g else "")
        if stand:
            self.stand(*stand)
        if self.logboek.regel:
            self.logboek.misschien()
            if not self.logboek.regel:
                self.cw_rij = None


# --------------------------------------------------------------------------- opdrachtregel

def decodeer(x, fs, blok=0.2):
    """-> [(soort, gegevens)] zonder tussenbeelden; morse als een doorlopende tekst"""
    uit = []
    dec = AllesDecoder(fs, lambda s, g: uit.append((s, g)))
    for i in range(0, len(x), int(fs * blok)):
        dec.verwerk(x[i:i + int(fs * blok)])
    dec.sluit()
    tekst = "".join(g for s, g in uit if s == "cw")
    uit = [(s, g) for s, g in uit if s != "cw" and not (isinstance(g, dict) and g["wat"] in ("beeld", "status"))]
    return uit + ([("cw", tekst)] if tekst.strip() else [])


def decodeer_wav(pad, uitmap=UITVOERMAP):
    fs, x = lees_wav(pad)
    n = 0
    for soort, g in decodeer(x, fs):
        if soort == "cw":
            boek = cw_decoder.Logboek(uitmap)
            boek.voeg_toe(g)
            boek.schrijf()
            print(f"{NAMEN[soort]:12} {g}")
        elif soort in LOG:
            LOG[soort].schrijf_log(g, uitmap)
            print(f"{NAMEN[soort]:12} {rij(soort, g)[2]}  {rij(soort, g)[3]}")
        elif g["wat"] == "klaar" and (p := bewaar_beeld(soort, g, uitmap)):
            print(f"{NAMEN[soort]:12} {p}")
        else:
            continue
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description="Alles-in-één decoder")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor beelden en logbestanden")
    a = ap.parse_args()
    if a.wav:
        print(f"{decodeer_wav(a.wav, a.map)} gevonden")
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

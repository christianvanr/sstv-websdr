#!/usr/bin/env python3
"""FT8-decoder voor de systeemaudio van Windows (bijv. een WebSDR in de browser) en voor WAV.

    python ft8_decoder.py                    venster
    python ft8_decoder.py --wav opname.wav   zonder venster

FT8: 79 symbolen van 0,16 s, 8 tonen met 6,25 Hz afstand, begin op elke 15 s. Per bericht 77 bits
plus CRC-14, beschermd met een LDPC-code (174,91). De decoder zoekt over alle begintijden en heeft
dus geen gelijklopende klok nodig; ook de vertraging van een WebSDR maakt niet uit.

De codetabellen komen uit ft8_lib (https://github.com/kgoba/ft8_lib), MIT-licentie,
Copyright (c) 2018 Kārlis Goba. De methode volgt Franke, Somerville en Taylor, "The FT4 and FT8
Communication Protocols", QEX juli/augustus 2020.
"""
from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from packet_decoder import Venster as BasisVenster
from sstv_decoder import UITVOERMAP, lees_wav

FS = 8000                    # interne bemonstering
SYM = 1280                   # monsters per symbool (0,16 s)
NSYM = 79
DUUR = NSYM * SYM
TOON = 6.25                  # Hz
F_LAAG, F_HOOG = 150.0, 3600.0
STAP = SYM // 4              # tijdstap bij het zoeken
VENSTER = 5 * FS             # zoveel begintijden per ronde
RAND = FS // 2
COSTAS = np.array([3, 1, 4, 0, 6, 5, 2])
GRAY = np.array([0, 1, 3, 2, 5, 6, 4, 7])     # 3 bits -> toon
DATA = np.r_[7:36, 43:72]                     # symbolen met gegevens
SYNC = np.r_[0:7, 36:43, 72:79]

GENERATOR = (
    "8329ce11bf31eaf509f27fc 761c264e25c259335493132 dc265902fb277c6410a1bdc 1b3f417858cd2dd33ec7f62 "
    "09fda4fee04195fd034783a 077cccc11b8873ed5c3d48a 29b62afe3ca036f4fe1a9da 6054faf5f35d96d3b0c8c3e "
    "e20798e4310eed27884ae90 775c9c08e80e26ddae56318 b0b811028c2bf997213487c 18a0c9231fc60adf5c5ea32 "
    "76471e8302a0721e01b12b8 ffbccb80ca8341fafb47b2e 66a72a158f9325a2bf67170 c4243689fe85b1c51363a18 "
    "0dff739414d1a1b34b1c270 15b48830636c8b99894972e 29a89c0d3de81d665489b0e 4f126f37fa51cbe61bd6b94 "
    "99c47239d0d97d3c84e0940 1919b75119765621bb4f1e8 09db12d731faee0b86df6b8 488fc33df43fbdeea4eafb4 "
    "827423ee40b675f756eb5fe abe197c484cb74757144a9a 2b500e4bc0ec5a6d2bdbdd0 c474aa53d70218761669360 "
    "8eba1a13db3390bd6718cec 753844673a27782cc42012e 06ff83a145c37035a5c1268 3b37417858cc2dd33ec3f62 "
    "9a4a5a28ee17ca9c324842c bc29f465309c977e89610a4 2663ae6ddf8b5ce2bb29488 46f231efe457034c1814418 "
    "3fb2ce85abe9b0c72e06fbe de87481f282c153971a0a2e fcd7ccf23c69fa99bba1412 f0261447e9490ca8e474cec "
    "4410115818196f95cdd7012 088fc31df4bfbde2a4eafb4 b8fef1b6307729fb0a078c0 5afea7acccb77bbc9d99a90 "
    "49a7016ac653f65ecdc9076 1944d085be4e7da8d6cc7d0 251f62adc4032f0ee714002 56471f8702a0721e00b12b8 "
    "2b8e4923f2dd51e2d537fa0 6b550a40a66f4755de95c26 a18ad28d4e27fe92a4f6c84 10c2e586388cb82a3d80758 "
    "ef34a41817ee02133db2eb0 7e9c0c54325a9c15836e000 3693e572d1fde4cdf079e86 bfb2cec5abe1b0c72e07fbe "
    "7ee18230c583cccc57d4b08 a066cb2fedafc9f52664126 bb23725abc47cc5f4cc4cd2 ded9dba3bee40c59b5609b4 "
    "d9a7016ac653e6decdc9036 9ad46aed5f707f280ab5fc4 e5921c77822587316d7d3c2 4f14da8242a8b86dca73352 "
    "8b8b507ad467d4441df770e 22831c9cf1169467ad04b68 213b838fe2ae54c38ee7180 5d926b6dd71f085181a4e12 "
    "66ab79d4b29ee6e69509e56 958148682d748a38dd68baa b8ce020cf069c32a723ab14 f4331d6d461607e95752746 "
    "6da23ba424b9596133cf9c8 a636bcbc7b30c5fbeae67fe 5cb0d86a07df654a9089a20 f11f106848780fc9ecdd80a "
    "1fbb5364fb8d2c9d730d5ba fcb86bc70a50c9d02a5d034 a534433029eac15f322e34c c989d9c7c3d3b8c55d75130 "
    "7bb38b2f0186d46643ae962 2644ebadeb44b9467d1f42c 608cc857594bfbb55d69600 ")
CONTROLES = (
    "4,31,59,91,92,96,153 5,32,60,93,115,146 6,24,61,94,122,151 7,33,62,95,96,143 "
    "8,25,63,83,93,96,148 6,32,64,97,126,138 5,34,65,78,98,107,154 9,35,66,99,139,146 "
    "10,36,67,100,107,126 11,37,67,87,101,139,158 12,38,68,102,105,155 13,39,69,103,149,162 "
    "8,40,70,82,104,114,145 14,41,71,88,102,123,156 15,42,59,106,123,159 1,33,72,106,107,157 "
    "16,43,73,108,141,160 17,37,74,81,109,131,154 11,44,75,110,121,166 45,55,64,111,130,161,173 "
    "8,46,71,112,119,166 18,36,76,89,113,114,143 19,38,77,104,116,163 20,47,70,92,138,165 "
    "2,48,74,113,128,160 21,45,78,83,117,121,151 22,47,58,118,127,164 16,39,62,112,134,158 "
    "23,43,79,120,131,145 19,35,59,73,110,125,161 20,36,63,94,136,161 14,31,79,98,132,164 "
    "3,44,80,124,127,169 19,46,81,117,135,167 7,49,58,90,100,105,168 12,50,61,118,119,144 "
    "13,51,64,114,118,157 24,52,76,129,148,149 25,53,69,90,101,130,156 20,46,65,80,120,140,170 "
    "21,54,77,100,140,171 35,82,133,142,171,174 14,30,83,113,125,170 4,29,68,120,134,173 "
    "1,4,52,57,86,136,152 26,51,56,91,122,137,168 52,84,110,115,145,168 7,50,81,99,132,173 "
    "23,55,67,95,172,174 26,41,77,109,141,148 2,27,41,61,62,115,133 27,40,56,124,125,126 "
    "18,49,55,124,141,167 6,33,85,108,116,156 28,48,70,85,105,129,158 9,54,63,131,147,155 "
    "22,53,68,109,121,174 3,13,48,78,95,123 31,69,133,150,155,169 12,43,66,89,97,135,159 "
    "5,39,75,102,136,167 2,54,86,101,135,164 15,56,87,108,119,171 10,44,82,91,111,144,149 "
    "23,34,71,94,127,153 11,49,88,92,142,157 29,34,87,97,147,162 30,50,60,86,137,142,162 "
    "10,53,66,84,112,128,165 22,57,85,93,140,159 28,32,72,103,132,166 28,29,84,88,117,143,150 "
    "1,26,45,80,128,147 17,27,89,103,116,153 51,57,98,163,165,172 21,37,73,138,152,169 "
    "16,47,76,130,137,154 3,24,30,72,104,139 9,40,90,106,134,151 15,58,60,74,111,150,163 "
    "18,42,79,144,146,152 25,38,65,99,122,160 17,42,75,129,170,172 ")

# --------------------------------------------------------------------------- foutcorrectie

G = np.array([[int(b) for b in f"{int(r, 16):092b}"[:91]] for r in GENERATOR.split()], np.uint8)
GEN = np.concatenate([np.eye(91, dtype=np.uint8), G.T], axis=1)        # 91 x 174
_nm = [[int(v) - 1 for v in r.split(",")] for r in CONTROLES.split()]
NM = np.array([r + [174] * (7 - len(r)) for r in _nm])                 # 174 = lege plek
_plek = [[(c, p) for c, r in enumerate(_nm) for p, v in enumerate(r) if v == n] for n in range(174)]
MN = np.array([[c * 7 + p for c, p in r] for r in _plek])              # 174 x 3


def crc14(bits):
    """CRC-14 (0x2757) over 77 bits, aangevuld tot 82."""
    r = 0
    for b in list(bits[:77]) + [0] * 5:
        r ^= int(b) << 13
        r = (r << 1 ^ 0x2757 if r & 0x2000 else r << 1) & 0x3FFF
    return r


def _crc_rij(i):
    b = np.zeros(77, int)
    b[i] = 1
    return [int(k) for k in f"{crc14(b):014b}"]


CRC = np.array([_crc_rij(i) for i in range(77)], np.uint8)             # de CRC is lineair


def crc_goed(bits):
    return bits[:77].any() and not ((bits[:77] @ CRC + bits[77:91]) % 2).any()


def codeer(bits77):
    """77 bits -> 79 tonen."""
    b = np.asarray(bits77, np.uint8)
    m = np.concatenate([b, b @ CRC % 2])
    return tonen(m @ GEN % 2)


def tonen(code):
    t = np.empty(NSYM, int)
    t[SYNC] = np.tile(COSTAS, 3)
    t[DATA] = GRAY[code.reshape(58, 3) @ np.array([4, 2, 1])]
    return t


def bp(llr, rondes=25):
    """Belief propagation op alle rijen tegelijk. Geeft (gelukt, bits, opgetelde llr)."""
    n = len(llr)
    klaar, bits, som = np.zeros(n, bool), np.zeros((n, 174), np.uint8), llr.copy()
    actief = np.arange(n)
    L = llr
    naar_v = np.zeros((n, 83 * 7), np.float32)
    for _ in range(rondes):
        tot = L + naar_v[:, MN].sum(axis=2)
        hard = np.concatenate([tot > 0, np.zeros((len(tot), 1), bool)], axis=1)
        goed = ~np.bitwise_xor.reduce(hard[:, NM], axis=2).any(axis=1)
        som[actief] += tot
        if goed.any():
            klaar[actief[goed]] = True
            bits[actief[goed]] = hard[goed, :174]
            actief, L, naar_v, tot = actief[~goed], L[~goed], naar_v[~goed], tot[~goed]
            if not len(actief):
                break
        v = np.concatenate([tot, np.full((len(tot), 1), -99, np.float32)], axis=1)[:, NM].reshape(len(tot), -1)
        t = np.tanh(np.clip(v - naar_v, -18, 18) / 2)
        t = np.where(np.abs(t) < 1e-6, 1e-6, t).reshape(-1, 83, 7)
        # met llr > 0 voor bit 1 is het teken (-1)^graad extra
        prod = np.prod(-t, axis=2, keepdims=True) / -t
        naar_v = (-2 * np.arctanh(np.clip(prod, -0.999999, 0.999999))).reshape(len(tot), -1).astype(np.float32)
    return klaar, bits, som


def osd(llr):
    """Ordered statistics decoding van orde 2: neem de 91 betrouwbaarste onafhankelijke bits en
    probeer elke combinatie van 0, 1 of 2 fouten daarin. Alle kosten tegelijk uitgerekend."""
    w = np.abs(llr)
    volg = np.argsort(-w, kind="stable")
    g = GEN[:, volg].copy()
    spil, r = [], 0
    for k in range(174):
        i = np.flatnonzero(g[r:, k])
        if not len(i):
            continue
        i = i[0] + r
        if i != r:
            g[[r, i]] = g[[i, r]]
        m = g[:, k].copy()
        m[r] = 0
        g[m.astype(bool)] ^= g[r]
        spil.append(k)
        r += 1
        if r == 91:
            break
    hard = (llr[volg] > 0).astype(np.uint8)
    c = hard[spil] @ g % 2
    ws = (w[volg] * (1.0 - 2.0 * (c ^ hard))).astype(np.float32)
    gf = g.astype(np.float32)
    M = (gf * ws) @ gf.T
    a = np.diag(M)
    kost = a[:, None] + a[None, :] - 2 * M
    np.fill_diagonal(kost, a)
    i, j = np.unravel_index(kost.argmin(), kost.shape)
    if kost[i, j] < 0:
        c = c ^ g[i] ^ (g[j] if i != j else 0)
    uit = np.empty(174, np.uint8)
    uit[volg] = c
    return uit


# --------------------------------------------------------------------------- berichten

NTOKENS, MAX22, MAXGRID = 2063592, 4194304, 32400
LETTERS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALFA = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALFA_SLASH = ALFA + "/"
VRIJ = ALFA + "+-./?"


class Ongeldig(ValueError):
    pass


def _getal(bits):
    return int("".join(map(str, bits)), 2)


class Roepnamen:
    """Onthoudt roepnamen, want lange roepnamen worden verder als hash verzonden."""

    def __init__(self):
        self.h22 = {}

    @staticmethod
    def hash22(call):
        n = 0
        for k in call.ljust(11)[:11]:
            n = n * 38 + ALFA_SLASH.index(k)
        return (47055833459 * n & (1 << 64) - 1) >> 42

    def bewaar(self, call):
        h = self.hash22(call)
        self.h22.pop(h, None)                # de laatst gehoorde achteraan
        self.h22[h] = call

    def zoek(self, h, bits):
        for k in reversed(self.h22):
            if k >> (22 - bits) == h:
                return f"<{self.h22[k]}>"
        return "<...>"


def _roep28(n, p, i3, namen, onthoud):
    if n < NTOKENS:
        if n < 3:
            return ("DE", "QRZ", "CQ")[n]
        if n <= 1002:
            return f"CQ {n - 3:03d}"
        n -= 1003
        if n >= 27 ** 4:
            raise Ongeldig("teken")
        s = "".join(LETTERS[n // 27 ** k % 27] for k in (3, 2, 1, 0)).strip()
        if not s or " " in s:
            raise Ongeldig("CQ")
        return "CQ " + s
    n -= NTOKENS
    if n < MAX22:
        return namen.zoek(n, 22)
    n -= MAX22
    s = ""
    for tabel in (LETTERS, LETTERS, LETTERS, ALFA[1:11], ALFA[1:], ALFA):
        n, r = divmod(n, len(tabel))
        s = tabel[r] + s
    if n:
        raise Ongeldig("roepnaam")
    if s.startswith("3D0") and s[3] != " ":
        s = "3DA0" + s[3:]
    elif s[0] == "Q" and s[1].isalpha():
        s = "3X" + s[1:]
    s = s.strip()
    if not re.fullmatch(r"[A-Z0-9]{1,3}[0-9][A-Z]{0,3}", s) or len(s) < 3 or not re.search("[A-Z]", s):
        raise Ongeldig("roepnaam")
    if p:
        s += "/P" if i3 == 2 else "/R"
    onthoud.append(s)
    return s


def lees_bericht(bits, namen):
    """77 bits -> tekst. Gooit Ongeldig bij onzin of een ongebruikt berichttype."""
    b = [int(k) for k in bits]
    i3, n3 = _getal(b[74:77]), _getal(b[71:74])
    onthoud = []
    if i3 in (1, 2):
        van = [_roep28(_getal(b[o:o + 28]), b[o + 28], i3, namen, onthoud) for o in (0, 29)]
        r, g = b[58], _getal(b[59:74])
        if van[1].startswith("CQ") or van[1] in ("DE", "QRZ"):
            raise Ongeldig("afzender")
        if g < MAXGRID:
            x = ("R " if r else "") + (chr(65 + g // 1800) + chr(65 + g // 100 % 18) + f"{g % 100:02d}")
        else:
            g -= MAXGRID
            if g > 135:
                raise Ongeldig("rapport")
            x = {0: "", 1: "", 2: "RRR", 3: "RR73", 4: "73"}.get(g) if g < 5 else f"{'R' if r else ''}{g - 35 - 101 * (g > 85):+03d}"
        tekst = " ".join(van + [x])
    elif i3 == 4:
        h, n58, om, rap, cq = _getal(b[:12]), _getal(b[12:70]), b[70], _getal(b[71:73]), b[73]
        s = ""
        for _ in range(11):
            n58, r = divmod(n58, 38)
            s = ALFA_SLASH[r] + s
        s = s.strip()
        if n58 or not re.fullmatch(r"[A-Z0-9/]{3,11}", s) or not re.search("[A-Z]", s):
            raise Ongeldig("roepnaam")
        onthoud.append(s)
        ander = namen.zoek(h, 12)
        if cq:
            tekst = f"CQ {s}"
        else:
            tekst = " ".join([s, ander] if om else [ander, s]) + ("", " RRR", " RR73", " 73")[rap]
    elif i3 == 0 and n3 == 0:
        n, s = _getal(b[:71]), ""
        for _ in range(13):
            n, r = divmod(n, 42)
            s = VRIJ[r] + s
        if n or not s.strip():
            raise Ongeldig("tekst")
        tekst = s
    elif i3 == 0 and n3 == 1:                         # DXpeditie: twee antwoorden in een bericht
        c = [_roep28(_getal(b[o:o + 28]), 0, 1, namen, onthoud) for o in (0, 28)]
        tekst = (f"{c[0]} RR73; {c[1]} {namen.zoek(_getal(b[56:66]), 10)} "
                 f"{2 * _getal(b[66:71]) - 30:+03d}")
    elif i3 == 0 and n3 == 5:
        tekst = f"{_getal(b[:71]):018X}".lstrip("0") or "0"
    else:
        raise Ongeldig(f"type {i3}.{n3}")
    for s in onthoud:
        namen.bewaar(s)
    return " ".join(tekst.split()), f"{i3}.{n3}" if i3 == 0 else str(i3)


# Meest voorkomende landen, op het begin van de roepnaam; de langste treffer telt.
LANDEN = {}
for _land, _begin in {
        "Nederland": "PA PB PC PD PE PF PG PH PI", "België": "ON OO OP OQ OR OS OT",
        "Duitsland": "DA DB DC DD DE DF DG DH DI DJ DK DL DM DN DO DP DQ DR", "Luxemburg": "LX",
        "Frankrijk": "F TM", "Engeland": "G M 2E", "Schotland": "GM MM 2M", "Wales": "GW MW 2W",
        "Noord-Ierland": "GI MI 2I", "Jersey": "GJ MJ 2J", "Guernsey": "GU MU 2U", "Man": "GD MD 2D",
        "Ierland": "EI EJ", "Spanje": "EA EB EC ED EE EF EG EH AM AN AO", "Balearen": "EA6 EB6 EC6",
        "Canarische Eilanden": "EA8 EB8 EC8", "Ceuta en Melilla": "EA9", "Portugal": "CR CS CT",
        "Madeira": "CT3 CR3 CS3", "Azoren": "CU", "Italië": "I", "Sardinië": "IS0 IM0", "Zwitserland": "HB",
        "Liechtenstein": "HB0", "Oostenrijk": "OE", "Denemarken": "OU OV OW OZ 5P 5Q", "Faeröer": "OY",
        "Groenland": "OX", "Noorwegen": "LA LB LC LD LE LF LG LH LI LJ LK LL LM LN", "Spitsbergen": "JW",
        "Zweden": "SA SB SC SD SE SF SG SH SI SJ SK SL SM 7S 8S", "Finland": "OF OG OH OI", "Åland": "OH0",
        "IJsland": "TF", "Estland": "ES", "Letland": "YL", "Litouwen": "LY",
        "Polen": "SN SO SP SQ SR 3Z HF", "Tsjechië": "OK OL", "Slowakije": "OM", "Hongarije": "HA HG",
        "Slovenië": "S5", "Kroatië": "9A", "Bosnië en Herzegovina": "E7", "Servië": "YT YU",
        "Montenegro": "4O", "Noord-Macedonië": "Z3", "Kosovo": "Z6", "Albanië": "ZA", "Roemenië": "YO YP YQ YR",
        "Bulgarije": "LZ", "Moldavië": "ER", "Griekenland": "SV SW SX SY SZ J4", "Kreta": "SV9 SW9",
        "Cyprus": "5B C4 P3 H2", "Malta": "9H", "Turkije": "TA TB TC YM", "Oekraïne":
        "UR US UT UU UV UW UX UY UZ EM EN EO", "Belarus": "EU EV EW", "Rusland": "R UA UB UC UD UE UF UG UH UI",
        "Kaliningrad": "UA2 RA2 RK2 RN2", "Georgië": "4L", "Armenië": "EK", "Azerbeidzjan": "4J 4K",
        "Kazachstan": "UN UO UP UQ", "Oezbekistan": "UJ UK UL UM", "Kirgizië": "EX", "Israël": "4X 4Z",
        "Libanon": "OD", "Syrië": "YK", "Jordanië": "JY", "Irak": "YI", "Iran": "EP", "Koeweit": "9K",
        "Saoedi-Arabië": "HZ 7Z 8Z", "Ver. Arabische Emiraten": "A6", "Qatar": "A7", "Bahrein": "A9", "Oman": "A4",
        "India": "VU AT", "Pakistan": "AP", "Sri Lanka": "4S", "Bangladesh": "S2", "Nepal": "9N",
        "China": "B", "Taiwan": "BM BN BO BP BQ BU BV BW BX", "Hongkong": "VR", "Mongolië": "JT JU JV",
        "Japan": "JA JB JC JD JE JF JG JH JI JJ JK JL JM JN JO JP JQ JR JS 7J 7K 7L 7M 7N 8J",
        "Zuid-Korea": "HL DS DT 6K 6L 6M 6N", "Thailand": "HS E2", "Vietnam": "XV 3W", "Maleisië": "9M",
        "Singapore": "9V", "Indonesië": "YB YC YD YE YF YG YH 7A 7B 8A", "Filipijnen": "DU DV DW DX DY DZ 4F",
        "Australië": "VK AX", "Nieuw-Zeeland": "ZL ZM",
        "Verenigde Staten": "K N W AA AB AC AD AE AF AG AI AJ AK", "Hawaï": "KH6 AH6 NH6 WH6",
        "Alaska": "KL AL NL WL", "Puerto Rico": "KP3 KP4 NP3 NP4 WP3 WP4", "Canada": "VA VB VC VD VE VY VO",
        "Mexico": "XE XF 4A", "Cuba": "CO CM", "Dominicaanse Republiek": "HI", "Jamaica": "6Y",
        "Guatemala": "TG", "Costa Rica": "TI", "Panama": "HP HO", "Colombia": "HK HJ", "Venezuela": "YV YY",
        "Curaçao": "PJ2", "Bonaire": "PJ4", "Sint Maarten": "PJ7", "Aruba": "P4", "Suriname": "PZ",
        "Ecuador": "HC HD", "Peru": "OA OB OC", "Brazilië": "PP PQ PR PS PT PU PV PW PX PY ZV ZW ZX ZY ZZ",
        "Bolivia": "CP", "Paraguay": "ZP", "Uruguay": "CX CV", "Chili": "CA CB CC CD CE XQ XR",
        "Argentinië": "LO LP LQ LR LS LT LU LV LW", "Marokko": "CN", "Algerije": "7X", "Tunesië": "3V",
        "Egypte": "SU", "Ethiopië": "ET", "Kenia": "5Z", "Tanzania": "5H", "Uganda": "5X", "Nigeria": "5N",
        "Ghana": "9G", "Senegal": "6W", "Kaapverdië": "D4", "Angola": "D2", "Namibië": "V5",
        "Botswana": "A2", "Zimbabwe": "Z2", "Zambia": "9J", "Zuid-Afrika": "ZR ZS ZT ZU", "Mauritius": "3B8",
        "Réunion": "FR", "Madagaskar": "5R", "Martinique": "FM", "Guadeloupe": "FG", "Frans-Guyana": "FY",
        "Nieuw-Caledonië": "FK", "Frans-Polynesië": "FO"}.items():
    for _b in _begin.split():
        LANDEN[_b] = _land


def land(call):
    call = call.strip("<>").split("/")[0]
    return next((LANDEN[call[:n]] for n in (3, 2, 1) if call[:n] in LANDEN), "")


def locator(loc):
    """Midden van een vak als JO22 -> (breedte, lengte)."""
    lon = (ord(loc[0]) - 65) * 20 + int(loc[2]) * 2 - 180 + 1
    lat = (ord(loc[1]) - 65) * 10 + int(loc[3]) - 90 + 0.5
    return lat, lon


ROEP = r"(<[A-Z0-9/.]+>|(?=[A-Z0-9/]*[A-Z])(?=[A-Z0-9/]*[0-9])[A-Z0-9/]{3,11})"


def uitleg(tekst, soort):
    """(betekenis in gewoon Nederlands, (breedte, lengte) of None)"""
    def wie(c):
        plaats = land(c)
        c = "een onbekend station" if c == "<...>" else c.strip("<>")
        return f"{c} ({plaats})" if plaats else c
    if soort == "0.0":
        return "vrije tekst", None
    if soort == "0.5":
        return "telemetrie (ruwe gegevens)", None
    if m := re.fullmatch(rf"{ROEP} RR73; {ROEP} {ROEP} ([+-]\d\d)", tekst):
        return f"{wie(m[3])} rondt af met {wie(m[1])} en hoort {wie(m[2])} met {int(m[4])} dB", None
    if m := re.fullmatch(rf"(?:CQ|QRZ)(?: ([A-Z]{{1,4}}|\d{{3}}))? {ROEP}(?: ([A-R]{{2}}\d\d))?", tekst):
        extra = f" [{m[1]}]" if m[1] else ""
        return (f"{wie(m[2])} roept wie er wil antwoorden{extra}" + (f", vak {m[3]}" if m[3] else ""),
                locator(m[3]) if m[3] else None)
    if m := re.fullmatch(rf"(DE|{ROEP}) {ROEP}(?: (.+))?", tekst):
        naar, van, x = m[1], m[3], m[4] or ""
        kop = f"{wie(van)} aan {wie(naar)}: " if naar != "DE" else f"{wie(van)}: "
        if x == "RR73":
            return kop + "alles ontvangen, groeten", None
        if x == "RRR":
            return kop + "alles ontvangen", None
        if x == "73":
            return kop + "groeten", None
        if g := re.fullmatch(r"(R ?)?([A-R]{2}\d\d)", x):
            return kop + f"antwoord, ik zit in vak {g[2]}", locator(g[2])
        if g := re.fullmatch(r"(R?)([+-]\d\d)", x):
            return kop + ("ontvangen, en " if g[1] else "") + f"ik hoor je met {int(g[2])} dB", None
        return kop + (x or "oproep"), None
    return "", None


@dataclass
class Bericht:
    tijd: datetime
    begin: float             # s vanaf het begin van de invoer
    freq: float
    snr: int
    tekst: str
    soort: str
    betekenis: str
    lat: float | None = None
    lon: float | None = None

    @property
    def regel(self):
        return f"{self.snr:+03d} dB  {self.freq:4.0f} Hz  {self.tekst}"


# --------------------------------------------------------------------------- signaal

class Bemonsteraar:
    """Zet een doorlopende stroom om naar 8 kHz, per seconde met FFT's en overlap."""

    def __init__(self, fs):
        self.fs, self.rest = int(fs), np.zeros(int(fs) // 5, np.float32)

    def __call__(self, x):
        self.rest = np.concatenate([self.rest, np.asarray(x, np.float32)])
        fs, rand, uit = self.fs, self.fs // 5, []
        while len(self.rest) >= fs + 2 * rand:
            uit.append(self._blok(self.rest[:fs + 2 * rand]))
            self.rest = self.rest[fs:]
        return np.concatenate(uit) if uit else np.zeros(0, np.float32)

    def _blok(self, x):
        n = len(x)
        m = round(n * FS / self.fs)
        s = np.fft.rfft(x)
        f = np.arange(len(s)) * self.fs / n
        s = s * np.clip((3950 - f) / 250, 0, 1)
        t = np.zeros(m // 2 + 1, complex)
        k = min(len(s), len(t))
        t[:k] = s[:k]
        y = np.fft.irfft(t, m) * m / n
        r = round(m / 7)                             # rand van 0,2 s
        return y[r:r + FS].astype(np.float32)


def _puls():
    k = math.pi * math.sqrt(2 / math.log(2)) * 2.0
    t = np.arange(3 * SYM) / SYM - 1.5
    return np.array([(math.erf(k * (v + .5)) - math.erf(k * (v - .5))) / 2 for v in t])


PULS = _puls()


def golf(tn, freq):
    """Complexe FT8-golf (GFSK) op de interne bemonstering."""
    dphi = np.zeros((NSYM + 2) * SYM)
    for i, t in enumerate(np.r_[tn[0], tn, tn[-1]]):
        a, b = (i - 1) * SYM, (i + 2) * SYM
        p = PULS[max(0, -a):3 * SYM - max(0, b - len(dphi))]
        dphi[max(0, a):min(b, len(dphi))] += t * p
    dphi = 2 * np.pi * (dphi[SYM:-SYM] * TOON + freq) / FS
    fase = np.concatenate([[0], np.cumsum(dphi)[:-1]])
    g = np.exp(1j * fase)
    r = SYM // 8
    op = (1 - np.cos(np.pi * np.arange(r) / r)) / 2
    g[:r] *= op
    g[-r:] *= op[::-1]
    return g



_LP = 1600
_lp = np.cos(np.pi * np.arange(-_LP // 2, _LP // 2 + 1) / _LP) ** 2
_lp /= _lp.sum()
_LP_N = 1 << 17
_LP_F = np.fft.fft(np.roll(np.pad(_lp, (0, _LP_N - len(_lp))), -(_LP // 2)))
_LP_RAND = np.fft.ifft(np.fft.fft(np.pad(np.ones(DUUR), (0, _LP_N - DUUR))) * _LP_F).real[:DUUR]

# tussenstap op 200 Hz: 32 monsters per symbool
FS2, SYM2 = 200, 32
_t2 = np.arange(SYM2) / FS2
_SYNCGOLF = np.exp(-2j * np.pi * TOON * COSTAS[:, None] * _t2)                    # 7 x 32
_BITS = {n: np.array([[k >> (3 * n - 1 - b) & 1 for b in range(3 * n)] for k in range(8 ** n)], bool)
         for n in (1, 2, 3)}


class Ft8Decoder:
    RONDES = 3

    def __init__(self, fs, meld=lambda b: None):
        self.fs, self.meld, self.niveau_db = int(fs), meld, -120.0
        self.naar8k = Bemonsteraar(fs)
        # aanloop van stilte, zodat een net begonnen uitzending ook gevonden wordt
        self.a = np.zeros(int(2.5 * FS), np.float32)
        self.basis = -len(self.a)                    # monsternummer van a[0]
        self.volgende = self.basis                   # eerste begintijd die nog gezocht moet worden
        self.stuk = VENSTER
        self.fase = []                               # begintijden, voor de ligging van de rondes
        self.namen, self.gezien, self.start = Roepnamen(), [], None

    def verwerk(self, x):
        if self.start is None:
            self.start = datetime.now() - timedelta(seconds=len(x) / self.fs)
        if len(x):
            self.niveau_db = 20 * math.log10(max(float(np.sqrt(np.mean(np.square(x)))), 1e-6))
        self._voeg_toe(self.naar8k(x))

    def _voeg_toe(self, y):
        self.a = np.concatenate([self.a, y])
        while self.basis + len(self.a) >= self.volgende + self.stuk + DUUR + RAND:
            self._ronde()

    def sluit(self):
        if self.start is None:
            return
        self.verwerk(np.zeros(int(1.6 * self.fs), np.float32))
        eind = self.basis + len(self.a)
        while self.volgende < eind - 0.6 * DUUR:
            tekort = self.volgende + self.stuk + DUUR + RAND - self.basis - len(self.a)
            self.a = np.concatenate([self.a, np.zeros(max(0, tekort), np.float32)])
            self._ronde()

    # -- een ronde: alle uitzendingen die in dit stuk van 5 s beginnen

    def _ronde(self):
        o = self.volgende - self.basis - RAND        # begin van het werkstuk in a
        n = self.stuk + DUUR + 2 * RAND
        n += -n % (SYM * 5)
        x = np.zeros(n, np.float32)
        b = self.a[max(0, o):o + n]
        x[max(0, -o):max(0, -o) + len(b)] = b
        if np.abs(x).max() > 1e-7:
            nieuw = self._decodeer(x)
            for t0, f, snr, tekst, soort in sorted(nieuw, key=lambda m: m[1]):
                self._meld(self.volgende - RAND + t0, f, snr, tekst, soort)
        i = slice(max(0, o), min(len(self.a), o + n))
        self.a[i] = x[max(0, -o):max(0, -o) + i.stop - i.start]        # zonder de gelezen signalen
        self.volgende += self.stuk
        self.stuk = VENSTER
        if len(self.fase) >= 3:                      # leg de grens ver van de begintijden af
            h = np.angle(np.mean(np.exp(2j * np.pi * np.array(self.fase[-60:]) / (15 * FS))))
            grens = h / (2 * np.pi) * 15 * FS + 2.5 * FS
            schuif = (grens - self.volgende) % VENSTER
            self.stuk = int(schuif if schuif >= VENSTER / 2 else schuif + VENSTER)
        weg = self.volgende - 2 * RAND - self.basis
        if weg > 0:
            self.a, self.basis = self.a[weg:], self.basis + weg

    def _meld(self, t0, f, snr, tekst, soort):
        self.gezien = [g for g in self.gezien if t0 - g[0] < 7 * FS]
        if any(g[1] == tekst for g in self.gezien):
            return
        self.gezien.append((t0, tekst))
        self.fase.append(t0)
        betekenis, plek = uitleg(tekst, soort)
        s = t0 / FS
        self.meld(Bericht(self.start + timedelta(seconds=s), s, f, snr, tekst, soort, betekenis,
                          *(plek or (None, None))))

    def _decodeer(self, x):
        """Zoekt, leest, trekt het gelezene af en zoekt opnieuw. Past x aan."""
        uit = {}
        for ronde in range(self.RONDES):
            kand, vloer = self._zoek(x)
            if not len(kand):
                break
            gevonden = 0
            for t0, f, code, tekst, soort in self._lees(x, kand):
                # aftrekken, ook als het bericht al eens gelezen is (rest van hetzelfde signaal)
                p = self._trek_af(x, tonen(code), t0, f)
                gevonden += 1
                if tekst not in uit:
                    n0 = vloer[min(int(f / (TOON / 2)), len(vloer) - 1)]
                    snr = 10 * math.log10(max(p, 1e-20) / (n0 * 2500))
                    uit[tekst] = (t0, f, max(-24, round(snr)), tekst, soort)
            if not gevonden:
                break
        return list(uit.values())

    def _zoek(self, x):
        """Costas-patronen in het spectrogram -> [(monster, Hz)] en de ruisvloer per bin (per Hz)."""
        nt = (len(x) - SYM) // STAP + 1
        S = np.empty((nt, SYM + 1), np.float32)
        for i in range(0, nt, 64):
            k = np.arange(i, min(i + 64, nt))[:, None] * STAP + np.arange(SYM)
            S[k[:, 0] // STAP] = np.abs(np.fft.rfft(x[k], 2 * SYM, axis=1)) ** 2
        leeg = S.sum(axis=1) <= 0
        # vloer: mediaan in de tijd (ruis is exponentieel verdeeld: gedeeld door ln 2), dan glad
        vol = S[~leeg] if (~leeg).any() else S
        med = np.median(vol, axis=0) / math.log(2)
        k = 24
        rij = np.lib.stride_tricks.sliding_window_view(np.pad(med, k, mode="edge"), 2 * k + 1)
        glad = np.percentile(rij, 30, axis=1) + 1e-20
        vloer = 2 * glad / (SYM * FS)                # eenzijdige ruisdichtheid

        b0, b1 = int(F_LAAG / 3.125), int(F_HOOG / 3.125)
        nl = self.stuk // STAP + 2 * (RAND // STAP // 2)
        l0 = RAND // STAP - RAND // STAP // 2
        t = l0 + np.arange(nl)
        P = S[:, b0:b1 + 14] / glad[b0:b1 + 14]
        nb = b1 - b0
        blok = []
        for o in (0, 36, 72):
            tref = np.zeros((nl, nb), np.float32)
            alles = np.zeros((nl, nb), np.float32)
            for i, c in enumerate(COSTAS):
                r = P[t + 4 * (o + i)]
                tref += r[:, 2 * c:2 * c + nb]
                for d in range(7):
                    alles += r[:, 2 * d:2 * d + nb]
            blok.append((tref, (alles - tref) / 6))
        def verh(deel):
            return sum(d[0] for d in deel) / (sum(d[1] for d in deel) + 0.3)
        q = np.maximum(verh(blok), np.maximum(verh(blok[1:]), verh(blok[:2])) * 0.9)
        # toppen in een omgeving van 3 bins en 5 tijdstappen
        om = np.pad(q, ((2, 2), (1, 1)), constant_values=-1)
        w = np.lib.stride_tricks.sliding_window_view(om, (5, 3)).max(axis=(2, 3))
        i, j = np.nonzero((q >= w) & (q > 1.45))
        volg = np.argsort(-q[i, j])[:220]
        return [((l0 + a) * STAP, (b0 + b) * 3.125) for a, b in zip(i[volg], j[volg])], vloer

    def _lees(self, x, kand):
        n = len(x)
        X = np.fft.rfft(x)
        df = FS / n
        n2 = n * FS2 // FS
        t0 = np.array([k[0] for k in kand]) // (FS // FS2)
        f0 = np.round(np.array([k[1] for k in kand]) / df).astype(int)
        # band van -1,5 tot 8,5 tonen rond elke kandidaat, met zachte randen
        laag, hoog = round(-1.5 * TOON / df), round(8.5 * TOON / df)
        k = np.arange(laag, hoog + 1)
        rand = np.clip(np.minimum(k - laag, hoog - k) / (TOON / df), 0, 1)
        Y = np.zeros((len(kand), n2), np.complex64)
        idx = np.clip(f0[:, None] + k, 0, len(X) - 1)
        Y[:, k % n2] = X[idx] * (0.5 - 0.5 * np.cos(np.pi * rand))
        y = np.fft.ifft(Y, axis=1).astype(np.complex64)
        y = np.concatenate([y, np.zeros((len(y), 1), np.complex64)], axis=1)
        rijen = np.arange(len(kand))

        def pak(t, sym):
            """Monsters van de symbolen `sym` bij begintijden t (C x ...), buiten het stuk nul."""
            i = t[..., None, None] + sym[:, None] * SYM2 + np.arange(SYM2)
            return np.where((i < 0) | (i >= n2), n2, i)

        def sync(t, draai=None, los=False):
            """Costas-sterkte, coherent per blok of (los) per symbool; t: C x T."""
            m = y[rijen[:, None, None, None], pak(t, SYNC)]                   # C T 21 32
            m = m.reshape(*t.shape, 3, 7, SYM2)
            if los:                                  # ongevoelig voor een kleine afstemfout
                return (np.abs(np.einsum("ctbks,ks->ctbk", m, _SYNCGOLF)) ** 2).sum(axis=(2, 3))
            if draai is None:
                s = np.einsum("ctbks,ks->ctb", m, _SYNCGOLF)
            else:
                g = _SYNCGOLF * np.exp(-2j * np.pi * draai[:, None, None]
                                       * (np.arange(7)[:, None] * SYM2 + np.arange(SYM2)) / FS2)
                s = np.einsum("cbks,fks->cfb", m[:, 0], g)
            return (np.abs(s) ** 2).sum(axis=2)

        dt = np.arange(-6, 7)
        t0 = t0 + dt[sync(t0[:, None] + dt, los=True).argmax(axis=1)]
        df2 = np.arange(-2.5, 2.51, 0.25)
        fijn = df2[sync(t0[:, None], df2).argmax(axis=1)]
        y[:, :n2] *= np.exp(-2j * np.pi * fijn[:, None] * np.arange(n2) / FS2).astype(np.complex64)
        dt = np.arange(-3, 4)
        t0 = t0 + dt[sync(t0[:, None] + dt).argmax(axis=1)]

        m = y[rijen[:, None, None], pak(t0, np.arange(NSYM))]                 # C 79 32
        cs = np.fft.fft(m, axis=2)[:, :, :8]
        a = np.abs(cs)
        ns = (a[:, SYNC].argmax(axis=2) == np.tile(COSTAS, 3)).sum(axis=1)
        goed = ns > 6
        if not goed.any():
            return
        cs, t0, ns, fijn, f0 = cs[goed], t0[goed], ns[goed], fijn[goed], f0[goed]
        llr = self._zacht(cs)                                                 # C 4 174
        C = len(cs)
        ok, bits, som = bp(llr.reshape(-1, 174))
        ok, bits, som = ok.reshape(C, 4), bits.reshape(C, 4, 174), som.reshape(C, 4, 174)
        gehad = set()
        for c in np.argsort(-ns, kind="stable"):
            code = next((b for g, b in zip(ok[c], bits[c]) if g and crc_goed(b)), None)
            via_osd = code is None
            if via_osd and ns[c] >= 8:
                for s in (llr[c, 0], som[c, 0], som[c, 1], som[c, 2]):
                    b = osd(s)
                    if crc_goed(b) and self._aannemelijk(b, llr[c], ns[c]):
                        code = b
                        break
            if code is None or code.tobytes() in gehad:
                continue
            try:
                tekst, soort = lees_bericht(code[:77], self.namen)
            except Ongeldig:
                continue
            if via_osd and soort in ("0.0", "0.1", "0.5"):
                continue
            gehad.add(code.tobytes())
            yield int(t0[c]) * (FS // FS2), f0[c] * df + fijn[c], code, tekst, soort

    @staticmethod
    def _aannemelijk(b, llr, ns):
        """OSD vindt altijd iets; laat alleen door wat goed bij het ontvangen signaal past."""
        fout = ((llr[0] > 0) != b.astype(bool))
        afstand = (np.abs(llr[0]) * fout).sum() / np.abs(llr[0]).sum()
        return fout.sum() <= MAX_FOUT and afstand <= MAX_AFSTAND

    @staticmethod
    def _zacht(cs):
        """Zachte bits uit 1, 2 en 3 symbolen samen, plus een genormeerde variant."""
        C = len(cs)
        halven = np.stack([cs[:, 7:36], cs[:, 43:72]], axis=1)[..., GRAY]     # C 2 29 8, op bitvolgorde
        halven = np.concatenate([halven, np.zeros((C, 2, 1, 8), cs.dtype)], axis=2)
        uit = []
        for n in (1, 2, 3):
            h = halven.reshape(C, 2, 30 // n, n, 8)
            s = h[..., 0, :]
            for i in range(1, n):
                s = (s[..., :, None] + h[..., i, None, :]).reshape(C, 2, 30 // n, -1)
            s = np.abs(s)
            hoog = np.stack([s[..., _BITS[n][:, b]].max(axis=-1) for b in range(3 * n)], axis=-1)
            laag = np.stack([s[..., ~_BITS[n][:, b]].max(axis=-1) for b in range(3 * n)], axis=-1)
            uit.append((hoog - laag).reshape(C, 2, 90)[:, :, :87].reshape(C, 174))
            if n == 1:
                m = np.maximum(hoog, laag).max(axis=-1, keepdims=True) + 1e-20
                norm = ((hoog - laag) / m).reshape(C, 2, 90)[:, :, :87].reshape(C, 174)
        uit.append(norm)
        L = np.stack(uit, axis=1)
        return (2.83 * L / (L.std(axis=2, keepdims=True) + 1e-20)).astype(np.float32)

    @staticmethod
    def _trek_af(x, tn, t0, f):
        """Schat de sterkte in de tijd van het gelezen signaal en trekt het af. Geeft het vermogen."""
        g = golf(tn, f)
        a, b = max(0, t0), min(len(x), t0 + DUUR)
        g[:a - t0] = 0
        g[b - t0:] = 0
        s = np.zeros(DUUR, complex)
        s[a - t0:b - t0] = x[a:b] * np.conj(g[a - t0:b - t0])
        amp = np.fft.ifft(np.fft.fft(s, _LP_N) * _LP_F)[:DUUR] / _LP_RAND
        x[a:b] -= 2 * (amp * g).real[a - t0:b - t0].astype(np.float32)
        return float(2 * np.mean(np.abs(amp) ** 2))


MAX_FOUT, MAX_AFSTAND = 40, 0.13


# --------------------------------------------------------------------------- opslaan en venster

def schrijf_log(b, map_=UITVOERMAP):
    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    pad = map_ / f"ft8_{b.tijd:%Y-%m-%d}.txt"
    with open(pad, "a", encoding="utf-8") as f:
        f.write(f"{b.tijd:%H:%M:%S}  {b.regel:45}  {b.betekenis}\n")
    return pad


class Venster(BasisVenster):
    TITEL = "FT8-decoder"
    KOLOMMEN = (("tijd", "Tijd", 75), ("snr", "Sterkte", 70), ("freq", "Toon", 70),
                ("tekst", "Bericht", 230), ("inhoud", "Betekenis", 520))
    DECODER = Ft8Decoder
    WAT = "berichten"

    @staticmethod
    def rij(b):
        return f"{b.tijd:%H:%M:%S}", f"{b.snr} dB", f"{b.freq:.0f} Hz", b.tekst, b.betekenis

    bewaar = staticmethod(schrijf_log)


def decodeer_wav(pad, uitmap=UITVOERMAP):
    fs, x = lees_wav(pad)
    uit = []
    d = Ft8Decoder(fs, uit.append)
    d.verwerk(x)
    d.sluit()
    for b in uit:
        schrijf_log(b, uitmap)
        print(f"{b.begin:6.1f} s  {b.regel:45}  {b.betekenis}")
    return uit


def main():
    ap = argparse.ArgumentParser(description="FT8-decoder")
    ap.add_argument("--wav", help="decodeer dit WAV-bestand zonder venster")
    ap.add_argument("--map", default=UITVOERMAP, type=Path, help="map voor het logbestand")
    a = ap.parse_args()
    if a.wav:
        print(f"{len(decodeer_wav(a.wav, a.map))} berichten")
        return
    try:                                         # scherp venster bij schermschaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    Venster(a.map).root.mainloop()


if __name__ == "__main__":
    main()

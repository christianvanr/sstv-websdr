"""Test packet_decoder.py met zelf gemoduleerde AX.25-pakketten en APRS-voorbeelden.

    python test_packet.py
"""
import sys

import numpy as np

import packet_decoder as pd

BERICHTEN = [
    ("PA0ABC-9", "APRS", ["PI1XYZ*", "WIDE2-1"], b"!5223.10N/00438.20E>090/036/A=000033Test"),
    ("PA0ABC", "APRS", ["WIDE1-1"], b"@211200z5223.10N/00438.20E_220/004g009t043h87b10132"),
    ("PI8ABC-1", "APZ001", [], b":PA0ABC-9 :Hallo daar{12"),
    ("PA3XYZ", "APRS", ["WIDE1-1", "WIDE2-2"], b">QRV op 145.500 \xff\xff\xff\x7e\x7e"),
]


def adres(naam, h=False, laatste=False):
    n, _, s = naam.partition("-")
    return bytes(ord(c) << 1 for c in n.ljust(6)) + bytes([0x60 | h << 7 | int(s or 0) << 1 | laatste])


def frame(van, naar, via, info, ctl=b"\x03\xf0"):
    a = adres(naar) + adres(van, laatste=not via)
    for i, v in enumerate(via):
        a += adres(v.rstrip("*"), v.endswith("*"), i == len(via) - 1)
    d = a + ctl + info
    return d + pd.crc_x25(d).to_bytes(2, "little")


def audio(d, fs=48000, demping=0.0, ppm=0, vlaggen=40):
    """demping: hoeveel dB 2200 Hz zwakker is dan 1200 Hz."""
    bits, enen = [], 0
    for b in d:
        for i in range(8):
            bit = b >> i & 1
            bits.append(bit)
            enen = enen + 1 if bit else 0
            if enen == 5:
                bits.append(0)
                enen = 0
    vlag = [0, 1, 1, 1, 1, 1, 1, 0]
    bits = np.array(vlag * vlaggen + bits + vlag * 3)
    mark = np.cumsum(bits == 0) % 2 == 0                # NRZI: 0 = wissel van toon
    per = fs / 1200 * (1 + ppm * 1e-6)
    m = mark[np.minimum((np.arange(int(len(bits) * per)) / per).astype(int), len(bits) - 1)]
    fase = 2 * np.pi * np.cumsum(np.where(m, 1200, 2200)) / fs
    return 0.3 * np.sin(fase) * np.where(m, 1, 10 ** (-demping / 20))


def reeks(n, fs=48000, snr=None, **k):
    """n pakketten met pauzes; ruis (SNR in 3 kHz) loopt door, zoals bij open squelch."""
    delen, verwacht = [np.zeros(fs // 2)], []
    for i in range(n):
        van, naar, via, info = BERICHTEN[i % len(BERICHTEN)]
        info = info + b" nr%d" % i
        delen += [audio(frame(van, naar, via, info), fs, **k), np.zeros(fs // 3 + 97 * i)]
        verwacht.append(info)
    x = np.concatenate(delen)
    if snr is not None:
        x = x + np.random.default_rng(1).normal(
            0, 0.3 / np.sqrt(2) / 10 ** (snr / 20) * np.sqrt(fs / 6000), len(x))
    return x, verwacht


def decodeer(x, fs=48000):
    uit = []
    d = pd.PacketDecoder(fs, uit.append)
    for i in range(0, len(x), 2400):                    # blokken zoals live
        d.verwerk(x[i:i + 2400])
    d.sluit()
    return uit


def main():
    fout = 0

    def meld(naam, ok, tekst=""):
        nonlocal fout
        fout += not ok
        print("ok  " if ok else "FOUT", naam, tekst, flush=True)

    meld("controlesom", pd.crc_x25(b"123456789") == 0x906E)
    for naam, minimaal, k in (
            ("schoon", 40, {}),
            ("44,1 kHz", 40, dict(fs=44100)),
            ("2200 Hz 6 dB zwakker, ruis 15 dB", 38, dict(demping=6, snr=15)),
            ("2200 Hz 6 dB sterker, ruis 15 dB", 38, dict(demping=-6, snr=15)),
            ("klok +5000 ppm, ruis 15 dB", 38, dict(ppm=5000, snr=15)),
            ("ruis 10 dB", 32, dict(snr=10)),
            ("ruis 6 dB (ter informatie)", 0, dict(snr=6))):
        x, v = reeks(40, **k)
        uit = [p.info for p in decodeer(x, k.get("fs", 48000))]
        vals = [i for i in uit if i not in v]
        meld(naam, len(uit) >= minimaal and not vals and len(uit) == len(set(uit)),
             f"{len(uit)}/40 ontvangen, {len(vals)} onjuist")
    uit = decodeer(np.random.default_rng(3).normal(0, 0.1, 48000 * 180))
    meld("3 minuten ruis", not uit, f"{len(uit)} valse pakketten")

    p = decodeer(audio(frame(*BERICHTEN[0])))[0]
    meld("adressen", p.regel == "PA0ABC-9>APRS,PI1XYZ*,WIDE2-1:" + BERICHTEN[0][3].decode(), p.regel)
    p = decodeer(audio(frame("PA0ABC", "PI8ABC", [], b"", b"\x3f")))[0]
    meld("verbinding", p.soort == "Verbinden" and p.tekst == "", p.soort)

    def aprs(naam, naar, info, soort, plek, *stukken):
        s, t, q = pd.lees_aprs(naar, info)
        goed = s == soort and all(k in t for k in stukken) and (
            plek is None and q is None or q and np.allclose(q, plek, atol=1e-4))
        meld(f"APRS {naam}", bool(goed), f"[{s}] {t}")

    aprs("positie", "APRS", BERICHTEN[0][3], "Positie", (52.385, 4.63667), "67 km/u", "10 m hoog", "Test")
    aprs("weer", "APRS", BERICHTEN[1][3], "Weer", (52.385, 4.63667), "6,1 °C", "1013,2 hPa", "87%")
    aprs("bericht", "APRS", BERICHTEN[2][3], "Bericht", None, "PA0ABC-9: Hallo daar")
    # voorbeelden uit de APRS-specificatie 1.0.1
    aprs("gecomprimeerd", "APRS", b"=/5L!!<*e7>7P[", "Positie", (49.5, -72.75), "67 km/u", "88°")
    aprs("Mic-E", "S32UVT", b'`(_fn"Oj/', "Positie", (33.42733, -112.129), "37 km/u", "251°")
    aprs("object", "APRS", b";LEADER   *092345z4903.50N/07201.75W>088/036", "Object",
         (49.05833, -72.02917), "LEADER")
    # echt ontvangen via een WebSDR op 144,800 MHz
    aprs("doorgegeven", "APDW14", b"}PE1PEX-13>APRS,TCPIP,PI1DRV*:!5212.32N/00451.28E_106/004g004t044r000"
         b"P000h89b10028L000Ecowitt HP2564 WX", "Weer", (52.20533, 4.85467), "van PE1PEX-13", "6,7 °C")
    aprs("doorgegeven, kapot", "APDW14", b"}zomaar iets", "Doorgegeven", None, "zomaar iets")
    aprs("doorgegeven, genest", "APDW14", b"}A1A>B:}C1C>D:>x", "Doorgegeven", None)
    aprs("onzin", "APRS", b"!zomaar tekst", "Overig", None, "zomaar")
    print("alles geslaagd" if not fout else f"{fout} fout")
    sys.exit(bool(fout))


if __name__ == "__main__":
    main()

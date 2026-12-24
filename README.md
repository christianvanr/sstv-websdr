# Alles-in-één decoder

Dubbelklik op `start_alles.cmd`. Dit programma herkent zelf wat er klinkt en decodeert het: SSTV, FT8,
packet/APRS, page (POCSAG), D-STAR, weerfax en morse. Verdraai de WebSDR gerust terwijl het loopt.

1. Kies het apparaat waarop je browser speelt en klik **Start**. Sluit de losse decoders, anders wordt
   alles dubbel bewaard.
2. Bovenin staat wat er nu te horen is; het bijbehorende lampje wordt groen.
3. Links komen de berichten, rechts de SSTV-beelden en weerkaarten. Klik op een regel met een beeld om het
   terug te zien, dubbelklik om het te openen. **Op kaart** werkt bij berichten met een positie.

**De WebSDR moet wel zelf op de goede mode staan**, want dat kan een programma niet aan het geluid
veranderen:

| Signaal | Mode op de WebSDR | Herkend na |
|---|---|---|
| FT8 | USB, breed filter | 15 tot 30 s |
| SSTV | USB (onder 10 MHz vaak LSB), op 2 m vaak FM | meteen bij het begin, anders ongeveer 12 s |
| Packet, page, D-STAR | FM | bij het eerste goede bericht |
| Weerfax | USB, 1,9 kHz onder de frequentie | alleen vanaf de starttoon |
| Morse | CW of USB/LSB | na ongeveer 5 letters |

- SSTV herkent hij ook midden in een beeld, aan het ritme van de lijnen. Je mist dan het deel ervoor.
- Draai je weg tijdens een SSTV-beeld, dan stopt het beeld na 15 seconden en wordt het bewaard.
- Spraak, FT4, DMR, C4FM en andere signalen leest hij niet; er staat dan "Geluid, maar niets herkend".
- Alles komt in dezelfde bestanden in `ontvangen` als bij de losse programma's.
- WAV zonder venster: `.\.venv\Scripts\python.exe alles_decoder.py --wav opname.wav`

`test_alles.py` test elk signaal apart, omschakelen zonder pauze, alle 11 SSTV-modes vanaf halverwege het
beeld, en of hij niets verzint bij ruis, spraak en losse tonen. Echte SSTV-opnames uit `ontvangen` gaan mee,
ook zonder hun begin.

# SSTV-decoder voor WebSDR

Decodeert SSTV live uit de systeemaudio van Windows, dus uit wat je browser afspeelt. Een
virtuele audiokabel is niet nodig. WAV-bestanden kunnen ook.

## Voorbeelden

Drie beelden die deze decoder live via een WebSDR heeft ontvangen:

| Scottie S1, 22-12-2026 | Martin M1, 22-12-2026 | Martin M1, 21-12-2026 |
| :---: | :---: | :---: |
| ![Scottie S1](voorbeelden/sstv_2026-12-22_210049_Scottie-S1.png) | ![Martin M1](voorbeelden/sstv_2026-12-22_102631_Martin-M1.png) | ![Martin M1](voorbeelden/sstv_2026-12-21_205217_Martin-M1.png) |

## Installeren

Nodig: Windows en Python 3.13 (64-bit). In deze map staat al een ingerichte omgeving, `.venv`.
Op een andere computer maak je die zo:

```powershell
winget install --id Python.Python.3.13 -e --scope user
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pillow PyAudioWPatch
```

## Starten

Dubbelklik op `start.cmd`, of start vanuit PowerShell:

```powershell
.\.venv\Scripts\python.exe sstv_decoder.py
```

1. Open de WebSDR in je browser, stem af en zorg dat je geluid hoort.
2. Kies bij **Audio** de uitvoer waarop de browser speelt. De standaarduitvoer staat bovenaan.
3. Klik **Start**. Zodra een VIS-code langskomt, verschijnt het beeld regel voor regel.
4. Elk beeld komt in `ontvangen`, bijvoorbeeld `sstv_2026-12-21_143012_Martin-M1.png`.

- Bij elk live beeld komt ook het geluid, met dezelfde naam en `.wav` erachter. Zo kun je een
  mislukt beeld later opnieuw decoderen. Dat kost bijna 6 MB per minuut, dus ruim `ontvangen` af en
  toe op.
- **VIS gemist?** Kies de mode en klik **Nu starten in deze mode**. Het beeld begint dan bij de
  lijn die op dat moment binnenkomt.
- **Beeld afronden** en **Stop** bewaren ook een half beeld, vanaf 5% van de lijnen.
- **Scherm wissen** maakt alleen het scherm leeg. Een beeld dat nog binnenkomt, loopt door en wordt
  compleet bewaard.
- Andere geluiden op dezelfde uitvoer (muziek, meldingen) storen de ontvangst.
- Te hard? Zet het volume in Windows lager en niet dat van de WebSDR of het browsertabblad. Staat
  die laatste op stil, dan valt er ook niets op te nemen.

WAV-bestand zonder venster, eventueel met opgegeven mode:

```powershell
.\.venv\Scripts\python.exe sstv_decoder.py --wav opname.wav
.\.venv\Scripts\python.exe sstv_decoder.py --wav opname.wav --mode "Scottie S1"
```

Modes: Martin M1/M2, Scottie S1/S2/DX, Robot 36, PD90, PD120, PD160, PD180 en PD240.

## Afstemmen op de WebSDR

| Band | Frequentie | Mode |
|---|---|---|
| 80 m | 3735 kHz | LSB |
| 40 m | 7165 kHz | LSB |
| 20 m | **14230 kHz** | USB |
| 15 m | 21340 kHz | USB |
| 10 m | 28680 kHz | USB |
| 6 m | 50,510 MHz | niet vermeld |
| 2 m | 144,500 MHz | niet vermeld |

Dit zijn de activiteitscentra voor beeldmodes in de bandplannen van IARU Regio 1:
[HF](https://www.iaru-r1.org/wp-content/uploads/2021/06/hf_r1_bandplan.pdf) (geldig vanaf
16 oktober 2020) en
[VHF](http://www.iaru-r1.org/wp-content/uploads/2020/12/VHF-Bandplan.pdf) (december 2020).
Stations zitten er vaak een paar kHz naast.

- Zet het filter breed genoeg, ongeveer 300 tot 2700 Hz. SSTV gebruikt 1100 tot 2300 Hz.
- Zet ruisonderdrukking, notchfilter en squelch uit.
- Stem af tot de syncpieken in het spectrum rechtsonder op de rode lijn (1200 Hz) vallen. Een
  afwijking tot ongeveer 200 Hz corrigeert het programma zelf.
- Verkeerde zijband? Dan komt er geen bruikbaar beeld. Wissel tussen USB en LSB.

## Getest

`test_sstv.py` (extra nodig: `pip install pysstv`) maakt signalen met pySSTV en vergelijkt elk
gedecodeerd beeld met het origineel. Voor Scottie en de kleuren van Robot en PD volgt de test de
[Dayton-specificatie](https://www.darc.de/fileadmin/filemounts/distrikte/q/ortsverbaende/01/images/SSTV/Dayton_Paper.pdf)
in plaats van pySSTV.

Uitslag op 21 december 2026: 61 van 61 gevallen geslaagd. Correlatie met het origineel (1 = gelijk),
laagste en hoogste waarde over de 11 modes:

| Signaal | Correlatie |
|---|---|
| schoon | 0,988 – 0,999 |
| 90 Hz verstemd, 400 ppm scheef, SNR 20 dB | 0,973 – 0,999 |
| 120 Hz verstemd, 800 ppm scheef, SNR 10 dB | 0,886 – 0,989 |
| zonder VIS-code, 60 Hz verstemd, SNR 20 dB | 0,966 – 0,994 |
| hapering van 0,13 s (4 modes) | 0,972 – 0,994 |
| 25 extra blokjes van 2,7 ms, SNR 25 dB (6 modes) | 0,963 – 0,993 |
| 45 extra blokjes van 2,7 ms, SNR 6 dB (4 modes) | 0,784 – 0,920 |

Tien minuten ruis gaf geen valse start. Ook live geprobeerd: een Robot 36-testsignaal, afgespeeld op
de standaarduitvoer en via loopback opgenomen, gaf een compleet beeld (correlatie 0,988).

**Niet getest met een echt WebSDR-signaal.** Fading (QSB), selectieve fading, storing door andere
stations en de audiocompressie van een WebSDR zitten niet in de tests.

# SSTV verzenden

Maakt van een foto een SSTV-geluid, in dezelfde modes als de decoder.

1. Dubbelklik op `start_zend.cmd` en klik **Foto openen**.
2. Kies de mode en vul je roepnaam en eventueel een tekst in. Het venster toont het beeld zoals het
   verzonden wordt. De foto wordt bijgesneden; met **Hele foto** komen er zwarte randen omheen.
3. Klik **Afspelen**, of **Bewaar als WAV** (komt in de map `verzenden`).

**Oefenen zonder zender:** open ook `start.cmd`, kies daar dezelfde uitvoer, klik **Start** en speel het
beeld af. Speel dan geen ander geluid af.

**Echt zenden** mag alleen met een zendvergunning en roepnaam. Kies bij **Afspelen op** de geluidskaart van
de zender, en niet je luidsprekers. Dit programma schakelt de zender niet zelf in: gebruik VOX (met
**Begintoon voor VOX**) of druk zelf de zendknop in. Begin met een lage sterkte, zet Windows-meldingen uit
en het zendvermogen lager dan bij spraak. Het programma is niet met een echte zender getest.

Zonder venster: `.\.venv\Scripts\python.exe sstv_zender.py foto.jpg --wav uit.wav --mode "Martin M1" --roepnaam PA0ABC`

Test: `python test_zender.py` (nodig: `pysstv`).

# Packet-decoder (APRS / AX.25)

Dubbelklik op `start_packet.cmd`. Dit programma leest packet radio op 1200 baud (AFSK), zoals APRS op
2 meter, en toont per pakket wie zendt, via welke relaisstations en wat erin staat.

1. Zet de WebSDR op **144,800 MHz** en kies **FM** (NFM). Zet NR uit en de squelch open.
2. Kies het apparaat waarop je browser speelt en klik **Start**.
3. Klik op een regel voor het ruwe pakket. Met **Op kaart** of dubbelklikken opent de positie in
   OpenStreetMap.

- Alle pakketten komen in `ontvangen\packet_JJJJ-MM-DD.txt`. **Lijst wissen** laat dat bestand staan.
- Alleen pakketten met een kloppende controlesom worden getoond.
- Packet op de kortegolf (300 baud) en 9600 baud worden niet ondersteund.
- WAV-bestand zonder venster: `.\.venv\Scripts\python.exe packet_decoder.py --wav opname.wav`

`test_packet.py` test met zelf gemaakte pakketten: 40 van 40 ontvangen bij SNR 10 dB en hoger, 28 van 40
bij 6 dB, en geen valse pakketten in 3 minuten ruis. De APRS-uitleg is gecontroleerd met voorbeelden
uit de APRS-specificatie. Op 21 december 2026 zijn ook echte APRS-pakketten via een WebSDR ontvangen.

# Vliegtuigen live (ADS-B)

Dubbelklik op `start_adsb.cmd`. Je ziet een radarbeeld en een lijst van vliegtuigen rond een plek,
elke 5 seconden bijgewerkt. Een SDR of geluid is niet nodig: de gegevens komen van internet.

- **Rond:** kies een plek of typ coördinaten, zoals `52.38, 4.64`, en druk op Enter.
- Klik op een vliegtuig voor details. **Volg op website** of dubbelklikken in de lijst opent adsb.lol.
- Kleur is de hoogte: oranje onder 900 m, geel tot 3 km, groen tot 6 km, blauw tot 9 km, paars erboven.
  Rood is een noodcode (7500, 7600 of 7700).
- Als tekst: `.\.venv\Scripts\python.exe adsb_viewer.py --tekst --plek Eindhoven --straal 50`

Bron: [adsb.lol](https://adsb.lol), met [adsb.fi](https://adsb.fi) als reserve. De gekozen plek gaat naar
die dienst, afgerond op ongeveer 100 meter. adsb.fi is alleen voor persoonlijk, niet-commercieel gebruik.
adsb.lol kondigt aan later een sleutel te gaan vragen. Niet elk vliegtuig zendt zijn positie uit, dus de
lijst is niet compleet; gebruik hem niet voor navigatie of veiligheid.

`test_adsb.py` test het lezen van de gegevens, de reserve-dienst en storingen zonder internet.

# Page-decoder (POCSAG)

Dubbelklik op `start_page.cmd`. Dit programma leest pieperberichten (POCSAG op 512, 1200 en 2400 baud)
en toont het adres van de pieper, de functiecode en de tekst of cijfers. De baudrate en een omgekeerd
signaal herkent het zelf.

1. Stem de WebSDR precies op het signaal af en kies **FM** (NFM). Zet NR uit en de squelch open.
2. Kies het apparaat waarop je browser speelt en klik **Start**.

- Het netwerk van zendamateurs, DAPNET, zit op 439,9875 MHz (1200 baud).
- Berichten komen in `ontvangen\page_JJJJ-MM-DD.txt`. **Lijst wissen** laat dat bestand staan.
- Een `?` in de tekst is een teken dat niet te herstellen was.
- Of een bericht uit cijfers of tekst bestaat, staat niet in het signaal; het programma schat dat in.
- P2000 gebruikt FLEX en werkt dus niet. Verspreid geen berichten die niet voor jou bestemd zijn.
- WAV-bestand zonder venster: `.\.venv\Scripts\python.exe page_decoder.py --wav opname.wav`

`test_page.py` test met zelf gemaakte uitzendingen, ook met nagebootste vervorming door het geluidsfilter
van een ontvanger: alle berichten goed bij SNR 20 dB, 17 tot 20 van 20 bij 15 dB, en geen valse berichten
in 4 minuten ruis. **Niet getest met echte pieperberichten van een WebSDR.**

# Opnemen en analyseren

Weet je niet wat een signaal is? Neem het op en laat het later analyseren.

1. Dubbelklik op `start_opname.cmd`.
2. Stem de WebSDR af, vul de frequentie en de mode in en klik **Opnemen**. Neem een paar uitzendingen op;
   een opname stopt vanzelf na 15 minuten.
3. Klik **Stoppen**. Het bestand komt in de map `opnames`, bijvoorbeeld
   `opname_2026-12-21_221613_144.6875MHz_FM.wav`. **Map openen** opent die map.

Laat het geluid van de browser aan staan en zet NR uit. Speel tijdens het opnemen geen ander geluid af,
want alles wat Windows afspeelt komt in de opname. Bij "te hard" of "bijna stil" pas je het volume aan.

Analyseren: `.\.venv\Scripts\python.exe analyse.py opnames\<bestand>.wav`. Dat geeft de duur en het ritme
van de uitzendingen, de toonhoogtes en het resultaat van de packet-, page-, D-STAR- en SSTV-decoder, en het maakt
een spectrogram (PNG) naast de opname. Je kunt Claude ook vragen een opname te analyseren.

# CW-decoder (morse)

Dubbelklik op `start_cw.cmd`. Dit programma zet morse om in tekst. Het zoekt zelf de toon (250 tot
1500 Hz) en de seinsnelheid (ongeveer 6 tot 60 woorden per minuut), ook als iemand met de hand seint.

1. Stem de WebSDR af op het morsesignaal en kies **CW** (of USB/LSB) met een smal filter. Je hoort dan
   een piepende toon. Zet NR uit.
2. Kies het apparaat waarop je browser speelt, bijvoorbeeld je koptelefoon, en klik **Start**.
3. Onderin zie je de toonhoogte, de snelheid en hoe sterk het signaal is.

- Speel tijdens het decoderen geen ander geluid af, en luister naar één station tegelijk: twee tonen
  door elkaar geven onzin.
- Een `*` is een teken dat niet bestaat; meestal een storing of een slordig geseind teken.
- Afkortingen als `<AR>` (einde bericht), `<SK>` (einde verbinding) en `<KN>` (alleen jij antwoorden)
  staan tussen haken.
- De tekst komt in `ontvangen\cw_JJJJ-MM-DD.txt`. **Scherm wissen** laat dat bestand staan.
- Morse vind je vooral onderaan elke band, bijvoorbeeld 7,000-7,040 MHz, 14,000-14,070 MHz en
  144,050 MHz (2 m), en bij bakens.
- WAV-bestand zonder venster: `.\.venv\Scripts\python.exe cw_decoder.py --wav opname.wav`

`test_cw.py` test met zelf gemaakte morse van 8 tot 40 woorden per minuut: foutloos zonder ruis, minder
dan 1% fout bij SNR 0 dB in 3 kHz, ook bij handseinen, Farnsworth-spatiëring, fading en een WebSDR-filter.
**Niet getest met echte morse van een WebSDR.**

# Weerfax-decoder (HF-fax)

Dubbelklik op `start_fax.cmd`. Dit programma tekent weerkaarten die als fax over kortgolf worden
uitgezonden, bijvoorbeeld door de Duitse weerdienst (DWD) uit Pinneberg.

1. Stem de WebSDR af in **USB**, **1,9 kHz onder** de opgegeven frequentie. Voorbeeld: DWD op 7880 kHz
   wordt 7878,1 kHz USB. Zet NR uit en kies een filter van minstens 3 kHz.
2. Kies het apparaat waarop je browser speelt en klik **Start**.
3. Een fax begint met een starttoon en een fasesignaal (een halve minuut regelmatig getik). Daaruit haalt
   het programma de snelheid, de linkerrand, de scheefstand en de afstemming; daarna verschijnt de kaart
   regel voor regel. Op de stoptoon wordt het beeld bewaard in `ontvangen\fax_JJJJ-MM-DD_UUMMSS.png`.

- Ben je te laat voor de starttoon, klik dan **Nu beginnen**. De kaart kan dan scheef staan en de
  linkerrand kan in het midden zitten.
- **Beeld opslaan** bewaart wat er tot nu toe binnen is; **Scherm wissen** wist alleen het scherm.
- DWD zendt op 3855, 7880 en 13882,5 kHz, met 120 lijnen per minuut; het rooster staat bij de DWD
  (zoek op "DWD Seewetter Funkfax Sendeplan"). Overdag werkt 7880 of 13882,5 kHz meestal het best.
- WAV-bestand zonder venster: `.\.venv\Scripts\python.exe fax_decoder.py --wav opname.wav`

`test_fax.py` test met zelf gemaakte faxen op 60, 90, 120 en 240 lijnen per minuut: goede beelden tot
SNR 10 dB, herkenbaar tot ongeveer 3 dB, met correctie van een klokfout tot 300 ppm en van verstemming
tot 150 Hz, en geen valse beelden in 2 minuten ruis. **Niet getest met echte faxen van een WebSDR.**

# D-STAR-decoder

Dubbelklik op `start_dstar.cmd`. D-STAR is digitale spraak van zendamateurs. Dit programma toont wie er
zendt, naar wie, via welke repeater, het tekstbericht dat de zender meestuurt en de positie als die erbij
zit. **De spraak zelf hoor je niet**: die zit in een aparte codec (AMBE).

1. Stem de WebSDR precies op het signaal af en kies **FM** (NFM), dus niet de knop D-STAR van de WebSDR:
   die geeft spraak of stilte in plaats van het ruwe signaal. Zet NR uit en de squelch open. D-STAR klinkt
   in FM als gelijkmatig geruis dat meteen begint en stopt.
2. Kies het apparaat waarop je browser speelt en klik **Start**.
3. Per uitzending verschijnen **Oproep**, eventueel **Bericht** en **Positie**, en **Einde** met de duur.
   Selecteer een positie en klik **Op kaart** voor de plek.

- Ook als je midden in een uitzending begint, verschijnt de roepnaam meestal na een paar seconden.
- Blijft de lijst leeg terwijl je wel geruis met een begin en een eind hoort, dan is het waarschijnlijk
  DMR, C4FM (Fusion) of een ander digitaal systeem; dat leest dit programma niet.
- Meldingen komen in `ontvangen\dstar_JJJJ-MM-DD.txt`. **Lijst wissen** laat dat bestand staan.
- WAV-bestand zonder venster: `.\.venv\Scripts\python.exe dstar_decoder.py --wav opname.wav`

`test_dstar.py` test met zelf gemaakte uitzendingen door een nagebootste FM-ontvanger met ruis en het
geluidsfilter van een WebSDR. **Niet getest met echte D-STAR-signalen.**

# FT8-decoder

FT8 is een digitale mode voor korte berichten: roepnamen, een vak (locator) en de ontvangststerkte. Elke
uitzending duurt 12,6 seconden en begint op een vast moment, elke 15 seconden.

1. Dubbelklik op `start_ft8.cmd`.
2. Stem de WebSDR af op een FT8-frequentie, altijd in **USB**, ook op de lage banden.
3. Zet het filter breed, liefst 200 tot 3000 Hz, en zet ruisonderdrukking en squelch uit.
4. Klik **Start**. De eerste berichten komen na 15 tot 30 seconden, daarna elke 15 seconden.

| Band | Frequentie (USB) |
|---|---|
| 80 m | 3,573 MHz |
| 40 m | 7,074 MHz |
| 30 m | 10,136 MHz |
| 20 m | **14,074 MHz** |
| 17 m | 18,100 MHz |
| 15 m | 21,074 MHz |
| 10 m | 28,074 MHz |
| 6 m | 50,313 MHz |
| 2 m | 144,174 MHz |
| 70 cm | 432,174 MHz |

- De kolom **Betekenis** legt elk bericht uit. Bij een bericht met een vak toont **Op kaart** het midden
  daarvan; zo'n vak is ongeveer 100 bij 140 km.
- `<...>` is een lange roepnaam die nog niet voluit is ontvangen.
- De klok van de computer hoeft niet gelijk te lopen en de vertraging van de WebSDR maakt niet uit.
- Alles wordt bewaard in `ontvangen\ft8_<datum>.txt`.
- WAV zonder venster: `.\.venv\Scripts\python.exe ft8_decoder.py --wav opname.wav`
- FT4 en de meeste contestberichten leest hij niet.

Getest met de 22 opnames van ft8_lib waar een lijst van WSJT-X bij zit, waaronder 13 van een WebSDR: 336 van
de 353 berichten gelezen, plus 39 die niet in die lijsten staan. Met zelf gemaakte signalen
(`python test_ft8.py`): bij -20 dB leest hij 33 van de 36, en 10 minuten ruis geeft geen enkel vals bericht. De
sterkte van sterke signalen valt een paar dB te laag uit. Niet live met een WebSDR getest.

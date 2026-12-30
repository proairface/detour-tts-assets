"""What the Finnish voice learns to say on the road, and which Finnish sentences from Tatoeba it can use."""
import random, re

METRES = {"viidenkymmenen": 50, "sadan": 100, "sadanviidenkymmenen": 150, "kahdensadan": 200, "kolmensadan": 300, "neljänsadan": 400, "viidensadan": 500,
          "kuudensadan": 600, "kahdeksansadan": 800}
TURNS = ["käänny oikealle", "käänny vasemmalle", "käänny jyrkästi oikealle", "käänny jyrkästi vasemmalle", "käänny loivasti oikealle", "käänny loivasti vasemmalle",
         "pysy oikealla", "pysy vasemmalla", "jatka suoraan", "aja liikenneympyrään", "tee u-käännös", "liity moottoritielle", "poistu moottoritieltä"]
STREETS = """Koivutielle Mannerheimintielle Hämeenkadulle Rantatielle Asematielle Kirkkokadulle Koulukadulle Satamakadulle Teollisuuskadulle Puistotielle
Mäntytielle Kuusikujalle Pihlajatielle Tehtaankadulle Yrjönkadulle Fredrikinkadulle Aleksanterinkadulle Hämeentielle Turuntielle Porvoonväylälle Lahdenväylälle
Vihdintielle Tampereentielle Jyväskyläntielle Kauppakadulle Linnankadulle Myllytielle Peltotielle Metsäkujalle Järvenrannantielle Uudenmaankadulle Itäväylälle
Länsiväylälle Kehätielle Lentoasemantielle Varastokadulle Ratakadulle Siltakadulle Yliopistonkadulle Öljytielle Äyritielle Ruukintielle Köydenpunojankadulle""".split()
OWN = """Olet perillä. Määränpää on oikealla. Määränpää on vasemmalla. Reittiä lasketaan uudelleen. Uusi reitti on nopeampi. Edessä on nopeusvalvontakamera.
Edessä on tietyö, varaudu hidastamaan. Edessä on ruuhkaa, matka kestää tavallista kauemmin. Olet ajanut jo jonkin aikaa. Harkitse taukoa.
Työpäiväsi on ollut pitkä. Harkitse lopettelua. Seuraava pysähdys on lähellä. Silta on auki, odota hetki. Yhteys on katkennut, reitti jatkuu ilman verkkoa.
Sijaintia ei löydy juuri nyt. Aja varovasti, tie on liukas. Tarkista, saako autosi ajaa alueelle. Edessä on tunneli, valitse oikea kaista.
Edessä on tasoristeys, juna on tulossa. Toimitus on merkitty valmiiksi. Kaikki pysähdykset on ajettu. Pakettiautosi on liian korkea tähän parkkihalliin.
Ylität nopeusrajoituksen. Tie on suljettu, kierrä seuraavasta risteyksestä. Käänny heti, kun se on mahdollista. Tältä tämä ääni kuulostaa nykyisellä nopeudella."""
own = []
for s in re.findall(r"[^.]+\.", OWN.replace("\n", " ")):
    own.append((s.strip(), None))
for word, n in METRES.items():
    for turn in random.sample(TURNS, 9):
        street = " " + random.choice(STREETS) if turn.startswith("käänny") else ""
        end = f" metrin päästä {turn}{street}."
        own.append((word.capitalize() + end, str(n) + end))
for street in STREETS:
    own.append((f"{random.choice(['Käänny oikealle', 'Käänny vasemmalle', 'Aja suoraan'])} {street}, ja sitten {random.choice(TURNS)}.", None))
for k, n in (("kahden", 2), ("kolmen", 3), ("viiden", 5), ("kymmenen", 10), ("viidentoista", 15), ("kahdenkymmenen", 20)):
    for end in ("kilometrin päästä poistu moottoritieltä.", "kilometrin päästä pysy vasemmalla.", "minuutin kuluttua olet perillä."):
        own.append((f"{k.capitalize()} {end}", f"{n} {end}"))

UNITS = "yksi kaksi kolme neljä viisi kuusi seitsemän kahdeksan yhdeksän".split()
for n in random.sample(range(1, 100), 70):
    ten, one = divmod(n, 10)
    word = "kymmenen" if n == 10 else UNITS[one - 1] + "toista" if ten == 1 else (("" if not ten else UNITS[ten - 1] + "kymmentä") + (UNITS[one - 1] if one else ""))
    start = random.choice(["Seuraava osoite on", "Määränpää on", "Seuraava pysähdys on", "Uusi kohde on"]) + " " + random.choice(STREETS)[:-3]
    start = re.sub("kadu$", "katu", start)
    own.append((f"{start} {word}.", f"{start} {n}."))

# Finnish letters only, no names in capitals, and long enough for the large model to speak steadily.
LENGTH = (35, 120)
WHOLE = r"[A-ZÄÖ][a-zäöA-ZÄÖ ,\-]+[.?!]"
STRANGE = r"[A-ZÄÖ]{2}|[qwxzåcQWXZC]"
# A transcriber writes large numbers as digits, which would look like a mistake.
NUMBERS = r"kymmen|toista\b|sata|sada|tuhat|tuhan|tuhann|tuhans|miljoo|miljard|satoj"
RUDE = r"\b(tapp|rais|seks|huora|vitu|perse|paska|itsemurh|natsi|neeker|raskaa)"


def letters(text):
    return re.sub(r"[^a-zäö ]", "", text.lower())

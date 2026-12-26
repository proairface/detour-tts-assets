"""pick_sentences.py <fin_sentences_detailed.tsv>: writes training/fi.json, what the Finnish voice will learn from.

Sentences from Tatoeba (CC BY 2.0 FR, each with its author), chosen so that every pair and triple of letters turns up, and
our own sentences for the road. "heard" is how a transcriber writes a sentence with a number in it."""
import collections, itertools, json, os, random, re, sys

random.seed(1)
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

pool = {}
for line in open(sys.argv[1], encoding="utf-8"):
    n, _, text, author, *_ = line.rstrip("\n").split("\t")
    # Finnish letters only, no names in capitals, and long enough for the large model to speak steadily.
    if author != "\\N" and 35 <= len(text) <= 120 and re.fullmatch(r"[A-ZÄÖ][a-zäöA-ZÄÖ ,\-]+[.?!]", text) and not re.search(r"[A-ZÄÖ]{2}|[qwxzåcQWXZC]", text):
        # A transcriber writes large numbers as digits, which would look like a mistake.
        if re.search(r"kymmen|toista\b|sata|sada|tuhat|tuhan|tuhann|tuhans|miljoo|miljard|satoj", text.lower()):
            continue
        if not re.search(r"\b(tapp|rais|seks|huora|vitu|perse|paska|itsemurh|natsi|neeker|raskaa)", text.lower()):
            pool.setdefault(text, (n, author))

def pieces(text):
    t = " " + re.sub(r"[^a-zäö ]", "", text.lower()) + " "
    return [t[i:i + k] for k in (2, 3) for i in range(len(t) - k + 1)]

count, chosen = collections.Counter(), []
for t, _ in own:
    count.update(set(pieces(t)))
left = random.sample(sorted(pool), min(16000, len(pool)))
common = collections.Counter(p for t in pool for p in set(pieces(t)))
parts = {t: set(pieces(t)) for t in left}
while len(chosen) < 2300:
    # The best of a random handful each time: what it adds that has been heard little, per letter.
    t = max(random.sample(left, 160), key=lambda t: sum(1 / (1 + count[p]) for p in parts[t] if common[p] >= 5) / len(t) ** .7)
    left.remove(t); chosen.append(t); count.update(parts[t])
out = [{"id": f"o{i:04d}", "text": t, **({"heard": h} if h else {})} for i, (t, h) in enumerate(own)]
out += [{"id": f"t{pool[t][0]}", "text": t, "by": pool[t][1]} for t in chosen]
random.shuffle(out)
os.makedirs(os.path.dirname(os.path.abspath(__file__)) + "/training", exist_ok=True)
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/training/fi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
wanted = [p for p in common if common[p] >= 200]
print(len(own), "own,", len(chosen), "from Tatoeba,", len({pool[t][1] for t in chosen}), "authors,", sum(len(o["text"]) for o in out), "letters,",
      "questions", sum(o["text"].endswith("?") for o in out), "; letter groups covered 3 times or more: %.1f%%" % (100 * sum(count[p] >= 3 for p in wanted) / len(wanted)))

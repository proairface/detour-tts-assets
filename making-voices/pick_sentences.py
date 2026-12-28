"""pick_sentences.py <language> <xxx_sentences_detailed.tsv>: writes training/<language>.json, what the voices of that language learn from.

Sentences from Tatoeba (CC BY 2.0 FR, each with its author), chosen so that every pair and triple of letters turns up, and
our own sentences for the road (road/<language>.py, which also says which sentences are fit). "heard" is how a transcriber writes a sentence with a number in it."""
import collections, importlib, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
language, table = sys.argv[1:3]
random.seed(1)
road = importlib.import_module("road." + language)
own = road.own
pool = {}
for line in open(table, encoding="utf-8"):
    n, _, text, author, *_ = line.rstrip("\n").split("\t")
    if author == "\\N" or not road.LENGTH[0] <= len(text) <= road.LENGTH[1] or not re.fullmatch(road.WHOLE, text) or re.search(road.STRANGE, text):
        continue
    if not re.search(road.NUMBERS, text.lower()) and not re.search(road.RUDE, text.lower()):
        pool.setdefault(text, (n, author))

def pieces(text):
    t = " " + road.letters(text) + " "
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
os.makedirs(HERE + "/training", exist_ok=True)
json.dump(out, open(f"{HERE}/training/{language}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
wanted = [p for p in common if common[p] >= 200]
print(len(own), "own,", len(chosen), "from Tatoeba,", len({pool[t][1] for t in chosen}), "authors,", sum(len(o["text"]) for o in out), "letters,",
      "questions", sum(o["text"][-1] in "?;" for o in out), "; letter groups covered 3 times or more: %.1f%%" % (100 * sum(count[p] >= 3 for p in wanted) / len(wanted)))

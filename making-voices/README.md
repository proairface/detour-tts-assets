# Making our own voices

For ten languages there is no small voice that sounds good and has a free licence: Finnish, Norwegian, Danish, Greek,
Turkish, Indonesian, Vietnamese, Hindi, Japanese and Arabic. So we make them: a large model,
[VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache 2.0), speaks the sentences, and a small Piper voice will
learn from it. Finnish is done, Greek is on its way.

**Every voice here is made by a computer.** The voices in `references/` were invented by VoxCPM2 from a description
("a calm, friendly woman"), not copied from a person.

| File | What it does |
|---|---|
| `references/` | The voices, cleaned. The name says the language and man or woman; `tr-man-as-da-man-2` is the Danish man speaking Turkish |
| `sentences.json` | What they say, taken from Detour's own translations |
| `speak.py` | Lets every voice say its sentences, checks each take for an echo, cleans it and picks the best |
| `sound.py` | The measuring and the cleaning |
| `pick_sentences.py`, `road/`, `training/<language>.json` | The sentences a voice learns from: 2,300 from [Tatoeba](https://tatoeba.org) and about 240 of our own for the road, which `road/<language>.py` makes |
| `teach.py` | Lets one voice speak all those sentences and examines every take: the words, an echo, the tempo, the speaker, the pitch. A bad take is made again |
| `phonemes.mjs` | Turns the sentences into sounds with [KotlinG2P](https://github.com/proairface/KotlinG2P), the reader the app uses. Run it after `pick_sentences.py` |
| `train.py` | Teaches a small Piper voice those lessons, on every GPU there is, in parts when it takes long |
| `export.py` | Turns the result into the file an app reads, and lets that file speak |
| `make_notebook.py`, `listening-test.ipynb`, `lessons-*.ipynb`, `training-*.ipynb` | The same as notebooks for a free GPU |

**Licence of the sentences:** the ones with an id that starts with `t` come from Tatoeba, [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).
The number is the sentence's number there (`https://tatoeba.org/sentences/show/<number>`) and `by` is its author. We changed
nothing in them. The ones that start with `o` are ours, Apache 2.0 like the rest.

**Where the small voice starts:** from [rdh](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/main/nl/nl_BE/rdh/medium), a Flemish voice
trained from scratch on CC0 recordings. Many other Piper voices descend from recordings that forbid commercial use.

## What we learned

- **The noise comes from the large model**, often with a faint tone at 5507 Hz. A clean example does not prevent it, so
  every sentence is cleaned after it is spoken. That is safe, because the noise is constant.
- **The first sound can go wrong**: a "t" that lasts four times too long sounds like a sigh. It is in the recording, not in the
  cleaning; another take solves it.
- **An echo cannot be cleaned away**: it is part of the voice. Such a take is made again.
- **Asking for "no echo, no reverb" in the description gave more echo**. Let a dry voice speak the other language instead.
- **Loading needs 11 GB of memory for a moment.** Two at once is too much for one machine, so they take turns.
- **A voice can drift**: the same example gave a calm speaker one time and a breathy one the next. So every take is compared
  with the example, on the speaker and on the pitch.
- **Large numbers fool the check**: a transcriber writes "1910" where the sentence has words. Our own sentences carry both.
- **A transcriber spells what it hears its own way**: Greek has five spellings for "i", and the Finnish "tee u-käännös" sounds like
  "TU-käännös". `teach.py` compares such letters as equal (`SAME`), or it would throw away good sentences.
- **A breath must be in the text too**: where our reader adds a comma, the lesson has one, or the voice learns that a comma is silent.
- **Training speed on a free GPU (two T4s)**: 162 s per round at full precision with mixed lengths, 72 s now: `train.py` puts sentences of
  the same length together and uses half precision; the losses differ by less than 0.1%.
- **How long is enough**: the first voice, Onni, was approved after 233 rounds. The measurements barely changed after round 100. The Finnish woman, Aino, took 300 rounds, 6 hours, and so did the Greek woman, Eleni.

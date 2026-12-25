# Making our own voices

For ten languages there is no small voice that sounds good and has a free licence: Finnish, Norwegian, Danish, Greek,
Turkish, Indonesian, Vietnamese, Hindi, Japanese and Arabic. So we make them: a large model,
[VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache 2.0), speaks the sentences, and a small Piper voice will
learn from it. The training itself is not here yet.

**Every voice here is made by a computer.** The voices in `references/` were invented by VoxCPM2 from a description
("a calm, friendly woman"), not copied from a person.

| File | What it does |
|---|---|
| `references/` | The voices, cleaned. The name says the language and man or woman; `tr-man-as-da-man-2` is the Danish man speaking Turkish |
| `sentences.json` | What they say, taken from Detour's own translations |
| `speak.py` | Lets every voice say its sentences, checks each take for an echo, cleans it and picks the best |
| `sound.py` | The measuring and the cleaning |
| `make_notebook.py`, `listening-test.ipynb` | The same as a notebook for a free GPU |

## What we learned

- **The noise comes from the large model**, often with a faint tone at 5507 Hz. A clean example does not prevent it, so
  every sentence is cleaned after it is spoken. That is safe, because the noise is constant.
- **The first sound can go wrong**: a "t" that lasts four times too long sounds like a sigh. It is in the recording, not in the
  cleaning; another take solves it.
- **An echo cannot be cleaned away**: it is part of the voice. Such a take is made again.
- **Asking for "no echo, no reverb" in the description gave more echo**. Let a dry voice speak the other language instead.
- **Loading needs 11 GB of memory for a moment.** Two at once is too much for one machine, so they take turns.

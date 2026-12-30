# detour-tts-assets

Mirrored, checksum-verified copies of the binary assets [Detour](https://github.com/proairface/detour)'s
on-device neural voice feature depends on. This repo exists for one reason: **Detour itself is
private, so its own GitHub Releases aren't fetchable without authentication** — a plain,
unauthenticated download URL 404s on a private repo, which breaks both a Gradle build dependency
and, more importantly, an end user's phone downloading a voice at runtime. This repo is public
specifically so those URLs work for both.

## Licences

Everything here is free of charge. There is no single licence, because most voices are other people's work:

| What | Licence |
|---|---|
| Our own files: `.github/`, `making-voices/`, `own-voices/`, `web-test/`, `supertonic/pack.py`, `voice-catalog.json` and this README | [Apache License 2.0](LICENSE) |
| Each voice in the release, and its clip in `previews/` | The licence of that voice, listed under "What's here" |
| Supertonic 3, also in our smaller version | BigScience Open RAIL-M ([`supertonic/LICENSE.txt`](supertonic/LICENSE.txt)), with rules that bind everyone who uses or shares it |

The Apache licence never replaces a voice's own licence. Before you reuse a voice, read its entry below: some
ask for a credit (CC BY), some also ask you to share changes under the same licence (CC BY-SA). **Ryan
(`en_US-ryan-high`) may not be used commercially** (CC BY-NC-SA 4.0); it only stays for older Detour builds.

## `voice-catalog.json` — the modular-TTS manifest

A plain, directly-committed (not release-published) JSON file listing every voice Detour's
`VoiceCatalog` can offer — the same shape as that Kotlin file's own hardcoded `bundledDefaults`
list, which stays as the safe fallback. Detour's `VoiceCatalogUpdater` fetches this file
unauthenticated via `raw.githubusercontent.com` (no release, no workflow, no checksum-pinning
step of its own — a plain `git commit` to this file is the entire publish step) and merges its
entries into the running app's voice catalog, keyed by (`languageTag`, `id`). This is what lets a
new or updated voice — a corrected checksum, a renamed display label, a new picker entry —
reach installed copies of Detour with **no app release at all**, since `detour` being private is
exactly what blocks Detour from checking its own GitHub Releases for an update in the first
place (see `AppInfoViewModel.releasesUrl`'s doc comment in that repo for the separate,
browser-hand-off mechanism that covers actual app updates).

**This only ever changes which voices the app *offers* and where to download them from — never
the TTS engine itself.** Every `modelUrl`/`configUrl`/`previewUrl` here must still point at a
real `detour-tts-assets` release asset (or a `raw.githubusercontent.com` URL under this same
repo) — Detour's own `VoiceCatalogUpdater` drops any entry whose URLs don't, and
`VoiceDownloadManager` still SHA-256-verifies every byte it downloads before ever touching
onnxruntime, exactly as it always has. Editing this file doesn't change what those checksums are
allowed to verify against.

To add or change a voice: publish/verify the actual binary the normal way (see "Publishing /
updating" below for the release-asset half, unchanged), then edit this file directly to add or
update its entry, matching the shape of `com.detour.app.data.voice.RemoteVoiceOption` in the
`detour` repo. Keep `com.detour.app.data.voice.VoiceCatalog`'s own `bundledDefaults` in sync too
when a change is meant to be permanent, not just an early rollout — this manifest is a fast path
for reaching already-installed apps, not a replacement for the bundled list new installs still
ship with.

Almost everything here is a straight mirror of a third party's own release, re-published after
its SHA-256 is checked against a value pinned in
[`.github/workflows/publish-tts-assets.yml`](.github/workflows/publish-tts-assets.yml) — the one
exception is the two `previews/*.wav` clips, which are generated locally and committed directly
(see below).

## What's here (release `tts-assets-v1`)

- `en_US-ryan-high.onnx` / `.onnx.json` — English voice, from
  [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) on Hugging Face
  (`en/en_US/ryan/high`). ⚠️ Its own `MODEL_CARD` names the training dataset's license as
  **CC BY-NC-SA 4.0 (NonCommercial)** — not MIT as earlier notes here claimed; that blanket "Piper
  voices are MIT" claim wasn't checked per-voice at the time. Since Detour is commercially
  distributed, this is under the app owner's review (see `docs/PROJECT-STATE.md` in the detour
  repo) rather than silently resolved here either direction. Note this is also a separate
  question from the now-GPL-3.0 `piper1-gpl` *code* repo's license — the model weights aren't
  affected by that regardless of how the dataset question resolves.
- `nl_NL-pim-medium.onnx` / `.onnx.json` and `nl_NL-alex-medium.onnx` / `.onnx.json` — two
  single-speaker Dutch voices, **CC0** (confirmed against each voice's own real `MODEL_CARD`),
  same source (`nl/nl_NL/pim/medium`, `nl/nl_NL/alex/medium`). **Only Alex is offered now.**
  Pim was retired on the owner's verdict after listening (robotic, noisy, glitches in the sound)
  and is no longer in `voice-catalog.json`; the app also refuses it from an older manifest and
  deletes it from a phone that has it. Pim's files stay in the release so an older app build
  that still lists it keeps working. Replace the single multi-speaker `nl_NL-mls-medium` voice this repo mirrored
  previously — a real by-ear comparison found every one of that voice's 52 speakers sounded
  "artificial and robotic," while both of these single-speaker voices sounded clearly better.
  `pim` is also the exact voice
  [KotlinG2P](https://github.com/proairface/KotlinG2P)'s `DutchG2P` phonemizer was itself tuned
  and by-ear-verified against during its own development.
- `nl_NL-ronnie-medium`, `nl_BE-nathalie-medium`, `nl_BE-rdh-medium` and `nl_BE-flemishguy-medium`
  (`.onnx` / `.onnx.json`, plus a `previews/*-preview.wav` clip each) — four more Dutch voices,
  added after Pim was retired, picked by the owner by ear ("klinken echt veel beter dan Pim").
  All are Piper 1.5 retrainings with **CC0** datasets per each voice's own `MODEL_CARD`: Ronnie
  (Netherlands), Flemishguy and RDH (Belgium) are built on the `rdh` base (CC0); Nathalie
  (Belgium) is finetuned from the U.S. English `hifi_tts_92` base, **CC BY 4.0**, which Detour
  credits in the app. Piper 1.5 voices merge diphthongs into one symbol (`vowel_clusters`), so
  only Detour builds with the shared `PiperPhonemeIds` reader can speak them. That is why they
  are **not** in `voice-catalog.json`: an older build would offer them and then fail to load
  them. Current builds carry them in their bundled list instead.
- Seven English voices, Piper 1.5 medium (fast enough for a browser and a budget phone), picked
  by the owner by ear on 1 December 2026, with a `previews/*-preview.wav` clip each:
  - `en_US-kathleen-medium` (Kathleen): dataset CC0; base `hifi_tts_92` (CC BY 4.0).
  - `en_GB-alba-medium` (Alba): dataset University of Edinburgh DataShare 10283/3270, CC BY 4.0;
    base `hifi_tts_92`.
  - `en_GB-cori-medium` (Cori): Hi-Fi TTS reader 92 (Cori Samuel), CC BY 4.0, NVIDIA.
  - `en_GB-vctk-medium`, speakers **p274** and **p247**: CSTR VCTK Corpus (University of
    Edinburgh), CC BY 4.0; base `hifi_tts_92`. One 109-speaker file serves both.
  - `en_GB-aru-medium`, speaker **06**: ARU Speech Corpus (University of Liverpool), CC BY 4.0;
    base `hifi_tts_92`.
  - `en_GB-northern_english_male-medium`: Crowdsourced UK and Ireland English Dialect speech data
    set (OpenSLR 83, Google), **CC BY-SA 4.0**; base `rdh` (CC0). The file is offered unchanged.

  Detour shows these credits in the app. British voices need KotlinG2P's British mode: they were
  trained on espeak's `en-gb-x-rp`, not American, pronunciation. Like the Piper 1.5 Dutch voices,
  they are not in `voice-catalog.json`, because builds older than `PiperPhonemeIds` cannot read
  them.
- Spanish, Italian and Ukrainian voices, medium quality, picked by the owner by ear on
  23 December 2026, with a preview clip per voice. Licences read from each `MODEL_CARD`:
  - `es_ES-sharvard-medium`: one file with a man (speaker 0) and a woman (speaker 1). Sharvard
    Corpus, University of Edinburgh DataShare 10283/574, **CC BY 3.0**; base `hifi_tts_92`
    (CC BY 4.0).
  - `it_IT-paola-medium` (Paola): dataset CC0; base `hifi_tts_92` (CC BY 4.0).
  - `uk_UA-ukrainian_tts-medium`, speakers **mykyta** (1) and **tetiana** (2): dataset CC0,
    trained from scratch.

  Not in `voice-catalog.json`: older Detour builds have no reader for these languages.
- **`fi_FI-detour-man`** (Onni, a Finnish man) **`fi_FI-detour-vrouw`** (Aino, a Finnish woman) and **`el_GR-detour-vrouw`** (Eleni, a Greek woman): the voices we made ourselves, **Apache 2.0**, free for anyone to use,
  also commercially. [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (OpenBMB, Apache 2.0) spoke the practice sentences, partly from
  [Tatoeba](https://tatoeba.org) ([CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/), names per sentence in
  `making-voices/training/fi.json` and `el.json`); the small voices started from `rdh` (CC0). They expect KotlinG2P's Finnish and Greek. The speech
  is made by a computer. How it was made, and how to make another: [`making-voices/`](making-voices/README.md).
- Polish voices, medium quality (Piper 1.5), picked by the owner by ear on 23 December 2026:
  `pl_PL-gosia-medium` (a woman; dataset CC0, base `hifi_tts_92`, CC BY 4.0) and
  `pl_PL-darkman-medium` (a man; dataset CC0, base `rdh`, CC0). Also not in `voice-catalog.json`.
- Hungarian voices, medium quality (Piper 1.5), picked by the owner by ear on 23 December 2026:
  `hu_HU-berta-medium` (a woman; dataset CC0, base `hifi_tts_92`, CC BY 4.0) and
  `hu_HU-imre-medium` (a man; dataset CC0, base `rdh`, CC0). Also not in `voice-catalog.json`.
- `it_IT-paola-medium-calm-preview.wav`: Paola at the slower tempo Detour uses since 23 December 2026. The
  first clip stays published, because older builds check its SHA-256.
- German voices, medium quality (Piper 1.5), picked by the owner by ear on 23 December 2026:
  `de_DE-kerstin-medium` (a woman; dataset CC0, base `hifi_tts_92`, CC BY 4.0) and
  `de_DE-thorsten-medium` (a man; dataset CC0, base `rdh`, CC0). Also not in `voice-catalog.json`.
- French voices, medium quality (Piper 1.5), picked the same day, all on the base `hifi_tts_92` (CC BY 4.0):
  `fr_FR-siwis-medium` (a woman; SIWIS French Speech Synthesis Database by Honnet, Lazaridis, Garner and
  Yamagishi, University of Edinburgh DataShare 10283/2353, CC BY 4.0) and `fr_FR-upmc-medium` (Jessica and
  Pierre; [upmc-jessica-data](https://github.com/marytts/upmc-jessica-data) and
  [upmc-pierre-data](https://github.com/marytts/upmc-pierre-data), read by Jessica Durand and Pierre Chauvin
  at Université Pierre et Marie Curie, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).
  Both files are published unchanged; the preview clips are made with them. Also not in `voice-catalog.json`.
- `pt_BR-cadu-medium` (Brazilian Portuguese, a man; dataset CC0, base `rdh`, CC0) and `cs_CZ-jirka-medium`
  (Czech, a man; dataset CC0, base `hifi_tts_92`, CC BY 4.0), medium quality (Piper 1.5), picked by the owner
  by ear on 23 December 2026. Also not in `voice-catalog.json`.
- `ro_RO-mihai-medium` (Romanian, a man; dataset CC0, base `rdh`, CC0), medium quality (Piper 1.5), picked by
  the owner by ear on 23 December 2026. Also not in `voice-catalog.json`.
- `sv_SE-nst-medium` (Swedish, a man; CC0, trained from scratch by KBLab) and `sv_SE-alma-medium` (Swedish, a
  woman; CC BY 4.0, trained on the NST Swedish TTS dataset), medium quality, picked by the owner by ear on
  23 December 2026. Also not in `voice-catalog.json`: they need Detour's Swedish reader and its pauses.
- `bg_BG-dimitar-medium` (Bulgarian, a man; CC0), medium quality (Piper 1.5), picked by the owner by ear on
  24 December 2026. Also not in `voice-catalog.json`.
- `sk_SK-slovakspeech-medium` (Slovak, a woman; CC BY-SA 4.0, by neurlang, trained on their SlovakSpeechFemale
  dataset), picked by the owner by ear on 24 December 2026. Also not in `voice-catalog.json`: she was trained with
  goruut's phonemes, which only a Detour with that conversion can send.
- `supertonic-3-int8.bin` / `.json` (Supertonic 3 by [Supertone](https://huggingface.co/Supertone/supertonic-3),
  one model for 31 languages and ten voices), picked by the owner by ear on 24 December 2026. Detour offers
  its voice M4 as Marco (Italian). **Changed, not mirrored:** `supertonic/pack.py` rounds the weights to 8 bits
  (398 MB becomes 102) and joins the networks into one file. Licensed **BigScience Open RAIL-M**
  (`supertonic/LICENSE.txt`, published next to it as `supertonic-3-LICENSE.txt`): free to use and share, also
  commercially, but the use restrictions in its Attachment A bind everyone who downloads or uses it, and the
  licence has to travel along. The speech is made by a computer. Not in `voice-catalog.json`: an older build
  cannot read it. The `-v2` preview is made with 5 steps instead of 8, as Detour speaks since 24 December 2026,
  because 8 was too slow on a phone; older builds still use the first one.
- **Ryan is retired** (1 December 2026): its training dataset is CC BY-NC-SA (non-commercial),
  and with clean English voices available the owner chose to drop it. It is out of
  `voice-catalog.json`; current Detour builds refuse it and delete it from a phone. Its files stay
  in the release so older builds keep working.
- `en_US-libritts-high.onnx` / `.onnx.json` — a **second** English option, offered *alongside*
  `ryan-high`, not a replacement for it (the app owner hasn't decided on `ryan-high`'s own
  license question — see above). One 904-speaker Piper voice, **CC BY 4.0** (confirmed against
  its own real `MODEL_CARD`), trained from scratch on LibriTTS (OpenSLR/60) — no `lessac`-derived
  taint, a cleaner license than `ryan-high`'s. Same source (`en/en_US/libritts/high`). Detour
  offers 3 of its 904 speakers as separate voice-picker entries — `f3` (`p6341`), `m6` (`p5239`),
  `f9` (`p6206`) — picked by ear across several rounds of random sampling filtered to
  LibriSpeech's cleaner training subsets (see `docs/PROJECT-STATE.md` in the detour repo for the
  full selection method and the by-ear verdicts, including why a 4th candidate, `m9`, was
  dropped). All 3 read the *same* `en_US-libritts-high.onnx`/`.onnx.json` pair, differing only by
  the `sid` (speaker id) each sends to the ONNX graph at inference — Detour's
  `VoiceOption.sharedAssetId` is what lets its `VoiceDownloadManager` download this one ~130 MB
  file once and reuse it across all 3 picker entries, rather than a driver paying for the same
  bytes three times over.
- `nl_NL-pim-medium-preview.wav` / `nl_NL-alex-medium-preview.wav` /
  `en_US-libritts-high-f3-preview.wav` / `en_US-libritts-high-m6-preview.wav` /
  `en_US-libritts-high-f9-preview.wav` — short (2-4 second) preview clips for Detour's
  voice-picker UI, so a driver can hear a voice before committing to the full download. **Not
  mirrored** — generated locally via a scratch `onnxruntime` harness running the real `DutchG2P`/
  `G2P` phonemizer against these exact voice weights (the LibriTTS previews with each speaker's
  own `sid`), then committed straight into [`previews/`](previews/) in this repo. No upstream
  source or checksum to verify these against; this repo *is* the source, same as any other
  committed file.
- `nl_NL-ronnie-medium-preview-v2.wav` / `en_US-kathleen-medium-preview-v2.wav` /
  `en_GB-vctk-medium-p274-preview-v2.wav` — the same preview sentence re-made on 2 December 2026
  with each voice's current sound settings in Detour (tempo; for Oliver, p274, also more variation
  and the clarity filter), through the same harness and the KotlinG2P build Detour pins. New
  names rather than replacements, because the release never overwrites a published file and
  older Detour builds still pin the originals' checksums.
- `CHECKSUMS.txt` — SHA-256 of every file above.

See the release page itself for the exact source links and checksums for the files actually
published.

## Publishing / updating

`workflow_dispatch` only — these files are essentially immutable once a voice is chosen, so
there's nothing here that benefits from running on every push. Re-run the workflow (Actions tab)
if a URL or pinned checksum ever needs to change; it re-publishes the same fixed tag.

## Consumed by

- Detour's own `VoiceDownloadManager` at runtime (see `docs/PROJECT-STATE.md` in the
  [detour](https://github.com/proairface/detour) repo) — a driver downloads a chosen voice
  straight from this repo's Release assets, checksum-verified again on-device before use.
- Detour's voice-picker UI downloads the small preview clips the same way, separately from (and
  before) the full voice a driver eventually chooses to install.

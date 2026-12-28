"""teach.py <part> <parts> <output folder> <voice> [tries] [hours] [how many sentences]

One voice in references/ speaks training/<language>.json, the lessons for a small voice. The small voice copies every mistake
it hears, so each take is examined and a sentence that keeps failing is left out: the words (a transcriber must hear what was
written), an echo, the tempo, and whether it is still the same speaker in the same register. Runs can be repeated: what is
done stays done. Writes wav/<id>.flac at 22,050 Hz and report-<part>.jsonl with every take and why it failed."""
import fcntl, json, os, re, sys, time, traceback, unicodedata
import librosa, numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):  # Gone from the newest PyTorch, still used by voxcpm 2.0.3.
    torch.jit.script = lambda f, *a, **k: f
from resemblyzer import VoiceEncoder
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from voxcpm import VoxCPM
from sound import ECHO_LIMIT_DB, clean, pauses, same_loudness

HERE = os.path.dirname(os.path.abspath(__file__))
part, parts, out, voice = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
tries = int(sys.argv[5]) if len(sys.argv) > 5 else 4
hours = float(sys.argv[6]) if len(sys.argv) > 6 else 9
language, RATE = voice[:2], 22050
lessons = json.load(open(f"{HERE}/training/{language}.json", encoding="utf-8"))
if any("ipa" in o for o in lessons):  # Without sounds (foreign names) the small voice can't use it, so don't say it.
    lessons = [o for o in lessons if "ipa" in o]
if len(sys.argv) > 7:
    lessons = lessons[:int(sys.argv[7])]
os.makedirs(out + "/wav", exist_ok=True)
report = open(f"{out}/report-{part}.jsonl", "a", encoding="utf-8")
begin = time.time()

gpu = torch.cuda.is_available()
# Loading takes 11 GB of memory for a moment, so two processes take turns.
with open("/tmp/vox-load.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    model = VoxCPM.from_pretrained(os.environ.get("VOX_MODEL", "openbmb/VoxCPM2"), load_denoiser=False, optimize=False)
    name = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
    kind = torch.float16 if gpu else torch.float32
    reader = WhisperProcessor.from_pretrained(name)
    ears = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=kind).to("cuda" if gpu else "cpu").eval()
encoder = VoiceEncoder("cuda" if gpu else "cpu")
rate = model.tts_model.sample_rate
print("GELADEN", flush=True)


def heard(x):
    """What a transcriber makes of [x], at 16 kHz."""
    f = reader(x, sampling_rate=16000, return_tensors="pt").input_features.to(ears.device, kind)
    with torch.no_grad():
        ids = ears.generate(f, language=language, task="transcribe", max_new_tokens=200)
    return reader.batch_decode(ids, skip_special_tokens=True)[0].strip()


# Different letters for one sound: a transcriber picks another spelling and still heard it right. "Tee u-käännös" and
# "TU-käännös" sound the same, and so do the Greek η, ι, υ, ει and οι.
SAME = {"fi": [("teeukää", "tukää")],
        "el": [("αι", "ε"), ("ει", "ι"), ("οι", "ι"), ("υι", "ι"), ("ου", "u"), ("αυ", "αβ"), ("ευ", "εβ"), ("η", "ι"), ("υ", "ι"), ("ω", "ο"), ("ς", "σ"), ("γγ", "γκ")]}


def plain(t):
    t = unicodedata.normalize("NFC", t.lower())
    if language == "el":  # The accent goes, but "αϊ" stays two sounds.
        t = "".join(c for c in unicodedata.normalize("NFD", t.replace("ϊ", "j").replace("ΐ", "j").replace("άι", "αj").replace("όι", "οj")) if c != "\u0301")
    t = "".join(c for c in t if c.isalnum())
    for a, b in SAME.get(language, ()):
        t = t.replace(a, b)
    return re.sub(r"([β-ω])\1", r"\1", t) if language == "el" else t


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, d in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (c != d))
    return row[-1]


def pitch(x):
    """The middle pitch of the voiced sound, in Hz."""
    f0 = librosa.yin(x, fmin=60, fmax=400, sr=16000, frame_length=1024, hop_length=256)
    frames = librosa.util.frame(np.pad(x, 512), frame_length=1024, hop_length=256)[:, :len(f0)]
    loud = np.sqrt((frames ** 2).mean(0))
    good = []
    for i in np.flatnonzero(loud > .12 * np.percentile(loud, 95)):
        p = int(16000 / f0[i])
        a, b = frames[:-p, i], frames[p:, i]
        if a @ b > .8 * np.sqrt((a @ a) * (b @ b) + 1e-12):
            good.append(f0[i])
    return float(np.median(good)) if good else 0.


def speaker(x):
    return encoder.embed_utterance((x / np.abs(x).max() * .7).astype(np.float32))


reference = librosa.load(f"{HERE}/references/{voice}.flac", sr=16000)[0]
# The example of the Greek man is livelier (158 Hz) than he speaks: this is the middle of 34 trial takes.
TONE = {"el-man-2": 135}
who, tone = speaker(reference), TONE.get(voice) or pitch(reference)
print(f"Voorbeeld: toon {tone:.0f} Hz", flush=True)
done = total = 0
for lesson in lessons[part::parts]:
    file = f"{out}/wav/{lesson['id']}.flac"
    if os.path.exists(file):
        done, total = done + 1, total + sf.info(file).duration
        continue
    if time.time() - begin > hours * 3600:
        print("TIJD OM", flush=True)
        break
    for attempt in range(tries):
        t = time.time()
        try:
            torch.manual_seed(1000 * int(re.sub(r"\D", "", lesson["id"])) % 2 ** 31 + attempt)
            x = np.asarray(model.generate(text=lesson["text"], reference_wav_path=f"{HERE}/references/{voice}.flac", cfg_value=2.0, inference_timesteps=10), float)
            left = max((p[0] for p in pauses(x, rate)), default=-99)
            x = same_loudness(clean(x, rate), rate)
            low = librosa.resample(x, orig_sr=rate, target_sr=16000).astype(np.float32)
            text = heard(low)
            wrong = min(distance(plain(w), plain(text)) / len(plain(w)) for w in (lesson["text"], lesson.get("heard") or lesson["text"]))
            like, hz = float(speaker(low) @ who), pitch(low)
            speech = librosa.effects.split(low, top_db=35, frame_length=1024, hop_length=256)
            tempo = len(lesson["text"]) / max(.1, sum(b - a for a, b in speech) / 16000)
            why = [w for w, bad in (("woorden", wrong > .05), ("echo of adem", left > ECHO_LIMIT_DB), ("andere stem", like < .82),
                                    ("andere toon", not hz or abs(12 * np.log2(hz / tone)) > 4.5), ("tempo", not 9 <= tempo <= 23)) if bad]
        except Exception:
            print("MISLUKT", lesson["id"], flush=True)
            traceback.print_exc()
            continue
        report.write(json.dumps({"id": lesson["id"], "attempt": attempt + 1, "why": why, "wrong": round(wrong, 3), "left": round(left), "like": round(like, 3), "hz": round(hz),
                                 "tempo": round(tempo, 1), "seconds": round(len(x) / rate, 2), "work": round(time.time() - t, 1), "heard": text}, ensure_ascii=False) + "\n")
        report.flush()
        print("AFGEKEURD" if why else "GOED", lesson["id"], attempt + 1, f"{len(x) / rate:.1f} s, {time.time() - t:.0f} s werk", ", ".join(why), flush=True)
        if not why:
            # Only a moment of silence around the words.
            a, b = int(speech[0][0] / 16000 * rate), int(speech[-1][1] / 16000 * rate)
            x = x[max(0, a - int(.05 * rate)):b + int(.1 * rate)]
            y = librosa.resample(x, orig_sr=rate, target_sr=RATE)
            sf.write(file + ".tmp", y / max(1, np.abs(y).max() / .98), RATE, format="FLAC", subtype="PCM_16")
            os.replace(file + ".tmp", file)
            done, total = done + 1, total + len(y) / RATE
            break
    print(f"STAND {done} zinnen, {total / 60:.1f} minuten", flush=True)
print("KLAAR", flush=True)

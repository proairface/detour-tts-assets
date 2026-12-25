"""speak.py <part> <parts> <output folder> [voices] [takes]

Every voice in references/ says the sentences of its language, several times. Each take is checked for an echo,
cleaned, and brought to the same loudness. The best take per sentence goes to best/, with
the same take before cleaning in original/, and the others go to rest/."""
import fcntl, json, os, sys, time, traceback
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):  # Gone from the newest PyTorch, still used by voxcpm 2.0.3.
    torch.jit.script = lambda f, *a, **k: f
from voxcpm import VoxCPM
from sound import ECHO_LIMIT_DB, clean, pauses, same_loudness

HERE = os.path.dirname(os.path.abspath(__file__))
part, parts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
voices = sorted(f[:-5] for f in os.listdir(HERE + "/references"))
if len(sys.argv) > 4 and sys.argv[4]:
    voices = sys.argv[4].split(",")
takes = int(sys.argv[5]) if len(sys.argv) > 5 else 3
sentences = json.load(open(HERE + "/sentences.json", encoding="utf-8"))
for d in ("best", "rest", "original"):
    os.makedirs(os.path.join(out, d), exist_ok=True)
# Loading takes 11 GB of memory for a moment, so two processes take turns.
with open("/tmp/vox-load.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    model = VoxCPM.from_pretrained(os.environ.get("VOX_MODEL", "openbmb/VoxCPM2"), load_denoiser=False, optimize=False)
rate, failed = model.tts_model.sample_rate, 0
print("GELADEN", flush=True)
for voice in voices[part::parts]:
    for s, text in enumerate(sentences[voice[:2]], 1):
        made = []
        for take in range(takes):
            t = time.time()
            try:
                torch.manual_seed(1000 * s + take)
                x = np.asarray(model.generate(text=text, reference_wav_path=f"{HERE}/references/{voice}.flac", cfg_value=2.0, inference_timesteps=10), float)
                left = max((p[0] for p in pauses(x, rate)), default=ECHO_LIMIT_DB)
                made.append((left, len(x) / rate, same_loudness(clean(x, rate), rate), same_loudness(x, rate)))
                print(f"KLAAR {voice} zin {s} poging {take + 1}: {len(x) / rate:.1f} s, rest in pauze {left:.0f} dB, {time.time() - t:.0f} s werk", flush=True)
            except Exception:
                failed += 1
                print(f"MISLUKT {voice} zin {s} poging {take + 1}", flush=True)
                traceback.print_exc()
        if not made:
            continue
        # A take that lasts much longer or shorter than the others lost or invented words.
        middle = float(np.median([m[1] for m in made]))
        made.sort(key=lambda m: (abs(m[1] / middle - 1) > .3, m[0] > ECHO_LIMIT_DB, abs(m[1] / middle - 1) if m[0] <= ECHO_LIMIT_DB else m[0]))
        sf.write(f"{out}/original/{voice}-{s}.mp3", made[0][3], rate)
        for i, (_, _, x, _) in enumerate(made):
            sf.write(f"{out}/best/{voice}-{s}.flac" if i == 0 else f"{out}/rest/{voice}-{s}-{i}.mp3", x, rate)
sys.exit(1 if failed else 0)

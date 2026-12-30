"""make_notebook.py <commit>: writes listening-test.ipynb and, per voice, lessons-*.ipynb and training-*.ipynb, which fetch these scripts at exactly that commit."""
import json, os, sys
commit = sys.argv[1]
assert len(commit) == 40
setup = '''# Stap 1: installeren, los van Kaggles eigen pakketten, en alles ophalen (ongeveer 5 GB)
import os, subprocess, sys, tarfile, urllib.request
from importlib.metadata import version
COMMIT = "%s"
smi = next((p for p in ("/usr/bin/nvidia-smi", "/opt/bin/nvidia-smi") if os.path.exists(p)), None)
gpus = subprocess.run([smi, "-L"], capture_output=True, text=True).stdout if smi else ""
print(gpus or "Geen GPU gevonden")
assert "GPU 0" in gpus, "Geen GPU: zet Accelerator op GPU T4 x2 en start opnieuw."
urllib.request.urlretrieve("https://codeload.github.com/proairface/detour-tts-assets/tar.gz/" + COMMIT, "/tmp/tts.tar.gz")
tarfile.open("/tmp/tts.tar.gz").extractall("/tmp/tts", filter="data")
CODE = "/tmp/tts/detour-tts-assets-" + COMMIT + "/making-voices"
PY = "/tmp/vox/bin/python"
subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", "/tmp/vox"], check=True)
keep = ["%%s==%%s" %% (p, version(p).split("+")[0]) for p in ("torch", "torchaudio")]
print("Installeren...", keep, flush=True)
subprocess.run([sys.executable, "-m", "pip", "--python", PY, "install", "-q", "voxcpm==2.0.3", *keep], check=True)
print("Model ophalen...", flush=True)
subprocess.run([PY, "-c", "from huggingface_hub import snapshot_download as d; d('openbmb/VoxCPM2')"], check=True)
print("Stap 1 is klaar", flush=True)''' % commit
run = '''# Stap 2: laten inspreken, controleren en schoonmaken, op elke GPU een deel
import shutil, time
WORK = "/kaggle/working"
OUT = WORK + "/stemmen"
os.makedirs(OUT, exist_ok=True)
parts = max(1, gpus.count("GPU "))
total = 3 * 3 * len(os.listdir(CODE + "/references"))
logs = ["%s/log-%d.txt" % (OUT, i) for i in range(parts)]
jobs = [subprocess.Popen([PY, CODE + "/speak.py", str(i), str(parts), OUT], stdout=open(logs[i], "w"), stderr=subprocess.STDOUT,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))) for i in range(parts)]
while any(j.poll() is None for j in jobs):
    time.sleep(30)
    print(sum(open(l).read().count("KLAAR") for l in logs), "van de", total, "opnames klaar", flush=True)
shutil.make_archive(WORK + "/detour-stemproef-4", "zip", OUT)
if all(j.returncode == 0 for j in jobs):
    print("Alles gelukt")
else:
    for l in logs:
        print("----", l, open(l).read()[-1500:], sep=chr(10))
    print("Er ging iets mis: stuur een schermafbeelding van deze tekst")'''
lessons = '''# Stap 2: de lessen inspreken en keuren, op elke GPU een deel. Dit duurt uren; het stopt vanzelf
import collections, json, random, shutil, time
WORK, VOICE, HOURS = "/kaggle/working", "@VOICE@", 9.5
OUT = WORK + "/lessen-" + VOICE
os.makedirs(OUT, exist_ok=True)
parts = max(1, gpus.count("GPU "))
total = sum("ipa" in o for o in json.load(open(CODE + "/training/" + VOICE[:2] + ".json")))
logs = ["%s/log-%d.txt" % (OUT, i) for i in range(parts)]
jobs = [subprocess.Popen([PY, CODE + "/teach.py", str(i), str(parts), OUT, VOICE, "4", str(HOURS)], stdout=open(logs[i], "w"), stderr=subprocess.STDOUT,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))) for i in range(parts)]
WAV, begin = OUT + "/wav", time.time()
while any(j.poll() is None for j in jobs):
    time.sleep(120)
    n = len(os.listdir(WAV)) if os.path.isdir(WAV) else 0
    print("%d van de %d zinnen goedgekeurd na %.1f uur" % (n, total, (time.time() - begin) / 3600), flush=True)
takes = [json.loads(l) for i in range(parts) for l in open("%s/report-%d.jsonl" % (OUT, i))]
good = [t for t in takes if not t["why"]]
print(len(takes), "opnames gemaakt,", len(good), "goed, samen", round(sum(t["seconds"] for t in good) / 60), "minuten")
print("Afgekeurd om:", dict(collections.Counter(w for t in takes for w in t["why"])))
# Een klein bestand om te laten horen: de verslagen en veertig willekeurige zinnen. De rest blijft bij Kaggle, voor de training.
CHECK = "/tmp/controle"
os.makedirs(CHECK, exist_ok=True)
for f in os.listdir(OUT):
    if f.endswith((".txt", ".jsonl")):
        shutil.copy(OUT + "/" + f, CHECK)
for t in random.Random(1).sample(good, min(40, len(good))):
    shutil.copy(WAV + "/" + t["id"] + ".flac", CHECK)
shutil.make_archive(WORK + "/detour-lessen-" + VOICE + "-controle", "zip", CHECK)
shutil.make_archive(WORK + "/detour-lessen-" + VOICE, "zip", OUT)
shutil.rmtree(OUT)
if all(j.returncode == 0 for j in jobs):
    print("Alles gelukt")
else:
    for i in range(parts):
        print("----", open("%s/log-%d.txt" % (CHECK, i)).read()[-1500:], sep=chr(10))
    print("Er ging iets mis: stuur een schermafbeelding van deze tekst")'''
train_setup = setup[:setup.index("print(\"Installeren...\"")] + '''print("Installeren...", keep, flush=True)
subprocess.run([sys.executable, "-m", "pip", "--python", PY, "install", "-q", "piper-tts==1.9.2", "lightning>=2,<3", "tensorboard<3", "tensorboardX<3", "jsonargparse[signatures]>=4.27.7",
                "onnx<2", "pysilero-vad>=2.1,<3", "librosa<1", "numba", "soundfile", "huggingface_hub", *keep], check=True)
print("Startmodel ophalen...", flush=True)
subprocess.run([PY, "-c", "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('rhasspy/piper-checkpoints', 'nl/nl_BE/rdh/medium/epoch=2999-step=690000.ckpt', repo_type='dataset'), '/tmp/start.ckpt')"], check=True)
print("Stap 1 is klaar", flush=True)'''
training = '''# Stap 2: de lessen zoeken, en trainen tot het klaar is of de tijd om is
import glob, shutil, time, zipfile
WORK, VOICE, LANGUAGE, NAME, EPOCHS, HOURS = "/kaggle/working", "@VOICE@", "@VOICE@"[:2], "@NAME@", @EPOCHS@, 10.5
LESSONS = "/tmp/lessen"
os.makedirs(LESSONS, exist_ok=True)
seen = []
for folder, _, files in os.walk("/kaggle/input", followlinks=True):
    seen += [folder + "/" + n for n in files]
for f in seen:
    if "detour-lessen-" in f and VOICE not in f:
        continue  # The lessons of another voice.
    if f.endswith(".flac") and "/proef/" not in f:
        shutil.copy(f, LESSONS)
    elif f.endswith(".zip") and "controle" not in f and "proef" not in f:
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if n.endswith(".flac"):
                    open(LESSONS + "/" + os.path.basename(n), "wb").write(z.read(n))
found = len(os.listdir(LESSONS))
print(found, "lessen gevonden")
if found < 1000:
    print("Dit is er toegevoegd bij Input (%d bestanden):" % len(seen))
    for folder, folders, files in os.walk("/kaggle/input", followlinks=True):
        print("  ", folder, "mappen:", folders[:8], "bestanden:", files[:8])
assert found > 1000, "De lessen ontbreken: kies Add Input en voeg het notebook met de lessen van deze stem toe. Stuur anders deze tekst op."
OUT = WORK + "/training"
os.makedirs(OUT, exist_ok=True)
earlier = sorted(glob.glob("/kaggle/input/**/training/last.ckpt", recursive=True), key=os.path.getmtime)
if earlier:
    old = os.path.dirname(earlier[-1])
    shutil.copy(earlier[-1], OUT)
    if os.path.isdir(old + "/proef"):
        shutil.copytree(old + "/proef", OUT + "/proef", dirs_exist_ok=True)
    print("Ik ga verder met de vorige training", flush=True)
log = open(OUT + "/training.txt", "a")
begin, ok = time.time(), False
for precision in ("16-mixed", "32-true"):
    left = HOURS - (time.time() - begin) / 3600
    job = subprocess.Popen([PY, CODE + "/train.py", LESSONS, LANGUAGE, OUT, "/tmp/start.ckpt", str(EPOCHS), str(left)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           env=dict(os.environ, TRAIN_PRECISION=precision))
    for line in job.stdout:
        log.write(line)
        log.flush()
        if line.startswith(("RONDE", "KLAAR", "TIJD", "STUK")) or "lessen" in line[:20]:
            print(line, end="", flush=True)
    ok = job.wait() == 0
    if ok:
        break
    print("Met", precision, "ging het mis", flush=True)
log.close()
if ok:
    ok = subprocess.run([PY, CODE + "/export.py", OUT, LANGUAGE, NAME]).returncode == 0
PROOF = "/tmp/proef"
os.makedirs(PROOF, exist_ok=True)
for f in ("training.txt", "config.json"):
    if os.path.exists(OUT + "/" + f):
        shutil.copy(OUT + "/" + f, PROOF)
for d in ("proef", "log"):
    if os.path.isdir(OUT + "/" + d):
        shutil.copytree(OUT + "/" + d, PROOF + "/" + d, dirs_exist_ok=True)
shutil.make_archive(WORK + "/detour-training-" + VOICE + "-proef", "zip", PROOF)
if ok:
    print("Alles gelukt")
else:
    print(open(OUT + "/training.txt").read()[-2500:])
    print("Er ging iets mis: stuur een schermafbeelding van deze tekst")'''
def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
    return dict(c, execution_count=None, outputs=[]) if kind == "code" else c
lesson_setup = setup.replace('"voxcpm==2.0.3", *keep]', '"voxcpm==2.0.3", "librosa", "webrtcvad-wheels", *keep]')
lesson_setup = lesson_setup.replace('print("Model ophalen...", flush=True)', 'subprocess.run([sys.executable, "-m", "pip", "--python", PY, "install", "-q", "--no-deps", "resemblyzer==0.1.4"], check=True)\nprint("Modellen ophalen...", flush=True)')
lesson_setup = lesson_setup.replace("d('openbmb/VoxCPM2')", "d('openbmb/VoxCPM2'); d('openai/whisper-large-v3-turbo', allow_patterns=['*.json', '*.txt', 'model.safetensors'])").replace("ongeveer 5 GB", "ongeveer 7 GB")
assert "resemblyzer" in lesson_setup and "whisper" in lesson_setup and "librosa" in lesson_setup
for code in (setup, run, lesson_setup, lessons, train_setup, training.replace("@EPOCHS@", "1")):
    compile(code, "cell", "exec")
def write(name, intro, *codes):
    notebook = {"cells": [cell("markdown", intro)] + [cell("code", c) for c in codes],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                             "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}},
                "nbformat": 4, "nbformat_minor": 4}
    json.dump(notebook, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "w"), ensure_ascii=False, indent=1)
write("listening-test.ipynb", "# Detour-TTS: stemproef 4\nKies **Save Version**, dan **Save & Run All**, en download daarna `detour-stemproef-4.zip` bij **Output**.", setup, run)
# Which voice of references/, its file name in the app, what to call it, and how many rounds. The first voice was good after 233.
for voice, name, words, rounds in (("fi-man-1", "fi_FI-detour-man", "de Finse man", 1000), ("fi-vrouw-1", "fi_FI-detour-vrouw", "de Finse vrouw", 300),
                                  ("el-man-2", "el_GR-detour-man", "de Griekse man", 300), ("el-vrouw-2", "el_GR-detour-vrouw", "de Griekse vrouw", 300)):
    fill = lambda code: code.replace("@VOICE@", voice).replace("@NAME@", name).replace("@EPOCHS@", str(rounds))
    write(f"lessons-{voice}.ipynb", f"# Detour-TTS: lessen voor {words}\nHet grote model spreekt de zinnen in waar onze eigen stem van leert. Kies **Save Version**, dan **Save & Run All**. "
          f"Download daarna `detour-lessen-{voice}-controle.zip` bij **Output** (het kleine bestand). Gooi dit notebook niet weg: de training gebruikt de rest.", lesson_setup, fill(lessons))
    write(f"training-{voice}.ipynb", f"# Detour-TTS: {words} trainen\nVoeg eerst het notebook met de lessen van {words} toe: **Add Input**, dan **Your Work**. Kies daarna **Save Version**, dan **Save & Run All**. "
          f"Download daarna `detour-training-{voice}-proef.zip` bij **Output**. Om verder te trainen voeg je ook de uitkomst van dit notebook zelf toe als input, en draai je het nog een keer.", train_setup, fill(training))

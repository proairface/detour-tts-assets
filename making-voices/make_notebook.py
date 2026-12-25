"""make_notebook.py <commit>: writes listening-test.ipynb and lessons-fi.ipynb, which fetch these scripts at exactly that commit."""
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
WORK, VOICE, HOURS = "/kaggle/working", "fi-man-1", 9.5
OUT = WORK + "/lessen-" + VOICE
os.makedirs(OUT, exist_ok=True)
parts = max(1, gpus.count("GPU "))
total = len(json.load(open(CODE + "/training/" + VOICE[:2] + ".json")))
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
def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
    return dict(c, execution_count=None, outputs=[]) if kind == "code" else c
lesson_setup = setup.replace('"voxcpm==2.0.3", *keep]', '"voxcpm==2.0.3", "librosa", "webrtcvad-wheels", *keep]')
lesson_setup = lesson_setup.replace('print("Model ophalen...", flush=True)', 'subprocess.run([sys.executable, "-m", "pip", "--python", PY, "install", "-q", "--no-deps", "resemblyzer==0.1.4"], check=True)\nprint("Modellen ophalen...", flush=True)')
lesson_setup = lesson_setup.replace("d('openbmb/VoxCPM2')", "d('openbmb/VoxCPM2'); d('openai/whisper-large-v3-turbo', allow_patterns=['*.json', '*.txt', 'model.safetensors'])").replace("ongeveer 5 GB", "ongeveer 7 GB")
assert "resemblyzer" in lesson_setup and "whisper" in lesson_setup and "librosa" in lesson_setup
for code in (setup, run, lesson_setup, lessons):
    compile(code, "cell", "exec")
def write(name, intro, *codes):
    notebook = {"cells": [cell("markdown", intro)] + [cell("code", c) for c in codes],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                             "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}},
                "nbformat": 4, "nbformat_minor": 4}
    json.dump(notebook, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "w"), ensure_ascii=False, indent=1)
write("listening-test.ipynb", "# Detour-TTS: stemproef 4\nKies **Save Version**, dan **Save & Run All**, en download daarna `detour-stemproef-4.zip` bij **Output**.", setup, run)
write("lessons-fi.ipynb", "# Detour-TTS: Finse lessen\nHet grote model spreekt de zinnen in waar onze eigen Finse stem van leert. Kies **Save Version**, dan **Save & Run All**. "
      "Download daarna `detour-lessen-fi-man-1-controle.zip` bij **Output** (het kleine bestand). Gooi dit notebook niet weg: de training gebruikt de rest.", lesson_setup, lessons)

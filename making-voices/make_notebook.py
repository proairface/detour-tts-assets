"""make_notebook.py <commit>: writes listening-test.ipynb, which fetches these scripts at exactly that commit."""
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
def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
    return dict(c, execution_count=None, outputs=[]) if kind == "code" else c
for code in (setup, run):
    compile(code, "cell", "exec")
notebook = {"cells": [cell("markdown", "# Detour-TTS: stemproef 4\\nKies **Save Version**, dan **Save & Run All**, en download daarna `detour-stemproef-4.zip` bij **Output**.".replace("\\n", "\n")), cell("code", setup), cell("code", run)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}},
            "nbformat": 4, "nbformat_minor": 4}
json.dump(notebook, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "listening-test.ipynb"), "w"), ensure_ascii=False, indent=1)

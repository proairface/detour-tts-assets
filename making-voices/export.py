"""export.py <training folder> <language> <voice name>: turns last.ckpt into the file an app reads (.onnx with its .onnx.json) and
lets that file say the test sentences, so what is heard is what the app will get."""
import json, os, subprocess, sys, unicodedata
import numpy as np, onnxruntime, soundfile as sf

out, language, name = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))
# Piper's exporter, with our stand-in for the helper its package lacks.
code = f"import sys; sys.path.insert(0, {HERE!r}); import train; from piper_tts.train.export_onnx import main; main()"
subprocess.run([sys.executable, "-c", code, "--checkpoint", f"{out}/last.ckpt", "--output-file", f"{out}/{name}.onnx"], check=True)
config = json.load(open(f"{out}/config.json", encoding="utf-8"))
json.dump(config, open(f"{out}/{name}.onnx.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
voice = onnxruntime.InferenceSession(f"{out}/{name}.onnx", providers=["CPUExecutionProvider"])
table, tuning = config["phoneme_id_map"], config["inference"]
os.makedirs(out + "/proef/app", exist_ok=True)
for i, t in enumerate(json.load(open(f"{HERE}/training/{language}-test.json", encoding="utf-8")), 1):
    ids = table["^"] + table["_"] + [n for c in unicodedata.normalize("NFD", t["ipa"]) for n in table[c] + table["_"]] + table["$"]
    y = voice.run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64),
                         "scales": np.array([tuning["noise_scale"], tuning["length_scale"], tuning["noise_w"]], np.float32)})[0].squeeze()
    sf.write(f"{out}/proef/app/{i}.flac", y / max(1, np.abs(y).max() / .98), config["audio"]["sample_rate"])
print("Klaar:", f"{out}/{name}.onnx", round(os.path.getsize(f"{out}/{name}.onnx") / 1e6), "MB")

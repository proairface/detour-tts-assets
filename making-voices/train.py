"""train.py <lessons folder> <language> <output folder> <starting checkpoint> [epochs] [hours] [batch] [save every]

Teaches a small Piper voice what teach.py recorded. Runs on every GPU there is, stops in time, and goes on from
<output folder>/last.ckpt when that exists, so a long training can be done in parts. The training code is Piper's own (the
piper-tts package, GPL, a tool we run and don't ship). It writes proef/<epoch>/ with test sentences, to hear it learn."""
import csv, glob, json, os, sys, time, types, unicodedata
import numba, numpy as np, soundfile as sf, torch


@numba.njit(cache=False)
def best_path(path, value, frames, symbols):
    """The best way to spread the frames of each recording over its symbols, in order. Overwrites [value]."""
    for b in range(path.shape[0]):
        n, m, v = frames[b], symbols[b], value[b]
        for t in range(n):
            for s in range(max(0, m + t - n), min(m, t + 1)):
                stay = v[t - 1, s] if t > 0 and s < t else -1e9
                step = (v[t - 1, s - 1] if t > 0 else -1e9) if s > 0 else (0. if t == 0 else -1e9)
                v[t, s] += max(stay, step)
        s = m - 1
        for t in range(n - 1, -1, -1):
            path[b, t, s] = 1
            if s > 0 and (s == t or v[t - 1, s] < v[t - 1, s - 1]):
                s -= 1


# The package lacks its compiled helper for this, so ours takes its place.
core = types.ModuleType("piper_tts.train.vits.monotonic_align.monotonic_align.core")
core.maximum_path_c = best_path
sys.modules["piper_tts.train.vits.monotonic_align.monotonic_align"] = types.ModuleType("piper_tts.train.vits.monotonic_align.monotonic_align")
sys.modules[core.__name__] = core

import lightning as L
from lightning.pytorch.callbacks import Checkpoint
from lightning.pytorch.loggers import CSVLogger
from piper_tts.phoneme_ids import phonemes_to_ids
from piper_tts.train.checkpoint import allow_checkpoint_paths
from piper_tts.train.vits.dataset import VitsDataModule
from piper_tts.train.vits.lightning import VitsModel

HERE = os.path.dirname(os.path.abspath(__file__))


class Data(VitsDataModule):
    def setup(self, stage):
        # Only the first of several processes prepares the data; the others read what it made.
        if self.piper_config is None:
            self.prepare_data()
        super().setup(stage)


class Keeper(Checkpoint):
    """Saves and lets the voice speak every [every] epochs, and stops when the time is up."""

    def __init__(self, out, every, hours, tests):
        self.out, self.every, self.end, self.tests, self.begin = out, every, time.time() + hours * 3600, tests, time.time()

    def on_train_epoch_start(self, trainer, model):
        self.t = time.time()

    def on_train_epoch_end(self, trainer, model):
        epoch = trainer.current_epoch + 1
        late = trainer.strategy.reduce_boolean_decision(time.time() > self.end, all=False)
        if trainer.is_global_zero:
            v = {k: float(x) for k, x in trainer.callback_metrics.items()}
            print(f"RONDE {epoch} van {trainer.max_epochs}: {time.time() - self.t:.0f} s, val_mel {v.get('val_mel', 0):.3f}, duur {v.get('val_dur', 0):.3f}", flush=True)
        if late or epoch % self.every == 0 or epoch == trainer.max_epochs:
            if trainer.is_global_zero:
                self.speak(model, epoch)
            trainer.save_checkpoint(self.out + "/new.ckpt")
            if trainer.is_global_zero:
                os.replace(self.out + "/new.ckpt", self.out + "/last.ckpt")
        if late:
            trainer.should_stop = True

    def speak(self, model, epoch):
        folder = f"{self.out}/proef/{epoch:04d}"
        os.makedirs(folder, exist_ok=True)
        model.model_g.eval()
        with torch.no_grad():
            for i, t in enumerate(self.tests, 1):
                ids = torch.LongTensor([phonemes_to_ids(list(unicodedata.normalize("NFD", t["ipa"])))]).to(model.device)
                y = model.model_g.infer(ids, torch.LongTensor([ids.size(1)]).to(model.device), noise_scale=.5, length_scale=1., noise_scale_w=.4)[0]
                y = y.squeeze().float().cpu().numpy()
                sf.write(f"{folder}/{i}.flac", y / max(1, np.abs(y).max() / .98), model.hparams.sample_rate)
        model.model_g.train()


def main():
    lessons, language, out, start = sys.argv[1:5]
    epochs, hours, batch, every = [f(sys.argv[i]) if len(sys.argv) > i else d for i, f, d in ((5, int, 1000), (6, float, 10.5), (7, int, 16), (8, int, 25))]
    os.makedirs(out, exist_ok=True)
    L.seed_everything(1, workers=True)
    torch.set_float32_matmul_precision("high")
    table = f"{out}/lessons.csv"
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        have = {os.path.basename(f)[:-5] for f in glob.glob(lessons + "/*.flac")}
        rows = [(l["id"] + ".flac", l["ipa"]) for l in json.load(open(f"{HERE}/training/{language}.json", encoding="utf-8")) if "ipa" in l and l["id"] in have]
        with open(table, "w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter="|").writerows(rows)
        print(len(rows), "lessen", flush=True)
    last = out + "/last.ckpt"
    last = last if os.path.exists(last) else None
    # The cache is outside the output, so it isn't saved with it. The sentences are sounds already: phoneme_type "text".
    data = Data(csv_path=table, audio_dir=lessons, cache_dir=os.environ.get("LESSON_CACHE", "/tmp/lesson-cache"), espeak_voice=language, config_path=out + "/config.json",
                voice_name=language, batch_size=batch, validation_split=.03, num_test_examples=3, phoneme_type="text", num_workers=int(os.environ.get("LESSON_WORKERS", 2)), length_bucketing=False)
    # The starting voice (rdh) had the second judge (mrd) too, so all of its knowledge is used.
    model = VitsModel(batch_size=batch, use_mrd=True, warmstart_ckpt=None if last else start, mos_metric=None)
    gpus = torch.cuda.device_count()
    many = gpus > 1 or int(os.environ.get("TRAIN_PROCESSES", 1)) > 1
    trainer = L.Trainer(max_epochs=epochs, accelerator="gpu" if gpus else "cpu", devices=gpus or int(os.environ.get("TRAIN_PROCESSES", 1)),
                        strategy="ddp_find_unused_parameters_true" if many else "auto", callbacks=[Keeper(out, every, hours, json.load(open(f"{HERE}/training/{language}-test.json", encoding="utf-8")))],
                        logger=CSVLogger(out, name="log"), enable_progress_bar=False, num_sanity_val_steps=0, log_every_n_steps=10)
    allow_checkpoint_paths()
    trainer.fit(model, data, ckpt_path=last)
    if trainer.is_global_zero:
        # The app sends sounds from our own reader, in the form other Piper voices call "espeak".
        config = json.load(open(out + "/config.json", encoding="utf-8"))
        config["phoneme_type"] = "espeak"
        config["inference"] = {"noise_scale": .5, "length_scale": 1, "noise_w": .4}
        json.dump(config, open(out + "/config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("KLAAR" if trainer.current_epoch >= epochs else "TIJD OM", "na ronde", trainer.current_epoch, flush=True)


if __name__ == "__main__":
    main()

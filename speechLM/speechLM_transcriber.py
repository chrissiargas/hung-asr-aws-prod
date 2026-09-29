"""Black-box Greek ASR on top of a trained Dual-Fusion checkpoint.

Lives in product/ next to fair_speechLM.py, fair_eval.py, model.py, parser.py. The model is read from
product/checkpoints (next to this file, wherever you run it from; --checkpoint_dir overrides it):

    checkpoints/
        config.json          # from the training run folder
        checkpoint-XXXX/     # model.safetensors (or shards), trainer_state.json

Python, with the default model (legacy decoding, clean style):

    from speechLM_transcriber import DualFusionASR
    from sample_asr_input import transcribe_folder

    asr = DualFusionASR()
    results = transcribe_folder("/path/to/audio", asr, sample_rate=16000, batch_size=8)

Command line, with one audio file or a folder of audio files:

    python product/speechLM_transcriber.py /path/to/clip.wav
    python product/speechLM_transcriber.py /path/to/audio_dir --batch_size 8 --out results.jsonl

Add --manifest to score the transcripts against reference texts (WER / CER, printed and saved next to --out):

    python product/speechLM_transcriber.py /path/to/audio_dir --manifest refs.jsonl --out results.jsonl

Everything (weight loading, position-id fix, decoding presets, style tags) is the same code path as
fair_speechLM.py, so transcripts match the evaluation runs. Differences a user should know about:
  * audio longer than 30 s is cut into <=30 s chunks at quiet points and the texts are joined;
  * the model has no word timestamps, so "words" is always [] and "score" is always 0.0;
  * the model is Hungarian-only; `language` is only echoed back.
"""
import json
import os
import sys
import warnings
from os.path import abspath, dirname
import logging
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

logging.disable(logging.CRITICAL)
from environment import set_environment

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
set_environment()

import numpy as np
import torch
import torchaudio.functional as AF
from pathlib import Path

import fair_eval as fe
from fair_speechLM import (DualFusionTranscriber, load_trained_weights, resolve_checkpoint, use_training_position_ids)
from model import get_model
from utils import init_gpu
from parser import Parser
# ------------------------------------------------------------------ default model
DEFAULT_CHECKPOINT_DIR = '/data-sinno/c.siargkas/checkpoints/dual_fusion_checkpoints/hu-asr-medium-3-0/whisper-large-v3_Racka-4B/[\'common_voice\', \'fleurs\', \'speech_massive\', \'voxpopuli\', \'yodas\', \'dataocean_asr_657\', \'dataocean_asr_659\', \'datatang_asr_1\', \'datatang_asr_2\']@Aug31_12-08'
DEFAULT_DECODING = "legacy"
DEFAULT_STYLE = "off"
SPEECH_ENCODER_ID = "openai/whisper-large-v3"
LANGUAGE_MODEL_ID = "elte-nlp/Racka-4B"

MODEL_SR = fe.SAMPLING_RATE  # 16 kHz, what Whisper's feature extractor expects
CHUNK_S = fe.MAX_AUDIO_S     # the encoder sees at most 30 s at once
SEARCH_S = 5.0               # look for a quiet cut point in the last 5 s of each chunk


def split_long_audio(wave, sr=MODEL_SR):
    """Split into <=30 s chunks, cutting at the quietest 20 ms frame of the last 5 s of each chunk."""
    max_len, search, frame = int(CHUNK_S * sr), int(SEARCH_S * sr), int(0.02 * sr)
    chunks, start = [], 0
    while len(wave) - start > max_len:
        window = wave[start + max_len - search:start + max_len]
        n = len(window) // frame
        energy = (window[:n * frame].reshape(n, frame) ** 2).mean(axis=1)
        cut = start + max_len - search + int(energy.argmin()) * frame
        chunks.append(wave[start:cut])
        start = cut
    chunks.append(wave[start:])
    return chunks


def load_model_args(checkpoint_dir):
    """YAML defaults of `exp`, overridden by the run's config.json (same rule as utils.init)."""
    config_file = os.path.join(checkpoint_dir, "config.json")
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"{config_file} not found; copy config.json from the training run folder")
    conf = Parser()
    conf.get_args()
    args = conf.dual_fuse_args
    with open(config_file, encoding="utf-8") as f:
        args.__dict__.update(json.load(f))
    return args


class DualFusionASR:
    def __init__(self,
                 checkpoint_dir=DEFAULT_CHECKPOINT_DIR,  # folder with config.json + checkpoint-N/
                 select="last",               # "last" or "best" (from trainer_state.json)
                 decoding=DEFAULT_DECODING,   # "legacy", "plain" or "penalized"
                 style=DEFAULT_STYLE,         # "clean"/"formal", "verbatim", "auto" or "off"
                 sample_rate=16000,           # rate of the arrays you will pass (16000 or 24000)
                 ):
        if sample_rate not in (16000, 24000):
            raise ValueError("sample_rate must be 16000 or 24000")
        self.sample_rate = sample_rate

        _, device = init_gpu()
        model_args = load_model_args(checkpoint_dir)
        info = {"speech_encoder_id": SPEECH_ENCODER_ID, "language_model_id": LANGUAGE_MODEL_ID}
        model, _ = get_model(model_args, info, device)

        self.checkpoint = abspath(resolve_checkpoint(checkpoint_dir, select))
        load_trained_weights(model, self.checkpoint)
        model.eval()
        use_training_position_ids(model)

        trained_with_tags = getattr(model, "prompt_verbatim", False)
        if style not in ("auto", "clean", "verbatim", "formal", "off"):
            raise ValueError("style must be 'auto', 'clean', 'verbatim', 'formal' or 'off'")
        if style == "auto":  # unknown audio has no corpus -> the collator's default tag (clean)
            style = "clean" if trained_with_tags else "off"
        if style != "off" and not trained_with_tags:
            raise ValueError("this checkpoint was trained without style tags; use style='off'")

        self._engine = DualFusionTranscriber(model, model.language_tokenizer, device, decoding, None, style)

        print(f"DualFusionASR ready: {self.checkpoint} | decoding={decoding} | style={style}")

    def _to_model_rate(self, wave, sr):
        wave = np.asarray(wave, dtype=np.float32)
        if wave.ndim != 1:
            raise ValueError("expected mono 1-D arrays")
        if sr != MODEL_SR:
            wave = AF.resample(torch.from_numpy(wave), sr, MODEL_SR).numpy()
        return wave

    def transcribe(self, audio, batch_size=4, timestamps=True, language="hu", sample_rate=None):
        if language != "hu":
            warnings.warn(f"the model only transcribes Hungarian; language='{language}' is ignored")
        if timestamps:
            warnings.warn("the model does not produce word timestamps; 'words' will be empty")

        waves = [self._to_model_rate(w, sample_rate or self.sample_rate) for w in audio]

        # Flatten every file into <=30 s chunks and remember which file each chunk belongs to.
        chunks, owner = [], []
        for i, wave in enumerate(waves):
            for chunk in split_long_audio(wave):
                if len(chunk):
                    chunks.append(chunk)
                    owner.append(i)

        texts = [[] for _ in waves]
        hit_caps = [False for _ in waves]
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            outputs = self._engine.transcribe([{"dataset_name": None}] * len(batch), batch)
            for i, out in zip(owner[start:start + batch_size], outputs):
                if out["hit_cap"]:
                    hit_caps[i] = True
                    warnings.warn(f"input {i}: output hit the token cap and may be truncated")
                if out["hypothesis_raw"]:
                    texts[i].append(out["hypothesis_raw"])

        segments = [{"text": " ".join(t), "score": 0.0, "start": 0.0,
                     "end": len(w) / MODEL_SR, "words": [], "hit_cap": hc}
                    for t, w, hc in zip(texts, waves, hit_caps)]
        return {"segments": segments, "language": language}


# ------------------------------------------------------------------ scoring against a manifest
def load_references(manifest_path):
    """Read a JSON-lines (or JSON list) manifest and return a lookup: audio path -> reference.

    Each entry needs an audio path ("audio_filepath" or "audio_path") and a reference text
    ("reference_raw" as in fair_eval manifests, "text" as in NeMo manifests, or "reference").
    Relative audio paths are taken relative to the manifest's folder. If a full path does not
    match, a file is matched by its name alone, as long as that name is unique in the manifest."""
    base = dirname(abspath(manifest_path))
    with open(manifest_path, encoding="utf-8") as f:
        content = f.read().strip()
    entries = json.loads(content) if content.startswith("[") else \
        [json.loads(line) for line in content.splitlines() if line.strip()]

    by_path, by_name = {}, {}
    for entry in entries:
        audio = entry.get("audio_filepath") or entry.get("audio_path")
        reference = next((entry[k] for k in ("reference_raw", "text", "reference") if entry.get(k) is not None), None)
        if audio is None or reference is None:
            continue
        item = {"reference": reference, "duration": entry.get("duration")}
        by_path[os.path.normpath(os.path.join(base, os.path.expanduser(audio)))] = item
        by_name.setdefault(os.path.basename(audio), []).append(item)

    def lookup(audio_path):
        hit = by_path.get(os.path.normpath(abspath(os.path.expanduser(audio_path))))
        if hit is not None:
            return hit
        same_name = by_name.get(os.path.basename(audio_path), [])
        return same_name[0] if len(same_name) == 1 else None

    return lookup


def score_against_manifest(results, manifest_path, verbalize=True):
    """Add "reference" and per-file "wer" to every result found in the manifest and return the
    corpus-level metrics (same normalization and numbers as fair_eval), or None if nothing matched."""
    lookup = load_references(manifest_path)
    matched, records = [], []
    for row in results:
        ref = lookup(row["audio_path"])
        if ref is None:
            continue
        row["reference"] = ref["reference"]
        matched.append(row)
        records.append({"reference_raw": ref["reference"], "hypothesis_raw": row["text"],
                        "duration": row.get("duration") or ref["duration"] or 0.0,
                        "hit_cap": row.get("hit_cap", False)})

    missing = len(results) - len(matched)
    if missing:
        print(f"WARNING: {missing} of {len(results)} files have no entry in {manifest_path} and are not scored")
    if not matched:
        return None

    for row, (sub, dele, ins, n_ref) in zip(matched, fe.utterance_table(records, verbalize)["n_wer"]):
        row["wer"] = round(float(sub + dele + ins) / n_ref, 4) if n_ref else None
    return fe.score_records(records, verbalize)

def warn(message):
    """warnings.warn() shows nothing here: dual_fusion_model.py silences all warnings on import."""
    print(f"WARNING: {message}", file=sys.stderr, flush=True)


def list_audio(path):
    """One file, or every audio file under a folder (subfolders included), in sorted order."""
    from sample_asr_input import AUDIO_EXTENSIONS

    if os.path.isfile(path):
        return [path]
    found = []
    for root, _, names in os.walk(path):
        found += [os.path.join(root, n) for n in names if os.path.splitext(n)[1].lower() in AUDIO_EXTENSIONS]
    return sorted(found)


if __name__ == "__main__":
    import argparse
    import shutil
    import time
    from datetime import timedelta

    from tqdm import tqdm

    from sample_asr_input import load_audio_as_numpy

    p = argparse.ArgumentParser()
    p.add_argument("path", help="one audio file or a folder of audio files (subfolders included)")
    p.add_argument("--out", default=None, help=".jsonl file for the results (required with several GPUs)")
    p.add_argument("--manifest", default=None, help="optional .jsonl with reference texts; enables scoring")
    p.add_argument("--checkpoint_dir", default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--decoding", default=DEFAULT_DECODING, choices=fe.presets_for("dual_fusion"))
    p.add_argument("--style", default=DEFAULT_STYLE, choices=["auto", "clean", "verbatim", "formal", "off"])
    p.add_argument("--verbalize_numbers", default="on", choices=["on", "off"],
                   help="score with digits spelled out in Hungarian (on = training convention)")
    p.add_argument("--sample_rate", type=int, default=16000, choices=[16000, 24000])
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--n_samples", type=int, default=None, help="keep only N files of the folder (default: all)")
    p.add_argument("--random", action="store_true", help="with --n_samples: a random N files instead of the first N")
    p.add_argument("--seed", type=int, default=0, help="seed for --random (same files on every GPU and every rerun)")
    a = p.parse_args()

    rank, world, _ = fe.dist_info()  # (0, 1, 0) under plain python; set by torchrun otherwise

    # List the files first (fast, and before the slow model loading) and split the *paths* between
    # GPUs, so every GPU reads only its own audio, one batch at a time.
    path = os.path.expanduser(a.path)
    if not os.path.exists(path):
        p.error(f"{path} does not exist")
    all_paths = list_audio(path)
    if not all_paths:
        p.error(f"no audio files ({', '.join(sorted(__import__('sample_asr_input').AUDIO_EXTENSIONS))}) under {path}")
    if world > 1 and not a.out:
        p.error("--out is required when running on several GPUs")
    n_found = len(all_paths)
    if a.n_samples is not None:
        if a.n_samples < 1:
            p.error("--n_samples must be at least 1")
        if a.random:  # seeded, so every GPU picks the same files; kept in sorted order afterwards
            import random
            all_paths = sorted(random.Random(a.seed).sample(all_paths, min(a.n_samples, n_found)))
        else:
            all_paths = all_paths[:a.n_samples]
    my_paths = all_paths[rank::world]
    kept = f", keeping {len(all_paths)} ({'random, seed ' + str(a.seed) if a.random else 'first'})" \
        if a.n_samples is not None else ""
    print(f"[GPU {rank}] {n_found} audio files found{kept}, {len(my_paths)} for this GPU", file=sys.stderr, flush=True)

    shard_dir = f"{a.out}.shards"
    if world > 1:
        import torch.distributed as dist

        # CPU-only process group for two barriers; long timeout because GPUs can finish hours apart.
        dist.init_process_group("gloo", timeout=timedelta(hours=72))
        if rank == 0:  # leftovers of a crashed earlier run
            shutil.rmtree(shard_dir, ignore_errors=True)
            os.makedirs(shard_dir)
        dist.barrier()

    # Results are written as they are produced, so a crash does not lose finished files.
    write_to = os.path.join(shard_dir, f"rank{rank}.jsonl") if world > 1 else a.out
    out_file = open(write_to, "w", encoding="utf-8") if write_to else None
    results = []
    if my_paths:
        asr = DualFusionASR(a.checkpoint_dir, decoding=a.decoding, style=a.style, sample_rate=a.sample_rate)
        t0, audio_s, capped = time.time(), 0.0, 0
        # One bar per GPU (position=rank keeps them on separate lines); ETA and speed come from tqdm.
        bar = tqdm(total=len(my_paths), desc=f"GPU {rank}", unit="file", position=rank,
                   dynamic_ncols=True, smoothing=0.1, file=sys.stderr)
        for start in range(0, len(my_paths), a.batch_size):
            batch_paths = my_paths[start:start + a.batch_size]
            waves = [load_audio_as_numpy(f, sample_rate=a.sample_rate) for f in batch_paths]
            out = asr.transcribe(waves, batch_size=a.batch_size, timestamps=False)
            for f, seg in zip(batch_paths, out["segments"]):
                results.append({"audio_path": f, "text": seg["text"], "score": seg["score"],
                                "words": seg["words"], "language": out["language"],
                                "duration": round(seg["end"], 3), "hit_cap": seg.get("hit_cap", False)})
                audio_s += seg["end"]
                capped += bool(seg.get("hit_cap"))
                if out_file:
                    out_file.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
                    out_file.flush()
            bar.update(len(batch_paths))
            bar.set_postfix(audio=f"{audio_s / 3600:.2f}h", speed=f"x{audio_s / max(time.time() - t0, 1e-6):.1f}RT",
                            capped=capped)
        bar.close()
    if out_file:
        out_file.close()

    if world > 1:
        dist.barrier()  # every GPU has finished and closed its shard
        if rank == 0:
            by_path = {}
            for r in range(world):
                for row in fe._read_jsonl(os.path.join(shard_dir, f"rank{r}.jsonl")):
                    by_path[row["audio_path"]] = row
            missing = [f for f in all_paths if f not in by_path]
            if missing:
                raise RuntimeError(f"{len(missing)} files have no result after merging, e.g. {missing[:3]}")
            results = [by_path[f] for f in all_paths]
            shutil.rmtree(shard_dir)
        dist.destroy_process_group()
        if rank != 0:
            sys.exit(0)

    metrics = score_against_manifest(results, os.path.expanduser(a.manifest), a.verbalize_numbers == "on") \
        if a.manifest else None

    lines = [json.dumps(r, ensure_ascii=False) for r in results]
    if a.out:  # the full, ordered file (with "reference"/"wer" when scored)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {len(lines)} results to {a.out}")
    else:
        print("\n".join(lines))

    if metrics is not None:
        fe.print_metrics(f"scored against {a.manifest} (numbers verbalized: {a.verbalize_numbers})", metrics)
        if a.out:
            metrics_file = os.path.splitext(a.out)[0] + ".metrics.json"
            with open(metrics_file, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            print(f"wrote metrics to {metrics_file}")
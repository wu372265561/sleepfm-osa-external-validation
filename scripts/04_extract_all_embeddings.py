"""Extract frozen SleepFM base-encoder embeddings for every primary-cohort patient.

Fast equivalent of the official SetTransformerDataset + DataLoader loop:
for each patient, each converted HDF5 segment is read once, cut into 5-min
chunks exactly like the official indexer, and the frozen encoder is run per
modality in batches of 16 chunks. Outputs per-patient:
  embeddings/<pid>.h5  : tokens/{BAS,RESP,EKG,EMG} (N_chunks*60,128) float32
                         chunks/{BAS,RESP,EKG,EMG} (N_chunks,128) float32
                         chunk_file (strings), chunk_start_sample (int64)
  embeddings/<pid>.json: n_chunks, n_tokens, n_segments

Resumable: patients with a complete .h5 and .json are skipped.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
import os

REPO = Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve()
sys.path.insert(0, str(REPO / ".deps"))
sys.path.insert(0, str(REPO / "sleepfm"))

import h5py
import numpy as np
import pandas as pd
import torch
from loguru import logger

from models.models import SetTransformer
from utils import load_data

logger.remove()
ROOT = Path(__file__).resolve().parents[1]
HDF5 = ROOT / "hdf5"
EMB = ROOT / "embeddings"
EMB.mkdir(exist_ok=True)
SFREQ = 128
CHUNK_SAMPLES = 300 * SFREQ       # 38400 = 5 min
PATCH_SIZE = 640                  # 5 s at 128 Hz
TOKENS_PER_CHUNK = CHUNK_SAMPLES // PATCH_SIZE  # 60
BATCH = 16


def load_model(device):
    ckpt_dir = REPO / "sleepfm" / "checkpoints" / "model_base"
    config = json.loads((ckpt_dir / "config.json").read_text())
    config["num_workers"] = 0
    channel_groups = load_data(str(REPO / "sleepfm" / "configs" / "channel_groups.json"))
    model = SetTransformer(config["in_channels"], config["patch_size"], config["embed_dim"],
                           config["num_heads"], config["num_layers"],
                           pooling_head=config["pooling_head"], dropout=0.0)
    ckpt = torch.load(str(ckpt_dir / "best.pt"), map_location="cpu", weights_only=False)["state_dict"]
    if all(k.startswith("module.") for k in ckpt):
        ckpt = {k[len("module."):]: v for k, v in ckpt.items()}
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    assert not missing and not unexpected, (len(missing), len(unexpected))
    return model.to(device).eval(), config, channel_groups


def channel_order(hf, channel_groups, modality_types):
    """Return modality -> ordered list of HDF5 dataset names (alphabetic h5 keys)."""
    names = sorted(list(hf.keys()))
    out = {}
    for m in modality_types:
        out[m] = [n for n in names if n in set(channel_groups[m])]
    return out


def run_patient(pid, model, config, channel_groups, device):
    files = sorted(p for p in HDF5.joinpath(pid).glob("*.hdf5") if re.fullmatch(r"\d{3}\.hdf5", p.name))
    if not files:
        raise FileNotFoundError(f"no HDF5 files for {pid}")
    modality_types = config["modality_types"]
    # First inspect dataset names/channel counts across segments
    plan = []
    for fp in files:
        with h5py.File(fp, "r") as hf:
            order = channel_order(hf, channel_groups, modality_types)
            nmax = {m: len(order[m]) for m in modality_types}
            if any(v == 0 for v in nmax.values()):
                raise RuntimeError(f"missing modality in {fp}: {nmax}")
            n = int(hf[order[modality_types[0]][0]].shape[0])
            nc = n // CHUNK_SAMPLES
            plan.append((fp, order, nmax, nc))
    n_chunks = sum(p[3] for p in plan)
    if n_chunks == 0:
        raise RuntimeError(f"no full 5-min chunks for {pid}")

    toks = {m: [] for m in modality_types}
    chunks = {m: [] for m in modality_types}
    chunk_file, chunk_start = [], []

    with torch.inference_mode():
        for fp, order, nmax, nc in plan:
            with h5py.File(fp, "r") as hf:
                for m in modality_types:
                    names = order[m]
                    # (C, nc*38400) -> (C, nc, 38400) -> (nc, C, 38400), float16 view
                    arr = np.stack([hf[k][: nc * CHUNK_SAMPLES] for k in names], axis=0)
                    arr = arr.reshape(len(names), nc, CHUNK_SAMPLES).transpose(1, 0, 2)
                    for b0 in range(0, nc, BATCH):
                        x = torch.from_numpy(np.ascontiguousarray(arr[b0:b0 + BATCH])).to(device=device, dtype=torch.float32)
                        B, C, T = x.shape
                        mask = torch.zeros((B, C), dtype=torch.bool, device=device)
                        pooled, tokens = model(x, mask)
                        tokens = tokens.reshape(-1, tokens.shape[-1]).cpu().numpy().astype(np.float32)
                        toks[m].append(tokens)
                        chunks[m].append(pooled.cpu().numpy().astype(np.float32))
            for k in range(nc):
                chunk_file.append(fp.name)
                chunk_start.append(k * CHUNK_SAMPLES)
            # progress per file not printed (main prints per patient)

    toks = {m: np.concatenate(v, axis=0) for m, v in toks.items()}
    chunks = {m: np.concatenate(v, axis=0) for m, v in chunks.items()}
    for m in modality_types:
        if toks[m].shape != (n_chunks * TOKENS_PER_CHUNK, 128):
            raise RuntimeError(f"unexpected token shape {m} {toks[m].shape}")
        if not np.isfinite(toks[m]).all() or not np.isfinite(chunks[m]).all():
            raise RuntimeError(f"non-finite embedding {pid} {m}")
    out = EMB / f"{pid}.h5"
    tmp = EMB / f"_{pid}.tmp.h5"
    with h5py.File(tmp, "w") as f:
        gt = f.create_group("tokens"); gc = f.create_group("chunks")
        for m in modality_types:
            gt.create_dataset(m, data=toks[m])
            gc.create_dataset(m, data=chunks[m])
        f.create_dataset("chunk_file", data=np.array(chunk_file, dtype="S"))
        f.create_dataset("chunk_start_sample", data=np.asarray(chunk_start, dtype=np.int64))
        f.attrs["patient_id"] = pid
        f.attrs["n_chunks"] = n_chunks
        f.attrs["n_tokens"] = n_chunks * TOKENS_PER_CHUNK
        f.attrs["embed_dim"] = 128
        f.attrs["modalities"] = json.dumps(modality_types)
    tmp.replace(out)
    meta = {"patient_id": pid, "n_chunks": int(n_chunks), "n_tokens": int(n_chunks * TOKENS_PER_CHUNK),
            "n_segments": len(files), "token_shapes": {m: list(toks[m].shape) for m in modality_types},
            "chunk_shapes": {m: list(chunks[m].shape) for m in modality_types}, "finite": True}
    (EMB / f"{pid}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--patients", type=str, default="")
    ap.add_argument("--wait-conversion", action="store_true",
                    help="wait until all >=5-min EDF segments of a patient are converted")
    args = ap.parse_args()
    labels = pd.read_csv(ROOT / "data" / "labels_final.csv")
    pids = sorted(labels.loc[labels.include_primary, "patient_id"].astype(str).tolist())
    if args.patients:
        pids = [p for p in args.patients.split(",") if p in pids]
    if args.limit:
        pids = pids[: args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} | patients={len(pids)}", flush=True)
    model, config, channel_groups = load_model(device)
    print("model loaded", flush=True)
    needed = None
    if args.wait_conversion:
        inv = pd.read_csv(ROOT / "data" / "edf_inventory.csv")
        inv = inv[inv.read_ok & (inv.duration_s >= 300)]
        needed = {}
        for pid, g in inv.groupby("patient_id"):
            needed[str(pid)] = {f"{int(s):03d}.hdf5" for s in g.segment}
    t0 = time.time(); done = 0
    for i, pid in enumerate(pids, 1):
        hp = EMB / f"{pid}.h5"; mp = EMB / f"{pid}.json"
        if hp.exists() and mp.exists() and hp.stat().st_size > 10_000:
            done += 1; continue
        if needed is not None:
            pid_dir = HDF5 / pid
            while True:
                have = {p.name for p in pid_dir.glob("*.hdf5")} if pid_dir.exists() else set()
                if needed[pid] <= have:
                    break
                time.sleep(10)
        t1 = time.time()
        meta = run_patient(pid, model, config, channel_groups, device)
        done += 1
        print(f"  [{i}/{len(pids)}] {pid}: chunks={meta['n_chunks']} tokens={meta['n_tokens']} "
              f"({time.time()-t1:.2f}s; total {time.time()-t0:.0f}s)", flush=True)
    print(f"finished. done={done}/{len(pids)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

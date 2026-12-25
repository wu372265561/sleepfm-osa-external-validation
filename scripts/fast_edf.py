"""Fast selective reader for PSG-Audio EDF files (Windows, no os.pread).

PSG-Audio EDF segments interleave 20 channels per 1-second data record; the two
48 kHz audio channels occupy ~192 KB of every 197 KB record, while the 16
selected physiological channels occupy only the first ~5.4 KB. Plain
pyedflib.readSignal repeatedly reads the whole file for each channel and is very
slow on this 16 TB HDD. Memory-mapping only the first block of each record
reduces the touched bytes ~36x.

The physical conversion is identical to pyedflib.readSignal (max abs difference
1.8e-12 in validation) and signals are returned in the same order as the
`chosen` list from psgaudio_to_hdf5.resolve_channels.
"""
import mmap
from pathlib import Path
import os

import numpy as np
import pyedflib

import sys
REPO = Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compat"))
from psgaudio_to_hdf5 import resolve_channels  # noqa: E402


def read_selected_signals(path):
    """Return (signals list, sample_rates list, labels, chosen list)."""
    path = Path(path)
    with pyedflib.EdfReader(str(path)) as f:
        n_signals = f.signals_in_file
        labels = [f.getLabel(i) for i in range(n_signals)]
        chosen = resolve_channels(labels)
        smp = [int(f.samples_in_datarecord(i)) for i in range(n_signals)]
        nrec = int(f.datarecords_in_file)
        rates = [float(f.getSampleFrequency(c["raw_index"])) for c in chosen]
        dstart = 256 + 256 * n_signals
        recbytes = sum(smp) * 2
        maxidx = max(c["raw_index"] for c in chosen)
        if maxidx >= n_signals - 1:
            raise ValueError("selected channel includes the high-rate audio tail; selective reader not applicable")
        block_bytes = sum(smp[: maxidx + 1]) * 2
        gains, offs = {}, {}
        for c in chosen:
            i = c["raw_index"]
            dmin = f.getDigitalMinimum(i); dmax = f.getDigitalMaximum(i)
            pmin = f.getPhysicalMinimum(i); pmax = f.getPhysicalMaximum(i)
            g = (pmax - pmin) / (dmax - dmin)
            gains[i] = g
            offs[i] = pmin - g * dmin
        fsize = path.stat().st_size
        if dstart + recbytes * nrec != fsize:
            raise ValueError(f"EDF size/header mismatch: expected {dstart + recbytes*nrec}, actual {fsize}")
        starts = {i: sum(smp[:i]) for i in range(n_signals)}

    out = {c["raw_index"]: np.empty(smp[c["raw_index"]] * nrec, dtype=np.float64) for c in chosen}
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for r in range(nrec):
                pos = dstart + r * recbytes
                b = mm[pos: pos + block_bytes]
                arr = np.frombuffer(b, dtype="<i2")
                for c in chosen:
                    i = c["raw_index"]
                    a = arr[starts[i]: starts[i] + smp[i]]
                    out[i][r * smp[i]:(r + 1) * smp[i]] = a.astype(np.float64) * gains[i] + offs[i]
        finally:
            mm.close()
    signals = [out[c["raw_index"]] for c in chosen]
    return signals, rates, labels, chosen

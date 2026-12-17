# DoseZip

GPU compression for synchrotron and X-ray detector data. [中文说明](README.zh-CN.md)

- **Integrating detectors (CT cameras): lossy, with a cost you can state in advance.** Every pixel is quantized with a step of *k* times its own noise
  level. That costs a fixed share of the dose, the same in every pixel: 7.7 % at *k* = 1, 2 % at *k* = 0.5. Reproducible dither makes the error
  unbiased and independent of the signal, so it does not build up over the projections of a scan.
- **Photon-counting detectors: lossless**, with entropy-coding tables made for photon statistics. The method is chosen from a 1 % sample.

Everything runs on one NVIDIA GPU (CUDA kernels called from Python through CuPy). A NumPy version of every step defines the stream format;
the tests check that the kernels write exactly the same bytes.

> Research code from an ongoing project; the paper is not published yet. Comments are welcome: please open an issue.

## Install

```bash
pip install .            # CPU reference only (NumPy); slow, for checking and small data
pip install ".[gpu]"     # plus CuPy for CUDA 12
```

Python 3.9 or newer. Tested with CuPy 13 on an RTX 5090 and an A100.

## Use

```python
import dosezip as dz

# CT: stacks are uint16 arrays (frames, rows, columns)
noise = dz.calibrate(flats, darks)                  # gain, pedestal and read noise from the flat and dark frames
blob  = dz.compress(projections, noise, k=1.0)      # method='fast' | 'balanced' | 'smallest' (default)
x     = dz.decompress(blob)                         # float32

dz.dose_loss(1.0)                                   # 0.077
dz.k_for_dose_loss(0.02)                            # 0.49

# photon counting: bit-exact; detector gaps are marked 65535
blob = dz.compress_lossless(counts)
assert (dz.decompress(blob) == counts).all()
```

```bash
dosezip compress scan.npy scan.dz --flats flats.npy --darks darks.npy -k 1
dosezip compress counts.npy counts.dz --lossless
dosezip decompress scan.dz restored.npy
dosezip info scan.dz
python examples/quickstart.py          # synthetic demo, runs without a GPU
```

## How it works

```
CT        x ── quantize (step k·sigma, dither) ── predict ── residuals ── entropy coder ── stream
                                                  │ prev:   3 pixels of the previous frame              │ bitpack
                                                  │ interp: 5 passes, fitted weights, 2 frames back     │ rANS
counting  x ── gaps to zero ── [ sort pixels by rate | subtract an offset ] ── entropy coder ── stream
```

| method | predictor | coder | use it for |
|---|---|---|---|
| `fast` | prev | bitpack | speed |
| `balanced` | prev | rANS | in between |
| `smallest` | interp | rANS | size |

All three reconstruct exactly the same values, because quantization is the same and everything after it is lossless.

**Error.** For a pixel with noise `sigma`, `|x' - x| <= k sigma / 2 + g k² / 12`; the error is uniform with variance `k² sigma² / 12`. Quantizing therefore
costs the dose share `(k²/12) / (1 + k²/12)`.

## Results

**Size, CT, lossy.** Bits per pixel (raw: 16) at the same dose loss of 7.7 %, on two public full-frame scans, 128 projections of 2160 x 2560 each.
The other compressors' error bounds were set so that they cost the same dose.

| scan | `smallest` | `balanced` | `fast` | cuSZ-Hi | PFPL | cuSZp | lsCOMP |
|---|---|---|---|---|---|---|---|
| sandstone ([Zenodo 4912435](https://zenodo.org/records/4912435)) | **2.67** | 3.35 | 3.89 | 3.19 | 3.92 | 4.27 | 8.00 |
| BAMline ([Zenodo 17234620](https://zenodo.org/records/17234620)) | **2.47** | 2.78 | 3.40 | 3.37 | 3.85 | 4.53 | 8.26 |

`smallest` is 16 % and 27 % smaller than cuSZ-Hi, the strongest competitor. `balanced` and `fast` are *larger* than cuSZ-Hi on sandstone.

**Size, photon counting, lossless.** Smaller than lsCOMP on all 12 stacks tested (EIGER2, JUNGFRAU, PILATUS and XPCS data, and four small crops
from CXIDB): by 10 % to 90 %. The automatic choice was at most 1.4 % larger than the best method. On three of the four CXIDB crops, the CPU mode of MANS is smaller than DoseZip.

**Speed.** GB/s of uncompressed data, GPU memory to GPU memory, compress / decompress. The RTX 5090 column is `python benchmarks/throughput.py`
(synthetic data, full frames); the A100 column is the BAMline scan.

| method | RTX 5090 | A100 (PCIe, 40 GB) |
|---|---|---|
| `fast` | 279 / 309 | 174 / 200 |
| `balanced` | 216 / 247 | 122 / 160 |
| `smallest` | 171 / 96 | 86 / 51 |

Photon counting runs at 130 to 260 GB/s on the RTX 5090 for most methods. lsCOMP, which has no entropy coder, is 2 to 3 times faster there. Reading from and
writing to host memory over PCIe lowers all of these numbers to 35 to 47 GB/s per GPU.

The scripts that ran the other compressors are not in this repository.

## Known limits

- **Input is uint16 only.** Detectors that count beyond 65535 need a separate exception list, which this package does not have yet.
- **Pixels below the noise floor.** Values darker than `p - r/g`, where the modelled variance would be negative, are all restored to the same value, so the error
  bound does not hold for them. None of the pixels in our seven test scans was that dark, but data with unexposed regions has such pixels.
- **The dose statement is as good as the calibration.** For the BAMline scan, which comes without dark frames, the measured dose loss was 8.7 % where the model says 7.7 %.
- **`smallest` can lose to `balanced`** when sharp edges move a few pixels per frame: its weights are a least-squares fit, and a few large errors dominate it.
- **Thin frames are slow to decompress.** With 30 rows or fewer, decompression on the A100 drops below 50 GB/s (`smallest`: below 5), because frames are decoded one after another.
- **High photon counts.** The Poisson tables are fixed and end at a mean of 27 photons per pixel. Brighter data falls back to the plain methods, which leaves some size on the table.
- Streams are checked for consistent sizes, not hardened against malicious input. There is no HDF5 filter and no AMD version yet.

## Reading the code

Start with the NumPy version; it is short and it is the definition.

| | |
|---|---|
| `dosezip/noise.py` | noise model, calibration, dose formulas, quantization table |
| `dosezip/cpu/` | reference: `predict.py` (quantization and both predictors), `rans.py`, `bitpack.py`, `counts.py` (photon counting) |
| `dosezip/gpu/` | the same functions on the GPU; CUDA code in `kernels/*.cu`; `select.py` chooses the lossless method |
| `dosezip/codec.py` | the pipelines and the file layout |
| `docs/format.md` | stream format, byte by byte |
| `tests/` | `python -m pytest` — error bound, bias and variance, calibration, round trips, GPU bytes = NumPy bytes (GPU tests are skipped without a GPU) |
| `benchmarks/throughput.py` | size and speed of every method, on synthetic data or your own `.npy` stacks |

## Licence

Not decided yet. Until then, all rights reserved.

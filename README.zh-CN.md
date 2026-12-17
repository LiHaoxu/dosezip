# DoseZip

同步辐射和 X 射线探测器数据的 GPU 压缩器。[English](README.md)

- **积分型探测器（CT 相机）：有损，但代价事先就能算清。** 每个像素的量化步长是它自身噪声的 *k* 倍，因此每个像素损失的剂量比例都一样：*k* = 1 时 7.7 %，*k* = 0.5 时 2 %。
  量化时加入可复现的抖动，误差没有系统偏差，也与信号无关，不会在一次扫描的各个投影之间累积。
- **光子计数型探测器：无损。** 熵编码的码表按光子统计规律制作，用哪种方法由 1 % 的抽样自动决定。

全部在一块 NVIDIA GPU 上运行（CUDA 内核，通过 CuPy 从 Python 调用）。每一步都有对应的 NumPy 版本，码流格式以它为准；测试会核对 GPU 写出的字节与它完全相同。

> 这是进行中项目的研究代码，论文尚未发表。欢迎提 issue 指出问题。

## 安装

```bash
pip install .            # 只有 CPU 参考实现（NumPy），速度慢，用于核对和小数据
pip install ".[gpu]"     # 另装 CUDA 12 版 CuPy
```

需要 Python 3.9 以上。在 RTX 5090 和 A100 上用 CuPy 13 测试过。

## 使用

```python
import dosezip as dz

# CT：输入是 uint16 数组（帧，行，列）
noise = dz.calibrate(flats, darks)                  # 由亮场和暗场得到增益、基底和读出噪声
blob  = dz.compress(projections, noise, k=1.0)      # method='fast' | 'balanced' | 'smallest'（默认）
x     = dz.decompress(blob)                         # float32

dz.dose_loss(1.0)                                   # 0.077
dz.k_for_dose_loss(0.02)                            # 0.49

# 光子计数：逐位无损；探测器缝隙的像素值为 65535
blob = dz.compress_lossless(counts)
assert (dz.decompress(blob) == counts).all()
```

```bash
dosezip compress scan.npy scan.dz --flats flats.npy --darks darks.npy -k 1
dosezip compress counts.npy counts.dz --lossless
dosezip decompress scan.dz restored.npy
dosezip info scan.dz
python examples/quickstart.py          # 合成数据演示，没有 GPU 也能跑
```

## 原理

```
CT        x ── 量化（步长 k·sigma，加抖动）── 预测 ── 残差 ── 熵编码 ── 码流
                                            │ prev：  上一帧的 3 个像素            │ bitpack（位平面打包）
                                            │ interp：5 遍插值，权重现场拟合       │ rANS
光子计数  x ── 缝隙置零 ── [ 按计数率给像素排序 | 减去偏置 ] ── 熵编码 ── 码流
```

| 方法 | 预测 | 熵编码 | 适合 |
|---|---|---|---|
| `fast` | prev | bitpack | 要速度 |
| `balanced` | prev | rANS | 折中 |
| `smallest` | interp | rANS | 要体积小 |

三种方法还原出的数值完全相同：量化是同一套，之后的步骤都无损。

**误差。** 噪声为 `sigma` 的像素满足 `|x' - x| <= k sigma / 2 + g k² / 12`，误差均匀分布，方差 `k² sigma² / 12`，所以量化损失的剂量比例是 `(k²/12) / (1 + k²/12)`。

## 结果

**CT，有损，体积。** 剂量损失同为 7.7 % 时每像素的比特数（原始数据 16），两套公开的整幅扫描，各取 128 张 2160 x 2560 的投影。其他压缩器的误差界都调到损失同样多的剂量。

| 数据 | `smallest` | `balanced` | `fast` | cuSZ-Hi | PFPL | cuSZp | lsCOMP |
|---|---|---|---|---|---|---|---|
| 砂岩（[Zenodo 4912435](https://zenodo.org/records/4912435)） | **2.67** | 3.35 | 3.89 | 3.19 | 3.92 | 4.27 | 8.00 |
| BAMline（[Zenodo 17234620](https://zenodo.org/records/17234620)） | **2.47** | 2.78 | 3.40 | 3.37 | 3.85 | 4.53 | 8.26 |

`smallest` 比最强的对手 cuSZ-Hi 小 16 % 和 27 %。砂岩上 `balanced` 和 `fast` 比 cuSZ-Hi **大**。

**光子计数，无损，体积。** 测过的 12 套数据（EIGER2、JUNGFRAU、PILATUS、XPCS，以及 4 个 CXIDB 小切块）全部比 lsCOMP 小，小 10 % 到 90 %。自动选择的结果最多比最优方法大 1.4 %。
4 个 CXIDB 切块中，有 3 个是 MANS 的 CPU 模式比 DoseZip 更小。

**速度。** 按未压缩数据计的 GB/s，从显存到显存，压缩 / 解压。RTX 5090 一列来自 `python benchmarks/throughput.py`（合成数据，整幅帧），A100 一列是 BAMline 数据。

| 方法 | RTX 5090 | A100（PCIe，40 GB） |
|---|---|---|
| `fast` | 279 / 309 | 174 / 200 |
| `balanced` | 216 / 247 | 122 / 160 |
| `smallest` | 171 / 96 | 86 / 51 |

光子计数的多数方法在 RTX 5090 上压缩 130 到 260 GB/s。lsCOMP 没有熵编码，在这类数据上快 2 到 3 倍。如果算上经 PCIe 进出主机内存，单卡都降到 35 到 47 GB/s。

运行其他压缩器的脚本不在这个仓库里。

## 已知限制

- **只接受 uint16 输入。** 计数超过 65535 的探测器需要另存例外表，这个包还没有实现。
- **低于噪声底的像素。** 比 `p - r/g` 还暗的值（模型方差为负）会还原成同一个值，误差界对它们不成立。我们的 7 套测试数据里没有这么暗的像素，但有未曝光区域的数据会有。
- **剂量的说法取决于标定。** BAMline 数据没有暗场，实测剂量损失 8.7 %，模型给出的是 7.7 %。
- **`smallest` 有时不如 `balanced`。** 锐利边缘每帧移动几个像素时会这样：它的权重是最小二乘拟合，会被少数大误差主导。
- **行数很少的帧解压慢。** 30 行以下时，A100 上解压低于 50 GB/s（`smallest` 低于 5），因为各帧只能依次解码。
- **计数很高的数据。** 泊松码表是固定的，最大只到平均每像素 27 个光子。更亮的数据只能用普通方法，体积还有压缩余地。
- 解码时只检查各段大小是否一致，没有针对恶意构造的文件加固。还没有 HDF5 滤镜和 AMD 版本。

## 怎么读代码

建议先读 NumPy 版本，它短，而且就是格式的定义。

| | |
|---|---|
| `dosezip/noise.py` | 噪声模型、标定、剂量公式、量化表 |
| `dosezip/cpu/` | 参考实现：`predict.py`（量化和两种预测）、`rans.py`、`bitpack.py`、`counts.py`（光子计数） |
| `dosezip/gpu/` | 同名函数的 GPU 版；CUDA 代码在 `kernels/*.cu`；`select.py` 负责选无损方法 |
| `dosezip/codec.py` | 完整流程和文件布局 |
| `docs/format.md` | 码流格式，逐字节说明（英文） |
| `tests/` | `python -m pytest`：误差界、偏差与方差、标定、往返、GPU 与 NumPy 字节一致（没有 GPU 时自动跳过 GPU 部分） |
| `benchmarks/throughput.py` | 各方法的体积和速度，用合成数据或你自己的 `.npy` |

## 许可

尚未确定。在此之前保留所有权利。

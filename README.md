# Octit: Simultaneous Multi-Path Computation via Spatial Wavefront Propagation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25528501.svg)](https://doi.org/10.5281/zenodo.25528501)

This repository contains the reference Python simulation scripts and ground-truth datasets for the preprint:

> **Octit: Simultaneous Multi-Path Computation via Spatial Wavefront Propagation (v2)**  
> Junhyung Lee (2026)  
> Preprint (Zenodo): https://doi.org/10.5281/zenodo.25528501

---

## Scope & Overview

**What this repository is — and is not:**
* **Not a speed benchmark:** This project does *not* claim to beat optimized C/C++, SIMD, or GPU numerical libraries in raw execution speed.
* **What it demonstrates:** It algorithmically verifies **wavefront-driven synchronous computation** — using spatial propagation on a discrete lattice to evaluate multiple combinatorial branches simultaneously within a fixed three-step causal depth (`t = 3`), without sequential conditional traversal.

By extending the local `β`-field modulation of the Causal Recording (CR) equation into a cumulative update rule applied strictly at the advancing causal horizon (`H(φ) = 1`):

```text
A(r_k) = A(r_{k-1}) · β(r_k),   with A(r_0) = A
```

all assigned non-interfering pathways advance together by one lattice cell per step and complete synchronously at `t = 3` with zero error (`max_abs_error = 0`).

---

---

## Visual Overview

### 1. Baseline 8-Way Octit (Fig. 2)
Scalar input (`A = 1`) propagates along eight non-interfering paths (`AAA`–`BBB`), resolving simultaneously at `t = 3` in `0.0812 ms` with zero error.

![Baseline 8-way Octit verification](figures/fig2_octit_8way.png)

### 2. Dense Multi-Octit Scaling, n = 8 (Fig. 3)
32 tiled Octit units (256 simultaneous paths on a `66 × 66` lattice) completing synchronously at `t = 3` in `0.107 ms`.

![Dense multi-Octit wavefront n=8](figures/fig3_multi_octit_n8.png)

### 3. 3D 26-Directional Extension (Fig. 4)
Generalizing from 2D (8 paths) to a 3D cubic lattice (`11 × 11 × 11`, 26 paths) completes at `t = 3` in `0.094 ms` with exact analytical agreement.

![3D 26-directional wavefront verification](figures/fig4_3d_26dir.png)



## Repository Structure (`code/`)

| File | Paper Section / Figure | Description |
| :--- | :--- | :--- |
| `Causal_Recording.py` | Sec. 2 (Fig. 1) | Baseline Causal Recording (CR) propagation and `β`-field modulation simulation |
| `Product_problem_45deg.py` | Helper / Generator | Generates 45° directional operator paths and ground-truth CSV files |
| `01_octit_vector_1d.py` | Sec. 4 (Fig. 2, Fig. S1) | Baseline 8-way Octit scalar verification (`A = 1` by default; change `A` to `4` for Fig. S1) |
| `02_octit_matrix_3x3.py` | Sec. 5 (Fig. S2a, Table S1a) | 2D matrix payload (`3 × 3`, 72 evaluated states) |
| `02_octit_tensor_3x3x3.py` | Sec. 5 (Fig. S2b, Table S1b) | 3D tensor payload (`3 × 3 × 3`, 216 evaluated states) |
| `02_octit_tensor_10x15x18.py` | Sec. 5 (Fig. S2c, Table S1c) | Large 3D tensor payload (`10 × 15 × 18`, 21,600 evaluated states) |
| `03_multi_octit_n8.py` | Sec. 6 (Fig. 3) | Dense multi-Octit tiling for `n = 8` (32 units, 256 paths, `66 × 66` lattice) |
| `03_multi_octit_n14.py` | Sec. 6 (Fig. S3) | Large-scale multi-Octit tiling for `n = 14` (2,048 units, 16,384 paths, `495 × 506` lattice) |
| `04_octit_3d_26dir.py` | Sec. 7 (Fig. 4) | 3D 26-directional cubic lattice extension (`11 × 11 × 11`, self-contained in memory with fixed seed `2026`) |
| `ground_truth_2_pow_3.csv` | Sec. 4–5 | Analytical reference data for single-unit `2^3 = 8` paths |
| `ground_truth_2_pow_8.csv` | Sec. 6 | Analytical reference data for `n = 8` (256 paths) |
| `ground_truth_2_pow_14.csv` | Sec. 6 | Analytical reference data for `n = 14` (16,384 paths) |

---

## How to Run

Run the scripts from inside the `code/` directory so relative paths to the CSV files resolve cleanly:

```bash
git clone [https://github.com/junhyunglee73/Octit.git](https://github.com/junhyunglee73/Octit.git)
cd Octit/code

# 1. Baseline CR propagation
python Causal_Recording.py

# 2. Single-unit scalar Octit (edit A = 1 or A = 4 inside the file)
python 01_octit_vector_1d.py

# 3. Multi-dimensional payloads
python 02_octit_matrix_3x3.py
python 02_octit_tensor_3x3x3.py
python 02_octit_tensor_10x15x18.py

# 4. Multi-Octit 2^n scaling & 3D 26-directional extension
python 03_multi_octit_n8.py
python 03_multi_octit_n14.py
python 04_octit_3d_26dir.py
```

*Requires Python 3 with standard scientific libraries (such as `numpy` and `matplotlib`; please check the imports at the top of each script if additional packages are needed).*

---

## Summary of Verified Results (v2)

All timings below measure strictly the pure three-step CPU propagation loop (`t = 3`) relative to the 2D scalar baseline (`A = 1`, `0.0812 ms`). Actual absolute wall-clock times depend on the local CPU and Python environment.

| Configuration | Units | Paths | Lattice Size (Cells) | Evaluated States | Steps (`t`) | Time (ms) | vs. Baseline | µs / path | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2D Scalar (`A = 1`, baseline) | 1 | 8 | 11 × 11 (121) | 8 | 3 | 0.0812 | 1.00× | 10.15 | 0 |
| 2D Scalar (`A = 4`) | 1 | 8 | 11 × 11 (121) | 8 | 3 | 0.0809 | 1.00× | 10.11 | 0 |
| 2D Matrix (`3 × 3`) | 1 | 8 | 11 × 11 (121) | 72 | 3 | 0.116 | 1.43× | 14.50 | 0 |
| 3D Tensor (`3 × 3 × 3`) | 1 | 8 | 11 × 11 (121) | 216 | 3 | 0.109 | 1.34× | 13.63 | 0 |
| 3D Tensor (`10 × 15 × 18`) | 1 | 8 | 11 × 11 (121) | 21,600 | 3 | 0.450 | 5.54× | 56.25 | 0 |
| Multi-Octit (`n = 8`) | 32 | 256 | 66 × 66 (4,356) | 256 | 3 | 0.107 | 1.32× | 0.418 | 0 |
| Multi-Octit (`n = 14`) | 2,048 | 16,384 | 495 × 506 (250,470) | 16,384 | 3 | 1.937 | 23.85× | 0.118 | 0 |
| 3D 26-Directional | 1 | 26 | 11 × 11 × 11 (1,331) | 26 | 3 | 0.094 | 1.16× | 3.62 | 0 |

*(Full four-decimal payload runtimes and Frobenius norms are reported in Table S1 of the Supporting Information.)*

---

## Key Takeaway

* **Fixed execution depth:** Expanding simultaneous pathways 32-fold (`n = 8`, 256 paths), 2,048-fold (`n = 14`, 16,384 paths), or into three dimensions (26 directions, 11× lattice volume) keeps the propagation depth fixed at `t = 3` with strongly constrained runtime growth relative to the number of concurrent paths.
* **Payload generality:** The same lattice topology and three-step propagation handle 1D scalars, 2D matrices, and 3D tensors without structural modification.
* **Scope:** This repository serves as a reproducible algorithmic proof-of-concept for real-space propagation as a mechanism for simultaneous computation.

---

## Citation

If you use or inspect this code, please cite the Octit preprint (v2):

```bibtex
@misc{lee2026octit_v2,
  author       = {Lee, Junhyung},
  title        = {Octit: Simultaneous Multi-Path Computation via Spatial Wavefront Propagation},
  year         = {2026},
  version      = {v2},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25528501},
  url          = {[https://doi.org/10.5281/zenodo.25528501](https://doi.org/10.5281/zenodo.25528501)}
}
```

Foundational Causal Recording (CR) formulation:
* J. Lee, *A physically grounded discrete causal recording formalism based on spatiotemporal isolation for surface propagation pattern reconstruction*, ChemRxiv 2026, https://doi.org/10.26434/chemrxiv.10001715/v3

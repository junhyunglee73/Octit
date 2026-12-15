# Octit: Simultaneous $2^n$-Path Evaluation of Single-State Tensor Inputs via Wavefront Propagation

https://doi.org/10.5281/zenodo.25248542

Octit is a deterministic, branch-free computational architecture derived from the discrete Causal Recording (CR) framework. By extending local $\beta$-field modulation into a cumulative wavefront update rule, Octit propagates single-state information payloads across eight non-interfering radial lattice trajectories ($0^\circ$ – $315^\circ$ at $45^\circ$ intervals) to resolve all $2^3 = 8$ three-step operator combinations in a single pass:

$$A(r_k) = A(r_{k-1}) \cdot \beta(r_k), \quad A(r_0) = A$$

> **Note on Terminology:** In the 1D baseline script, `Vector Wavefront` denotes the 8-directional output array produced by the directional wavefront propagation of a single-state input ($A$).

---

## Repository Structure

* `01_octit_vector_1d.py` — Baseline eight-way combinatorial verification ($2^3 = 8$ paths) using single-state constant inputs ($A = 1$ and $A = 4$), reproducing **Figure 2** and **Figure S1**.
* `02_octit_matrix_2d.py` — Simultaneous combinatorial transformation of a 2D matrix payload ($3 \times 3$, 72 evaluated states), reproducing **Figure 3(a)**.
* `03_octit_tensor_3d.py` — Simultaneous combinatorial transformation of a standard 3D tensor payload ($3 \times 3 \times 3$, 216 evaluated states), reproducing **Figure 3(b)**.
* `03_octit_tensor_3d_2700elements.py` — High-volume scaling benchmark using a $10 \times 15 \times 18$ 3D tensor payload (2,700 elements per path; 21,600 total evaluated states), reproducing **Figure 3(c)**.
* `Cartesian Product-based State Space Generation...` — Reference implementation comparing conventional Cartesian product-based combinatorial state space generation.

---

## Benchmark Summary

All benchmarks were executed on standard classical computing hardware across a three-step propagation pass ($t = 3$) using binary modulation operators ($\beta \in \{2, 3\}$):

| Benchmark Case | Script | Payload Shape | Evaluated States ($\times 8$ Paths) | Execution Time (ms) | Relative Scaling (Data vs. Time) | Max Abs. Error |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1D Baseline** | `01_octit_vector_1d.py` | $1$ | $8$ ($1\times$) | ~0.1800 | $1\times$ data / $1\times$ time | `0` |
| **2D Matrix** | `02_octit_matrix_2d.py` | $3 \times 3$ | $72$ ($9\times$) | 0.2396 | $9\times$ data / $1.33\times$ time | `0` |
| **Standard 3D Tensor** | `03_octit_tensor_3d.py` | $3 \times 3 \times 3$ | $216$ ($27\times$) | 0.2691 | $27\times$ data / $1.50\times$ time | `0` |
| **Large 3D Tensor** | `03_octit_tensor_3d_2700elements.py` | $10 \times 15 \times 18$ | $21,600$ ($2,700\times$) | 1.5249 | $2,700\times$ data / $8.47\times$ time | `0` |

---

## Requirements & Usage

### Dependencies
* Python 3.8+
* `numpy`
* `matplotlib` (for wavefront visualization plots)

```bash
pip install numpy matplotlib
```

### Running the Benchmarks
```bash
python 01_octit_vector_1d.py
python 02_octit_matrix_2d.py
python 03_octit_tensor_3d.py
python 03_octit_tensor_3d_2700elements.py
```

---


## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

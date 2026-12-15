# Octit: Simultaneous $2^n$-Path Evaluation of Single-State Tensor Inputs via Wavefront Propagation

https://doi.org/10.5281/zenodo.25248542

Octit is a lightweight, branch-free tensor computation architecture (~220 lines of pure NumPy/Python) that evaluates all $2^n$ combinatorial transformations of a multi-dimensional state tensor simultaneously in a single deterministic wavefront pass. Instead of iterating through conditional branches (if/else), spawning recursive search trees, or relying on probabilistic collapse, Octit injects a single tensor payload $A$ into the origin of a discrete 3D lattice and propagates it across 8 non-interfering octants in a fixed number of steps.

$$A(r_k) = A(r_{k-1}) \cdot \beta(r_k), \quad A(r_0) = A$$

> **Note on Terminology:** In the 1D baseline script, `Vector Wavefront` denotes the 8-directional output array produced by the directional wavefront propagation of a single-state input ($A$).

---

## Why Octit? (The Core Intuition)
In conventional combinatorial evaluation, increasing the number of transformation paths or scaling the internal payload size forces the execution engine to manage deeper loops, branch predictions, and memory reallocations.
Octit decouples combinatorial path traversal from payload size:
* Fixed Operation Count ($8 \text{ directions} \times 3 \text{ steps} = 24 \text{ updates}$):
Whether your input tensor payload $A$ contains 1 scalar or hundreds of millions of elements, the high-level lattice propagation schedule remains strictly invariant at 24 deterministic updates.
* Zero Control Overhead:
Every octant path executes the exact same vectorized tensor operation along an isolated spatial trajectory. There are no conditional branches, no path collisions, and no dynamic scheduling bottlenecks.
* Exact Deterministic Equivalence (Zero Error):
Validated against sequential ground-truth combinatorial evaluation across 21,600 states ($10 \times 15 \times 18$ 3D tensors $\times 8$ paths), Octit achieves 0.00 numerical discrepancy (down to floating-point machine precision).

## How It Works in 30 Seconds

Octit maps a $2^3 = 8$ combinatorial transformation space onto the 8 geometric octants of a discrete 3D grid:

```text
             (-,+,+)       (+,+,+)
                \             /
   (-,-,+) ------ [ Origin ] ------ (+,-,+)
                  /   (A)   \
   (-,-,-) ------/           \------ (+,-,-)
                /             \
             (-,+,-)       (+,+,-)
```

1. **Single Injection:** The input tensor $A$ is injected once at the origin $(0,0,0)$.
2. **Directional Operator Mapping:** Each of the 8 octants applies a unique combination of transformation operators $(\pm x, \pm y, \pm z)$ governed by a discrete causal horizon $H(\phi)$ and structural boundary mask $\beta(r)$.
3. **Simultaneous Readout:** After 3 propagation steps across the 8 octants (24 total grid updates, invariant to the number of elements in $A$), all 8 transformed states reside simultaneously at the terminal boundary coordinates—ready for immediate readout without interference.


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
Cartesian Product-based State Space Generation.py
```

---


## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

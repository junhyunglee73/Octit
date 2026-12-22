import csv
import time
import numpy as np
import matplotlib.pyplot as plt

# ========================================
# 1. System Configuration & Geometry (Single 11x11 Octit)
# ========================================
HEIGHT, WIDTH = 11, 11  # Optimal grid size for 3-step (r=1, 2, 3) 8-directional evaluation
dt = 1
T_steps = 3             # Simultaneous evaluation of all 8 combinations in 3 causal steps

cy, cx = HEIGHT // 2, WIDTH // 2
y, x = np.ogrid[:HEIGHT, :WIDTH]
# Chebyshev distance ensuring uniform 1-cell propagation per step across both cardinal and diagonal axes
dist_map = np.maximum(np.abs(x - cx), np.abs(y - cy)).astype(float)

# ========================================
# 2. Spatial Structural Field (beta) & Pre-configured Wavefront Topology
# ========================================
CSV_FILENAME = "ground_truth_2_pow_3.csv"

with open(CSV_FILENAME, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Precompute 8-directional unit vectors once prior to execution
angles_deg = [float(row["angle_deg"]) for row in rows]
angles_rad = np.deg2rad(angles_deg)
dx_arr = np.round(np.cos(angles_rad)).astype(int)
dy_arr = np.round(np.sin(angles_rad)).astype(int)

# Initialize scalar spatial field with identity (1.0) background and map 8-directional operators from CSV
beta_field = np.ones((HEIGHT, WIDTH), dtype=float)
for idx, row in enumerate(rows):
    dx, dy = dx_arr[idx], dy_arr[idx]
    for r in range(1, T_steps + 1):
        val_str = str(row[f"step_{r}"]).strip()
        op_val = float(val_str[1:]) if val_str.startswith(("*", "+", "-", "/")) else float(val_str)
        beta_field[cy + dy * r, cx + dx * r] = op_val

# Pre-configure previous (r - 1) and current (r) wavefront coordinates for each step
# At r = 1, all 8 directions launch simultaneously from the origin (cy, cx)
step_coords = []
for r in range(1, T_steps + 1):
    prev_y = cy + dy_arr * (r - 1)
    prev_x = cx + dx_arr * (r - 1)
    curr_y = cy + dy_arr * r
    curr_x = cx + dx_arr * r
    step_coords.append((prev_y, prev_x, curr_y, curr_x))

# Input payload: 3D tensor (3x3x3 = 27 elements -> 216 total elements across 8 paths)
input_tensor = np.array([
    [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0]
    ],
    [
        [10.0, 20.0, 30.0],
        [12.0, 22.0, 32.0],
        [11.0, 21.0, 31.0]
    ],
    [
        [13.0, 23.0, 33.0],
        [14.0, 24.0, 34.0],
        [15.0, 25.0, 35.0]
    ]
], dtype=float)

# Optional: Uncomment below to test the large 3D tensor (10x15x18 = 2,700 elements -> 21,600 total elements)
# input_tensor = np.arange(1, 2701, dtype=float).reshape(10, 15, 18)

payload_shape = input_tensor.shape
payload_size = input_tensor.size
total_elements = 8 * payload_size
extra_axes = (None,) * input_tensor.ndim

# Initialize N-D spatial-tensor field and inject input_tensor at the origin
A_field = np.zeros((HEIGHT, WIDTH) + payload_shape, dtype=float)
A_field[cy, cx] = input_tensor

# ========================================
# 3. Physical Parameters & Causal Kernel
# ========================================
stiffness_k = 0.5
mass_m = 50.0
damping_c = 0.0
V_record = 1.0
gamma = damping_c / (2 * mass_m)
w_squared = (stiffness_k / mass_m) - gamma**2
natural_freq = np.sqrt(w_squared) if w_squared > 0 else 0.0

def H_time(tau):
    return (tau >= 0).astype(float)

def hookean_state_operator(tau):
    return np.cos(natural_freq * tau)

def causal_record_kernel(t_current, r_dist):
    tau = t_current - (r_dist / V_record)
    return np.exp(-gamma * tau) * hookean_state_operator(tau) * H_time(tau)

# ========================================
# 4. Causal Wavefront Propagation (Pure Execution Timing)
# ========================================
t_start = time.perf_counter()

for step, (prev_y, prev_x, curr_y, curr_x) in enumerate(step_coords, start=1):
    current_time = step * dt

    # Simultaneous 8-directional cumulative tensor wavefront update (branch-free, no directional loop)
    A_field[curr_y, curr_x] = (
        A_field[prev_y, prev_x] * beta_field[curr_y, curr_x][(slice(None),) + extra_axes]
    )

    # Register directional wavefront state onto the discrete lattice via the causal kernel
    kernel_tensor = causal_record_kernel(current_time, dist_map)[(...,) + extra_axes]
    surface_record = A_field * kernel_tensor

calc_time_ms = (time.perf_counter() - t_start) * 1000.0
shape_str = "x".join(map(str, payload_shape))

# ========================================
# 5. Export Verification Tables to CSV (Summary & Element-wise Comparison)
# ========================================
SUMMARY_CSV = f"octit_tensor_{shape_str}_summary.csv"
DETAIL_CSV = f"octit_tensor_{shape_str}_elements_detail.csv"

print(f"[Octit Tensor Verification] Shape: {shape_str} ({input_tensor.ndim}D, {total_elements} total elements)")
print(f"Pure Wavefront Generation Time: {calc_time_ms:.4f} ms")
print("-" * 75)

max_total_err = 0.0

with open(SUMMARY_CSV, mode="w", newline="", encoding="utf-8") as f_sum, \
     open(DETAIL_CSV, mode="w", newline="", encoding="utf-8") as f_det:

    sum_writer = csv.writer(f_sum)
    det_writer = csv.writer(f_det)

    # Summary CSV Header (Ideal for Manuscript Table)
    sum_writer.writerow([
        "path_code", "angle_deg", "tensor_shape", "total_elements",
        "gen_time_ms", "scalar_multiplier", "frobenius_norm", "max_abs_error"
    ])

    # Detail CSV Header (1-to-1 Ground Truth vs. Output Verification)
    det_writer.writerow([
        "path_code", "angle_deg", "tensor_index", "input_value",
        "scalar_multiplier", "expected_value", "wavefront_output", "abs_error"
    ])

    for idx, row in enumerate(rows):
        ang = angles_deg[idx]
        dx, dy = dx_arr[idx], dy_arr[idx]

        front_ten = surface_record[cy + dy * T_steps, cx + dx * T_steps]
        scalar_mult = float(row["expected_value"])
        expected_ten = input_tensor * scalar_mult
        err_ten = np.abs(front_ten - expected_ten)
        ten_max_err = np.max(err_ten)
        frob_norm = np.linalg.norm(front_ten)

        max_total_err = max(max_total_err, ten_max_err)

        print(f"{row['path_code']} ({ang:>3.0f} deg): Mult={scalar_mult:>4.0f} | Norm={frob_norm:>7.2f} | MaxErr={ten_max_err:.1e}")

        sum_writer.writerow([
            row["path_code"], ang, shape_str, total_elements,
            f"{calc_time_ms:.4f}", scalar_mult, f"{frob_norm:.4f}", f"{ten_max_err:.1e}"
        ])

        for t_idx in np.ndindex(payload_shape):
            det_writer.writerow([
                row["path_code"], ang, str(t_idx), input_tensor[t_idx],
                scalar_mult, expected_ten[t_idx], front_ten[t_idx], f"{err_ten[t_idx]:.1e}"
            ])

print("-" * 75)
print(f"Global Max Error ({total_elements} elements): {max_total_err:.1e}")
print(f"Saved Summary Table : '{SUMMARY_CSV}'")
print(f"Saved Detail Table  : '{DETAIL_CSV}'")

# ========================================
# 6. Clean 2-Panel Visualization (Spatial Field & Tensor Wavefront)
# ========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5), constrained_layout=True)

# Panel 1: Spatial Operator Field (beta_field)
im1 = ax1.imshow(beta_field, cmap="YlGnBu", origin="lower")
ax1.scatter([cx], [cy], color="red", s=70, zorder=5, label=f"Tensor Source ({shape_str})")
for r in range(1, T_steps + 1):
    for idx in range(len(rows)):
        px = cx + dx_arr[idx] * r
        py = cy + dy_arr[idx] * r
        val = int(beta_field[py, px])
        ax1.text(px, py, f"x{val}", ha="center", va="center", fontsize=16,
                 fontweight="bold", color="white" if val >= 3 else "black")
ax1.set_title("1. Spatial Operator Field ($\\beta$)", fontsize=20, fontweight="bold", pad=10)
ax1.set_xlabel("X Grid", fontsize=20)
ax1.set_ylabel("Y Grid", fontsize=20)
ax1.legend(loc="upper right", fontsize=16)
fig.colorbar(im1, ax=ax1, shrink=0.82, pad=0.03)

# Panel 2: Wavefront Record at t=3 (Tensor Frobenius Norm)
tensor_axes = tuple(range(2, surface_record.ndim))
norm_surface = np.sqrt(np.sum(surface_record**2, axis=tensor_axes))
im2 = ax2.imshow(norm_surface, cmap="viridis", origin="lower")

for idx in range(len(rows)):
    dx, dy = dx_arr[idx], dy_arr[idx]
    fx, fy = cx + dx * T_steps, cy + dy * T_steps
    ax2.text(fx, fy, f"Norm:\n{norm_surface[fy, fx]:.1f}", ha="center", va="center",
             fontsize=14, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.72, lw=0.5))

ax2.set_title(f"2. Tensor Wavefront (t={T_steps}, Time={calc_time_ms:.3f} ms)", fontsize=20, fontweight="bold", pad=10)
ax2.set_xlabel("X Grid", fontsize=20)
ax2.set_ylabel("Y Grid", fontsize=20)
cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.82, pad=0.03)
cbar2.set_label("Tensor Frobenius Norm", fontsize=16)

plt.savefig(f"octit_tensor_{shape_str}_wavefront.png", dpi=300, bbox_inches="tight")
plt.show()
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

# Input payload: 2D Matrix (e.g., 3x3 matrix = 9 elements -> 72 total elements across 8 paths)
input_matrix = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0]
], dtype=float)

M_ROWS, M_COLS = input_matrix.shape
payload_size = input_matrix.size
total_elements = 8 * payload_size

# Initialize 4D spatial-matrix field (11, 11, M_ROWS, M_COLS) and inject input_matrix at center
A_field = np.zeros((HEIGHT, WIDTH, M_ROWS, M_COLS), dtype=float)
A_field[cy, cx] = input_matrix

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

    # Simultaneous 8-directional cumulative matrix wavefront update (branch-free, no directional loop)
    A_field[curr_y, curr_x] = (
        A_field[prev_y, prev_x] * beta_field[curr_y, curr_x][:, None, None]
    )

    # Register directional wavefront state onto the discrete lattice via the causal kernel
    kernel_2d = causal_record_kernel(current_time, dist_map)[:, :, None, None]
    surface_record = A_field * kernel_2d

calc_time_ms = (time.perf_counter() - t_start) * 1000.0
shape_str = f"{M_ROWS}x{M_COLS}"

# ========================================
# 5. Export Verification Tables to CSV (Summary & Element-wise Comparison)
# ========================================
SUMMARY_CSV = f"octit_matrix_{shape_str}_summary.csv"
DETAIL_CSV = f"octit_matrix_{shape_str}_elements_detail.csv"

print(f"[Octit 2D Matrix Verification] Shape: {shape_str} ({total_elements} total elements across 8 paths)")
print(f"Pure Wavefront Generation Time: {calc_time_ms:.4f} ms")
print("-" * 75)

max_total_err = 0.0

with open(SUMMARY_CSV, mode="w", newline="", encoding="utf-8") as f_sum, \
     open(DETAIL_CSV, mode="w", newline="", encoding="utf-8") as f_det:

    sum_writer = csv.writer(f_sum)
    det_writer = csv.writer(f_det)

    # Summary CSV Header (Ideal for Manuscript Table)
    sum_writer.writerow([
        "path_code", "angle_deg", "matrix_shape", "total_elements",
        "gen_time_ms", "scalar_multiplier", "frobenius_norm", "max_abs_error"
    ])

    # Detail CSV Header (1-to-1 Ground Truth vs. Output Verification)
    det_writer.writerow([
        "path_code", "angle_deg", "row_idx", "col_idx", "input_value",
        "scalar_multiplier", "expected_value", "wavefront_output", "abs_error"
    ])

    for idx, row in enumerate(rows):
        ang = angles_deg[idx]
        dx, dy = dx_arr[idx], dy_arr[idx]

        front_mat = surface_record[cy + dy * T_steps, cx + dx * T_steps]
        scalar_mult = float(row["expected_value"])
        expected_mat = input_matrix * scalar_mult
        err_mat = np.abs(front_mat - expected_mat)
        mat_max_err = np.max(err_mat)
        frob_norm = np.linalg.norm(front_mat)

        max_total_err = max(max_total_err, mat_max_err)

        print(f"{row['path_code']} ({ang:>3.0f} deg): Mult={scalar_mult:>4.0f} | Norm={frob_norm:>7.2f} | MaxErr={mat_max_err:.1e}")

        sum_writer.writerow([
            row["path_code"], ang, shape_str, total_elements,
            f"{calc_time_ms:.4f}", scalar_mult, f"{frob_norm:.4f}", f"{mat_max_err:.1e}"
        ])

        for r_i in range(M_ROWS):
            for c_i in range(M_COLS):
                det_writer.writerow([
                    row["path_code"], ang, r_i, c_i, input_matrix[r_i, c_i],
                    scalar_mult, expected_mat[r_i, c_i], front_mat[r_i, c_i], f"{err_mat[r_i, c_i]:.1e}"
                ])

print("-" * 75)
print(f"Global Max Error ({total_elements} elements): {max_total_err:.1e}")
print(f"Saved Summary Table : '{SUMMARY_CSV}'")
print(f"Saved Detail Table  : '{DETAIL_CSV}'")

# ========================================
# 6. Clean 2-Panel Visualization (Spatial Field & Matrix Wavefront)
# ========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5), constrained_layout=True)

# Panel 1: Spatial Operator Field (beta_field)
im1 = ax1.imshow(beta_field, cmap="YlGnBu", origin="lower")
ax1.scatter([cx], [cy], color="red", s=70, zorder=5, label=f"Matrix Source ({shape_str})")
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

# Panel 2: Wavefront Record at t=3 (Matrix Frobenius Norm)
norm_surface = np.sqrt(np.sum(surface_record**2, axis=(2, 3)))
im2 = ax2.imshow(norm_surface, cmap="viridis", origin="lower")

for idx in range(len(rows)):
    dx, dy = dx_arr[idx], dy_arr[idx]
    fx, fy = cx + dx * T_steps, cy + dy * T_steps
    ax2.text(fx, fy, f"Norm:\n{norm_surface[fy, fx]:.1f}", ha="center", va="center",
             fontsize=14, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.72, lw=0.5))

ax2.set_title(f"2. Matrix Wavefront (t={T_steps}, Time={calc_time_ms:.3f} ms)", fontsize=20, fontweight="bold", pad=10)
ax2.set_xlabel("X Grid", fontsize=20)
ax2.set_ylabel("Y Grid", fontsize=20)
cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.82, pad=0.03)
cbar2.set_label("Matrix Frobenius Norm", fontsize=16)

plt.savefig(f"octit_matrix_{shape_str}_wavefront.png", dpi=300, bbox_inches="tight")
plt.show()
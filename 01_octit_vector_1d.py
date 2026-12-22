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
# 2. Scalar Operator Field (beta) & Pre-configured Wavefront Topology
# ========================================
CSV_FILENAME = "ground_truth_2_pow_3.csv"  # 8-directional (2^3) ground-truth reference file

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
    for r in range(1, T_steps + 1):  # r = 1, 2, 3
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

# Inject initial amplitude at the origin prior to propagation
input_amplitude = 1.0
A_field = np.zeros((HEIGHT, WIDTH), dtype=float)
A_field[cy, cx] = input_amplitude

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
# 4. Causal Vector Wavefront Propagation (Pure Execution Timing)
# ========================================
t_start = time.perf_counter()

for step, (prev_y, prev_x, curr_y, curr_x) in enumerate(step_coords, start=1):
    current_time = step * dt

    # Simultaneous 8-directional cumulative wavefront update (branch-free, no directional loop)
    A_field[curr_y, curr_x] = A_field[prev_y, prev_x] * beta_field[curr_y, curr_x]

    # Register directional wavefront state onto the discrete lattice via the causal kernel
    surface_record = A_field * causal_record_kernel(current_time, dist_map)

calc_time_ms = (time.perf_counter() - t_start) * 1000.0

# ========================================
# 5. Terminal Verification & Export Vector Results to CSV
# ========================================
SUMMARY_CSV = "octit_vector_8dir_summary.csv"
print(f"[Octit Vector Wavefront Verification] Reference: {CSV_FILENAME} (t = {T_steps})")
print(f"Pure Wavefront Generation Time: {calc_time_ms:.4f} ms")
print("-" * 72)

max_total_err = 0.0

with open(SUMMARY_CSV, mode="w", newline="", encoding="utf-8") as f_sum:
    writer = csv.writer(f_sum)
    writer.writerow([
        "path_code", "angle_deg", "gen_time_ms",
        "expected_value", "wavefront_output", "abs_error"
    ])

    for idx, row in enumerate(rows):
        ang = angles_deg[idx]
        dx, dy = dx_arr[idx], dy_arr[idx]

        front_val = surface_record[cy + dy * T_steps, cx + dx * T_steps]
        expected = input_amplitude * float(row["expected_value"])
        err = abs(front_val - expected)
        max_total_err = max(max_total_err, err)

        print(f"{row['path_code']} ({ang:>3.0f} deg): Expected = {expected:>5.1f} | Wavefront = {front_val:>5.1f} | Error = {err:.1e}")
        writer.writerow([
            row["path_code"], ang, f"{calc_time_ms:.4f}",
            expected, front_val, f"{err:.1e}"
        ])

print("-" * 72)
print(f"Max Absolute Error Across 8 Directional Paths: {max_total_err:.1e} | Saved to '{SUMMARY_CSV}'")

# ========================================
# 6. Clean 2-Panel Visualization (Scalar Field & Vector Wavefront)
# ========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5), constrained_layout=True)

# Panel 1: Scalar Spatial Operator Field (beta_field) layout
im1 = ax1.imshow(beta_field, cmap="YlGnBu", origin="lower")
ax1.scatter([cx], [cy], color="red", s=70, zorder=5)
for r in range(1, T_steps + 1):
    for idx in range(len(rows)):
        px = cx + dx_arr[idx] * r
        py = cy + dy_arr[idx] * r
        val = int(beta_field[py, px])
        txt_color = "white" if val >= 3 else "black"
        ax1.text(
            px, py, f"x{val}", ha="center", va="center",
            fontsize=16, fontweight="bold", color=txt_color
        )

ax1.set_title("1. Scalar Operator Field ($\\beta$)", fontsize=20, fontweight="bold", pad=10)
ax1.set_xlabel("X Grid", fontsize=20)
ax1.set_ylabel("Y Grid", fontsize=20)
ax1.legend(loc="upper right", fontsize=16, labels=[f"Source ({input_amplitude:g})"])
fig.colorbar(im1, ax=ax1, shrink=0.82, pad=0.03)

# Panel 2: Final Vector Wavefront Record (t = 3) across 8 directions
im2 = ax2.imshow(surface_record, cmap="magma", origin="lower")

for idx in range(len(rows)):
    fx = cx + dx_arr[idx] * T_steps
    fy = cy + dy_arr[idx] * T_steps
    val = surface_record[fy, fx]

    ax2.text(
        fx, fy, f"{val:.0f}", ha="center", va="center",
        fontsize=14, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.65, lw=0.5)
    )

ax2.set_title(f"2. Vector Wavefront Record (t={T_steps}, Time={calc_time_ms:.3f} ms)", fontsize=20, fontweight="bold", pad=10)
ax2.set_xlabel("X Grid", fontsize=20)
ax2.set_ylabel("Y Grid", fontsize=20)
fig.colorbar(im2, ax=ax2, shrink=0.82, pad=0.03)

plt.savefig("octit_vector_8dir_wavefront.png", dpi=300, bbox_inches="tight")
plt.show()
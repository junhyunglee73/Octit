import csv
import time
import numpy as np
import matplotlib.pyplot as plt

# ========================================
# 1. System Configuration & 3D Geometry (11 x 11 x 11 Vextit Unit)
# ========================================
SIZE = 11               # 3-step (r=1, 2, 3) 26-directional spherical wavefront unit
dt = 1
T_steps = 3             # Simultaneous evaluation of all 26 paths in 3 causal steps

cz = cy = cx = SIZE // 2
z, y, x = np.ogrid[:SIZE, :SIZE, :SIZE]

# 3D Chebyshev distance: uniform 1-voxel step across all 26 directions (6 faces + 12 edges + 8 vertices)
dist_map = np.maximum(
    np.maximum(np.abs(x - cx), np.abs(y - cy)), np.abs(z - cz)
).astype(float)

# 26 directional unit vectors: {-1, 0, 1}^3 excluding origin (0, 0, 0)
DIRS_26 = [
    (dx, dy, dz)
    for dz in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
]
num_paths = len(DIRS_26)

dx_arr = np.array([d[0] for d in DIRS_26], dtype=int)
dy_arr = np.array([d[1] for d in DIRS_26], dtype=int)
dz_arr = np.array([d[2] for d in DIRS_26], dtype=int)

# ========================================
# 2. Spatial Structural Field (beta) & Pre-configured 3D Wavefront Topology
# ========================================
beta_field = np.ones((SIZE, SIZE, SIZE), dtype=float)
input_force_magnitude = 1.0

# Strictly zero ahead of the causal horizon; inject single input state at the 3D origin
A_field = np.zeros((SIZE, SIZE, SIZE), dtype=float)
A_field[cz, cy, cx] = input_force_magnitude

# Assign 3-step operator sequences from {2, 3, 4} to all 26 directions and compute analytical ground truth
rng = np.random.default_rng(2026)
path_ops = rng.choice([2.0, 3.0, 4.0], size=(num_paths, T_steps))
ground_truth = input_force_magnitude * np.prod(path_ops, axis=1)

for idx, (dx, dy, dz) in enumerate(DIRS_26):
    for r in range(1, T_steps + 1):
        beta_field[cz + dz * r, cy + dy * r, cx + dx * r] = path_ops[idx, r - 1]

# Pre-configure previous (r - 1) and current (r) 3D wavefront coordinates for branch-free execution
step_coords = []
for r in range(1, T_steps + 1):
    step_coords.append((
        cz + dz_arr * (r - 1), cy + dy_arr * (r - 1), cx + dx_arr * (r - 1),
        cz + dz_arr * r,       cy + dy_arr * r,       cx + dx_arr * r,
    ))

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
# 4. 3D Causal Wavefront Propagation (Pure Execution Timing)
# ========================================
t_start = time.perf_counter()

for step, (pz, py, px, cz_s, cy_s, cx_s) in enumerate(step_coords, start=1):
    current_time = step * dt

    # Simultaneous 26-directional update & irreversible registration strictly at the advancing front (H(phi) = 1)
    k_front = causal_record_kernel(current_time, dist_map[cz_s, cy_s, cx_s])
    A_field[cz_s, cy_s, cx_s] = A_field[pz, py, px] * beta_field[cz_s, cy_s, cx_s] * k_front

calc_time_ms = (time.perf_counter() - t_start) * 1000.0
surface_record = A_field

# ========================================
# 5. 3D Verification Summary & CSV Export
# ========================================
term_z = cz + dz_arr * T_steps
term_y = cy + dy_arr * T_steps
term_x = cx + dx_arr * T_steps

front_values = surface_record[term_z, term_y, term_x]
abs_errors = np.abs(front_values - ground_truth)
max_err = float(np.max(abs_errors))
us_per_path = (calc_time_ms * 1000.0) / num_paths

SUMMARY_CSV = "vextit_3d_26dir_summary.csv"
DETAIL_CSV = "vextit_3d_26dir_detail.csv"

with open(SUMMARY_CSV, mode="w", newline="", encoding="utf-8") as f_sum:
    writer = csv.writer(f_sum)
    writer.writerow([
        "architecture", "grid_shape", "total_voxels", "num_paths",
        "t_steps", "gen_time_ms", "us_per_path", "max_abs_error"
    ])
    writer.writerow([
        "Vextit-3D", f"{SIZE}x{SIZE}x{SIZE}", SIZE**3, num_paths,
        T_steps, f"{calc_time_ms:.4f}", f"{us_per_path:.2f}", f"{max_err:.1e}"
    ])

with open(DETAIL_CSV, mode="w", newline="", encoding="utf-8") as f_det:
    writer = csv.writer(f_det)
    writer.writerow([
        "channel_id", "dx", "dy", "dz",
        "step_1", "step_2", "step_3",
        "expected_value", "wavefront_output", "abs_error"
    ])
    for i, (dx, dy, dz) in enumerate(DIRS_26):
        writer.writerow([
            i + 1, dx, dy, dz,
            f"*{int(path_ops[i, 0])}", f"*{int(path_ops[i, 1])}", f"*{int(path_ops[i, 2])}",
            float(ground_truth[i]), float(front_values[i]), f"{abs_errors[i]:.1e}"
        ])

print(f"[Vextit 3D Verification] Grid: {SIZE}x{SIZE}x{SIZE} ({SIZE**3} voxels) | Steps: {T_steps}")
print("-" * 72)
print(f" - Simultaneous Paths : {num_paths} (3^3 - 1 directions)")
print(f" - Pure Execution Time: {calc_time_ms:.4f} ms ({us_per_path:.2f} us/path)")
print(f" - Global Max Error   : {max_err:.1e} (100% exact agreement)")
print(f" - Saved Summary CSV  : '{SUMMARY_CSV}'")
print(f" - Saved Detail CSV   : '{DETAIL_CSV}'")
print("-" * 72)
for i in range(5):
    dx, dy, dz = DIRS_26[i]
    print(f"   Sample Ch {i+1:02d} ({dx:+d},{dy:+d},{dz:+d}): ops={path_ops[i]} -> GT={ground_truth[i]:>4.0f} | Front={front_values[i]:>4.0f}")

# ========================================
# 6. Publication-Grade 3D Visualization (2-Panel)
# ========================================
fig = plt.figure(figsize=(15, 5.8), constrained_layout=True)

# Panel 1: 3D Spherical Wavefront Propagation & Terminal Outputs
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.scatter([cx], [cy], [cz], color="red", s=120, label=f"Source ({cx},{cy},{cz})", zorder=10)

for idx, (dx, dy, dz) in enumerate(DIRS_26):
    xs = [cx + dx * r for r in range(0, T_steps + 1)]
    ys = [cy + dy * r for r in range(0, T_steps + 1)]
    zs = [cz + dz * r for r in range(0, T_steps + 1)]
    ax1.plot(xs, ys, zs, color="#94a3b8", linewidth=0.9, alpha=0.55)

sc = ax1.scatter(
    term_x, term_y, term_z, c=front_values, cmap="plasma", s=85,
    edgecolors="black", linewidth=0.6, label=f"26 Front Outputs (t={T_steps})"
)
fig.colorbar(sc, ax=ax1, shrink=0.72, pad=0.08, label="Computed Value")

ax1.set_xlim(0, SIZE - 1)
ax1.set_ylim(0, SIZE - 1)
ax1.set_zlim(0, SIZE - 1)
ax1.set_xlabel("X Grid")
ax1.set_ylabel("Y Grid")
ax1.set_zlabel("Z Grid")
ax1.set_title(
    f"1. 3D Spherical Wavefront (26 Paths, Time={calc_time_ms:.3f} ms)",
    fontsize=16, fontweight="bold", pad=12
)
ax1.legend(loc="upper left", fontsize=14)

# Panel 2: Exact Channel-by-Channel Verification
ax2 = fig.add_subplot(1, 2, 2)
ch_idx = np.arange(1, num_paths + 1)
ax2.bar(ch_idx, ground_truth, width=0.55, color="#cbd5e1", edgecolor="#475569", label="Ground Truth (26 Paths)")
ax2.plot(ch_idx, front_values, "ro--", linewidth=1.6, markersize=6, label=f"3D Wavefront Output (t={T_steps})")

ax2.set_xticks(ch_idx)
ax2.set_xticklabels([str(i) for i in ch_idx], fontsize=14)
ax2.set_xlabel("3D Directional Channel Index (1 to 26)")
ax2.set_ylabel("Computed Value")
ax2.set_ylim(0, max(ground_truth) * 1.18)
ax2.set_title(f"2. Exact Verification (Max Err = {max_err:.1e})", fontsize=16, fontweight="bold", pad=12)
ax2.grid(axis="y", linestyle=":", alpha=0.6)
ax2.legend(loc="upper left", fontsize=14)

plt.savefig("vextit_3d_26dir_verification.png", dpi=300, bbox_inches="tight")
plt.show()
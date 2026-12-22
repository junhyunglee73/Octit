import csv
import math
import os
import time
import numpy as np
import matplotlib.pyplot as plt

# ========================================
# 1. Load CSV & Auto-Detect Octit Count
# ========================================
CSV_FILENAME = "ground_truth_2_pow_14.csv"  # Change filename for 2^3, 2^4, ..., 2^n scaling tests
SUMMARY_CSV = "octit_multi_scaling_summary.csv"

with open(CSV_FILENAME, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    step_cols = [c for c in reader.fieldnames if c.startswith("step_")]
    all_rows = list(reader)

def parse_op(val_str):
    s = str(val_str).strip()
    return float(s[1:]) if s.startswith(("*", "+", "-", "/")) else float(s)

depth_n = len(step_cols)
total_paths = len(all_rows)
num_octits = total_paths // 8
octit_groups = [all_rows[u * 8 : (u + 1) * 8] for u in range(num_octits)]

# ========================================
# 2. Dense Octit Grid & Source Layout
# ========================================
dt = 1
T_steps = 3       # Fixed 3-step simultaneous wavefront propagation (O(1) causal depth)
UNIT_SIZE = 11    # Standard 11x11 Octit unit (set both UNIT_SIZE & STEP_PITCH to 7 for zero-margin ultra-dense tiling)
STEP_PITCH = 11   # Dense tiling pitch without inter-unit gaps (must be >= UNIT_SIZE)

assert UNIT_SIZE >= 2 * T_steps + 1 and UNIT_SIZE % 2 == 1, "UNIT_SIZE must be odd and >= 2*T_steps + 1"
assert STEP_PITCH >= UNIT_SIZE, "STEP_PITCH must be >= UNIT_SIZE to prevent unit overlap"

half = UNIT_SIZE // 2
offset = STEP_PITCH // 2

cols = math.ceil(math.sqrt(num_octits))
rows_cnt = math.ceil(num_octits / cols)

HEIGHT = rows_cnt * STEP_PITCH
WIDTH = cols * STEP_PITCH

SOURCE_LIST = [
    (offset + (u // cols) * STEP_PITCH, offset + (u % cols) * STEP_PITCH)
    for u in range(num_octits)
]

# ========================================
# 3. Spatial Structural Field (beta) & Pre-configured Wavefront Topology
# ========================================
dist_map = np.full((HEIGHT, WIDTH), 999.0, dtype=float)
beta_field = np.ones((HEIGHT, WIDTH), dtype=float)
A_field = np.zeros((HEIGHT, WIDTH), dtype=float)

uy, ux = np.ogrid[:UNIT_SIZE, :UNIT_SIZE]
local_dist = np.maximum(np.abs(ux - half), np.abs(uy - half)).astype(float)

prefix_cols = step_cols[:-3]
last_3_cols = step_cols[-3:]

all_cy, all_cx, all_dy, all_dx = [], [], [], []
all_angles = []

for u_idx, (cy, cx) in enumerate(SOURCE_LIST):
    group_rows = octit_groups[u_idx]
    dist_map[cy - half : cy + half + 1, cx - half : cx + half + 1] = local_dist

    # Compute initial chunk amplitude from prefix operators prior to propagation
    init_amp = 1.0
    for col in prefix_cols:
        init_amp *= parse_op(group_rows[0][col])
    A_field[cy, cx] = init_amp

    for d_idx, row in enumerate(group_rows):
        ang = float(row["angle_deg"]) if "angle_deg" in row else (d_idx * 45.0)
        rad = np.deg2rad(ang)
        dx = int(np.round(np.cos(rad)))
        dy = int(np.round(np.sin(rad)))

        all_cy.append(cy)
        all_cx.append(cx)
        all_dy.append(dy)
        all_dx.append(dx)
        all_angles.append(ang)

        for r, col in enumerate(last_3_cols, start=1):
            beta_field[cy + dy * r, cx + dx * r] = parse_op(row[col])

all_cy = np.array(all_cy, dtype=int)
all_cx = np.array(all_cx, dtype=int)
all_dy = np.array(all_dy, dtype=int)
all_dx = np.array(all_dx, dtype=int)

# Pre-configure previous (r - 1) and current (r) coordinates across ALL Octits & 8 directions
# At r = 1, all (num_octits * 8) trajectories launch simultaneously from their respective origins
step_coords = []
for r in range(1, T_steps + 1):
    prev_y = all_cy + all_dy * (r - 1)
    prev_x = all_cx + all_dx * (r - 1)
    curr_y = all_cy + all_dy * r
    curr_x = all_cx + all_dx * r
    step_coords.append((prev_y, prev_x, curr_y, curr_x))

# ========================================
# 4. Physical Parameters & Causal Kernel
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
# 5. Causal Wavefront Propagation (Pure Execution Timing)
# ========================================
t_start = time.perf_counter()

for step, (prev_y, prev_x, curr_y, curr_x) in enumerate(step_coords, start=1):
    current_time = step * dt

    # Irreversible wavefront registration across all Octits strictly at the advancing causal horizon
    k_front = causal_record_kernel(current_time, dist_map[curr_y, curr_x])
    A_field[curr_y, curr_x] = A_field[prev_y, prev_x] * beta_field[curr_y, curr_x] * k_front

calc_time_ms = (time.perf_counter() - t_start) * 1000.0
surface_record = A_field

# ========================================
# 6. Export Full Verification Results & Append Scaling Summary CSV
# ========================================
OUTPUT_CSV = f"verified_results_{num_octits}octits_{total_paths}paths.csv"

term_y = all_cy + all_dy * T_steps
term_x = all_cx + all_dx * T_steps
front_all = surface_record[term_y, term_x]
expected_all = np.array([float(row["expected_value"]) for row in all_rows], dtype=float)
err_all = np.abs(front_all - expected_all)
max_err = float(np.max(err_all))

with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f_out:
    writer = csv.writer(f_out)
    writer.writerow([
        "octit_id", "source_y", "source_x", "init_amplitude",
        "combo_id", "path_code", "angle_deg",
        "expected_value", "wavefront_output", "abs_error"
    ])

    for idx, row in enumerate(all_rows):
        u_idx = idx // 8
        cy, cx = SOURCE_LIST[u_idx]
        writer.writerow([
            u_idx, cy, cx, A_field[cy, cx],
            row.get("combo_id", idx),
            row.get("path_code", ""),
            all_angles[idx],
            expected_all[idx],
            float(front_all[idx]),
            f"{err_all[idx]:.1e}"
        ])

# Append benchmark summary row for cross-scale comparison
write_header = not os.path.exists(SUMMARY_CSV)
with open(SUMMARY_CSV, mode="a", newline="", encoding="utf-8") as f_sum:
    sum_writer = csv.writer(f_sum)
    if write_header:
        sum_writer.writerow([
            "csv_filename", "depth_n", "num_octits", "total_paths",
            "unit_size", "step_pitch", "grid_shape", "grid_cells",
            "t_steps", "gen_time_ms", "max_abs_error"
        ])
    sum_writer.writerow([
        CSV_FILENAME, depth_n, num_octits, total_paths,
        UNIT_SIZE, STEP_PITCH, f"{HEIGHT}x{WIDTH}", HEIGHT * WIDTH,
        T_steps, f"{calc_time_ms:.4f}", f"{max_err:.1e}"
    ])

print(f"[Multi-Octit Verification] Input: {CSV_FILENAME}")
print(f"Octits: {num_octits} | Paths: {total_paths} (2^{depth_n}) | Grid: {HEIGHT}x{WIDTH} (pitch={STEP_PITCH}) | Steps: {T_steps}")
print(f"Pure Wavefront Generation Time: {calc_time_ms:.4f} ms | Max Abs Error: {max_err:.1e}")
print(f"Saved Detail CSV  : '{OUTPUT_CSV}'")
print(f"Appended Summary  : '{SUMMARY_CSV}'")

# ========================================
# 7. Large Single-Panel Wavefront Field Plot
# ========================================
fig, ax = plt.subplots(figsize=(8.5, 8.0), constrained_layout=True)

im = ax.imshow(surface_record, cmap="magma", origin="lower")
if num_octits <= 256:
    for u_idx, (cy, cx) in enumerate(SOURCE_LIST):
        ax.scatter(
            [cx], [cy], color="white", s=25 if num_octits > 16 else 40, zorder=5,
            label=f"Source {u_idx} (Init={A_field[cy, cx]:.0f})" if num_octits <= 4 else ("Sources" if u_idx == 0 else "")
        )
        ax.add_patch(
            plt.Rectangle(
                (cx - half - 0.5, cy - half - 0.5), UNIT_SIZE, UNIT_SIZE,
                fill=False, edgecolor="#38bdf8", linestyle="--", lw=1.0
            )
        )
    ax.legend(loc="upper right", fontsize=9.5)

ax.set_title(
    f"Dense Multi-Octit Wavefront ({num_octits} Octit{'s' if num_octits > 1 else ''}, {total_paths} Paths)\n"
    f"Grid: {HEIGHT}x{WIDTH} (Pitch={STEP_PITCH}) | Propagation: {T_steps} Steps | Time: {calc_time_ms:.3f} ms | Max Err: {max_err:.1e}",
    fontsize=12.5, fontweight="bold"
)
ax.set_xlabel("X Grid", fontsize=11)
ax.set_ylabel("Y Grid", fontsize=11)
fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)

plt.savefig(f"wavefront_field_{num_octits}octits_p{STEP_PITCH}.png", dpi=300, bbox_inches="tight")
plt.show()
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
# 2. Scalar Operator Field (beta) & Directional Vector Information (A)
# ========================================
CSV_FILENAME = "ground_truth_2_pow_3.csv"  # 8-directional (2^3) ground-truth reference file

# Initialize scalar spatial field with identity (1.0) background and map 8-directional operators from CSV
beta_field = np.ones((HEIGHT, WIDTH), dtype=float)

with open(CSV_FILENAME, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    angle_rad = np.deg2rad(float(row["angle_deg"]))
    dx = int(np.round(np.cos(angle_rad)))
    dy = int(np.round(np.sin(angle_rad)))
    
    for r in range(1, T_steps + 1):  # r = 1, 2, 3
        val_str = str(row[f"step_{r}"]).strip()
        op_val = float(val_str[1:]) if val_str.startswith(("*", "+", "-", "/")) else float(val_str)
        beta_field[cy + dy * r, cx + dx * r] = op_val

# Inject initial unit amplitude at the center to propagate 
input_amplitude = 1
A_field = np.zeros((HEIGHT, WIDTH), dtype=float)
A_field[cy, cx] = input_amplitude

# ========================================
# 3. Physical Parameters & Causal Kernel
# ========================================
stiffness_k = 0.5
mass_m = 50.0
damping_c = 0.0
V_record = 1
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

for step in range(1, T_steps + 1):
    current_time = step * dt
    
    # Advance directional wavefront (r = step) by inheriting amplitude from (r = step - 1) and coupling with scalar beta_field
    if step == 1:
        A_field[dist_map == 1] = A_field[cy, cx] * beta_field[dist_map == 1]
    else:
        for row in rows:
            angle_rad = np.deg2rad(float(row["angle_deg"]))
            dx = int(np.round(np.cos(angle_rad)))
            dy = int(np.round(np.sin(angle_rad)))
            A_field[cy + dy * step, cx + dx * step] = (
                A_field[cy + dy * (step - 1), cx + dx * (step - 1)] 
                * beta_field[cy + dy * step, cx + dx * step]
            )
            
    # Record directional wavefront state via the causal governing equation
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

    for row in rows:
        ang = float(row["angle_deg"])
        angle_rad = np.deg2rad(ang)
        dx = int(np.round(np.cos(angle_rad)))
        dy = int(np.round(np.sin(angle_rad)))
        
        front_val = surface_record[cy + dy * T_steps, cx + dx * T_steps]
        expected = input_amplitude *float(row["expected_value"])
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
    for row in rows:
        rad = np.deg2rad(float(row["angle_deg"]))
        px = cx + int(np.round(np.cos(rad))) * r
        py = cy + int(np.round(np.sin(rad))) * r
        val = int(beta_field[py, px])
        txt_color = "white" if val >= 3 else "black"
        ax1.text(
            px, py, f"x{val}", ha="center", va="center",
            fontsize=16, fontweight="bold", color=txt_color
        )

ax1.set_title("1. Scalar Operator Field ($\\beta$)", fontsize=20, fontweight="bold", pad=10)
ax1.set_xlabel("X Grid", fontsize=20)
ax1.set_ylabel("Y Grid", fontsize=20)
ax1.legend(loc="upper right", fontsize=16, labels=[f"Source ({input_amplitude})"])
fig.colorbar(im1, ax=ax1, shrink=0.82, pad=0.03)

# Panel 2: Final Vector Wavefront Record (t = 3) across 8 directions
im2 = ax2.imshow(surface_record, cmap="magma", origin="lower")

for row in rows:
    ang = float(row["angle_deg"])
    rad = np.deg2rad(ang)
    dx, dy = int(np.round(np.cos(rad))), int(np.round(np.sin(rad)))
    fx, fy = cx + dx * T_steps, cy + dy * T_steps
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
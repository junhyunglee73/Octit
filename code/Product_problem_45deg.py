import csv
import itertools
from typing import Callable, List, Tuple

# Operator item type: (symbol, display label, executable function)
OpItem = Tuple[str, str, Callable[[float], float]]


def generate_n_step_combinations(
    initial_value: float,
    op_pair: List[OpItem],
    n_steps: int = 3,
    output_csv: str = "ground_truth_2n.csv",
) -> None:
    """Generate a ground-truth CSV containing all 2^n operator combinations.

    Each step is stored in its own column (step_1 ~ step_n), and every block
    of 8 combinations is mapped to 45-degree radial intervals (0 to 315 deg)
    for unit-level parallel evaluation on 11x11 Octit tiles.
    """
    all_combos = itertools.product(op_pair, repeat=n_steps)
    total_count = len(op_pair) ** n_steps
    angle_step = 45.0  # Fixed 8-directional angular interval per Octit unit

    # Dynamically generate step_1, step_2, ..., step_n column headers
    step_headers = [f"step_{i + 1}" for i in range(n_steps)]
    headers = (
        ["combo_id", "octit_id", "path_code", "binary_bits", "angle_deg"]
        + step_headers
        + ["expected_value"]
    )

    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for idx, combo in enumerate(all_combos):
            current_val = initial_value
            codes = []
            bits = []
            step_labels = []

            for op_code, op_label, op_func in combo:
                current_val = op_func(current_val)
                codes.append(op_code)
                bits.append("0" if op_code == op_pair[0][0] else "1")
                step_labels.append(op_label)

            octit_id = idx // 8                        # Octit unit index (0, 1, ...)
            angle = round((idx % 8) * angle_step, 4)   # Repeating 0, 45, ..., 315 deg per 8 paths
            bit_str = "".join(bits)

            row = (
                [idx, octit_id, "".join(codes), f'="{bit_str}"', angle]
                + step_labels
                + [current_val]
            )
            writer.writerow(row)

    print(
        f"[Done] n={n_steps} ({total_count} combinations, {total_count // 8} Octit units) "
        f"-> Saved to '{output_csv}'"
    )


# ========================================
# Execution Configuration
# ========================================
if __name__ == "__main__":
    INITIAL_VAL = 1.0

    BASE_OPERATORS: List[OpItem] = [
        ("A", "*2", lambda x: x * 2),
        ("B", "*3", lambda x: x * 3),
    ]

    N_STEPS = 14

    generate_n_step_combinations(
        initial_value=INITIAL_VAL,
        op_pair=BASE_OPERATORS,
        n_steps=N_STEPS,
        output_csv=f"ground_truth_2_pow_{N_STEPS}.csv",
    )
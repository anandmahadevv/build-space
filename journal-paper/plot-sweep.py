"""Plot the observed fuel-success trade-off and summarize paired telemetry."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
evidence = here.parent / "mechanism-evidence"
with (evidence / "sweep-telemetry.csv").open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
weights = ["0", "0.5", "1", "2", "4", "8"]
extensions = ["drift-trained", "vertical-swap"]
fields = ["safe", "fuel", "flight_seconds", "thrust_0_2", "thrust_2_6", "braking_0_2", "survived_6s"]
groups = {(name, drift): sorted(
    [row for row in rows if row["arm"] == name and int(row["drift"]) == drift],
    key=lambda row: (int(row["run"]), int(row["seed"]))
) for name in weights + extensions for drift in [0, 6]}
keys = [tuple((row["run"], row["seed"]) for row in group) for group in groups.values()]
assert len(set(keys[0])) == 1920 and all(key == keys[0] for key in keys)
matrix = {key: {name: np.array([float(row[name]) for row in group]).reshape(12, 160)
                for name in fields} for key, group in groups.items()}
rng = np.random.default_rng(5833)
run_indices = rng.integers(12, size=(3000, 12, 1))
seed_indices = rng.integers(160, size=(3000, 1, 160))


def summarize(values):
    choices = values[run_indices, seed_indices].mean(axis=(1, 2))
    return {"mean": float(values.mean()), "interval": np.quantile(choices, [.025, .975]).tolist()}


totals = {f"{arm}:{drift}": {field: summarize(value) for field, value in sample.items()}
          for (arm, drift), sample in matrix.items()}
comparison = {
    f"{arm}-minus-{reference}": {field: summarize(matrix[arm, 6][field] - matrix[reference, 6][field])
                                  for field in fields}
    for arm, reference in [("8", "0"), ("vertical-swap", "8")]
}
(evidence / "sweep-telemetry-summary.json").write_text(json.dumps(
    {"cells": totals, "paired_6mps": comparison}, indent=2), encoding="utf-8")

figure, axis = plt.subplots(figsize=(4.8, 3.22), layout="constrained")
for drift, color, label in [(0, "#2166ac", "Nominal"), (6, "#a63f22", "6 m/s outward drift")]:
    points = [totals[f"{name}:{drift}"] for name in weights]
    x = np.array([point["fuel"]["mean"] for point in points])
    y = 100 * np.array([point["safe"]["mean"] for point in points])
    ci = 100 * np.array([point["safe"]["interval"] for point in points]).T
    axis.errorbar(x, y, yerr=[y-ci[0], ci[1]-y], fmt="o-", capsize=2,
                  ms=4, color=color, label=label)
    for name, xval, yval in zip(weights, x, y):
        if drift == 6:
            offset = {"8": (-14, 2), "4": (-4, -16), "2": (10, 4)}.get(name, (4, -7))
            axis.annotate(name, (xval, yval), offset, textcoords="offset points",
                          ha="center" if name == "4" else "left", fontsize=7, color=color)
    for name, marker in [("drift-trained", "D"), ("vertical-swap", "s")]:
        item = totals[f"{name}:{drift}"]
        axis.scatter(item["fuel"]["mean"], 100 * item["safe"]["mean"], marker=marker,
                     facecolors="white", edgecolors=color, zorder=3,
                     label={"drift-trained": "Drift-trained", "vertical-swap": "Vertical swap"}[name]
                     if drift == 6 else None)
axis.set(xlabel="Mean fuel per attempt (% of initial budget)", ylabel="Safe landings (%)", ylim=(42, 104))
axis.grid(alpha=.2)
axis.legend(frameon=False, ncol=2, loc="lower right", fontsize=7)
figure.savefig(here / "fuel-reliability.pdf")
print(json.dumps(comparison, indent=2))

"""Summarize matched runs and scenarios for every manuscript table and figure."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = root / "conference-evidence"
paper = root / "conference-paper"


def matrix(rows, field):
    runs, seeds = sorted({int(row["run"]) for row in rows}), sorted({int(row["seed"]) for row in rows})
    lookup = {(int(row["run"]), int(row["seed"])): float(row[field]) for row in rows}
    assert len(lookup) == len(rows) == len(runs) * len(seeds)
    return np.array([[lookup[(run, seed)] for seed in seeds] for run in runs])


def estimate(values):
    rng = np.random.default_rng(8172)
    nr, ns = values.shape
    run = rng.integers(nr, size=(5000, nr, 1))
    seed = rng.integers(ns, size=(5000, 1, ns))
    samples = values[run, seed].mean(axis=(1, 2))
    return dict(mean=float(values.mean()), ci=np.quantile(samples, [.025, .975]).tolist())


def load(name):
    with (data / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, group, arm, condition, fields, reference):
    subsets = {name: [row for row in rows if row[arm] == name and condition(row)] for name in group}
    for subset in subsets.values():
        assert {(row["run"], row["seed"]) for row in subset} == {
            (row["run"], row["seed"]) for row in subsets[reference]}
    base = matrix(subsets[reference], "safe")
    return {
        name: {**{field: estimate(matrix(subset, field)) for field in fields},
               "delta": estimate(matrix(subset, "safe") - base)}
        for name, subset in subsets.items()
    }


paper.mkdir(exist_ok=True)
primary = load("primary-confirmation.csv")
groups = ["zero", "fuel", "drift-trained"]
drifts = [0, 1.5, 3, 4.5, 6]
fields = ["safe", "fuel", "outward_speed_2s", "outward_displacement_2s"]
primary_summary = {
    str(loss): [summarize(primary, groups, "arm",
        lambda row: float(row["drift"]) == drift and float(row["loss"]) == loss, fields, "zero")
        for drift in drifts] for loss in (0, .75)
}
gym = load("gym-confirmation.csv")
gym_groups = sorted({row["weight"] for row in gym}, key=float)
winds = [0, 6, 12, 18]
assert len(primary) == 3 * 12 * 160 * len(drifts) * 2
assert len(gym) == len(gym_groups) * 6 * 96 * len(winds)
gym_summary = [summarize(gym, gym_groups, "weight", lambda row: int(row["wind"]) == wind,
                         ["safe", "fuel"], gym_groups[0]) for wind in winds]
selection = json.loads((data / "gym-selection.json").read_text(encoding="utf-8"))
summary = dict(primary=primary_summary, gym=gym_summary, selection=selection["validation"],
               selected=selection["selected"], primary_rows=len(primary), gym_rows=len(gym))
def primary_matrix(arm, drift, field):
    return matrix([row for row in primary if row["arm"] == arm and
                   float(row["drift"]) == drift and float(row["loss"]) == 0], field)


def difference(left, right, drift, field="safe"):
    return primary_matrix(left, drift, field) - primary_matrix(right, drift, field)


summary["shift_interaction"] = estimate(difference("fuel", "zero", 6) - difference("fuel", "zero", 0))
summary["drift_training"] = estimate(difference("drift-trained", "fuel", 6))
summary["motion_difference"] = estimate(difference("fuel", "zero", 6, "outward_displacement_2s"))
(data / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1), layout="constrained")
colors = ["#2166ac", "#b64511", "#22765c"]


def panel(axis, grid, cells, keys, labels, xlabel):
    for key, label, color in zip(keys, labels, colors):
        metrics = [cell[key]["safe"] for cell in cells]
        center = np.array([item["mean"] for item in metrics]) * 100
        low, high = np.array([item["ci"] for item in metrics]).T * 100
        axis.errorbar(grid, center, yerr=[center - low, high - center], marker="o",
                      markersize=4, capsize=2, color=color, label=label)
    axis.set(xlabel=xlabel, ylabel="Safe landing rate (%)", ylim=(0, 105), xticks=grid)
    axis.grid(axis="y", alpha=.25)
    axis.legend(fontsize=8, loc="lower left", frameon=False)


panel(axes[0], drifts, primary_summary["0"], groups,
      ["Zero fuel cost", "Fuel cost 8", "Fuel cost 8, drift-trained"], "Additional outward drift (m/s)")
panel(axes[1], winds, gym_summary, gym_groups,
      ["Command cost " + key for key in gym_groups], "Gymnasium wind power")
axes[0].set_title("A  Custom simulator", loc="left")
axes[1].set_title("B  Gymnasium LunarLander-v3", loc="left")
fig.savefig(paper / "confirmation-figure.pdf")
print("Primary", primary_summary["0"][-1])
print("Gymnasium nominal", gym_summary[0])
print("Gymnasium wind 18", gym_summary[-1])

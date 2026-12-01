"""Analyze the mechanism follow-up and export vector PDF figures."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent / "mechanism-evidence"


def read(filename):
    with (root / filename).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


rows = read("mechanism-trials.csv")
gains = read("controller-parameters.csv")
example = json.loads((root / "trajectory-example.json").read_text(encoding="utf-8"))
arms = ["zero", "fuel", "drift-trained", "lateral-swap", "vertical-swap"]
labels = ["Fuel 0", "Fuel 8", "Drift-trained", "Lateral swap", "Vertical swap"]
conditions = ["nominal", "drift", "early", "late"]
colors = ["#2166ac", "#b64511", "#22765c", "#8c63a8", "#c89e17"]
cells = {
    (arm, condition): sorted(
        (r for r in rows if r["arm"] == arm and r["condition"] == condition),
        key=lambda row: (int(row["run"]), int(row["seed"]))
    ) for arm in arms for condition in conditions
}
keys = [[(r["run"], r["seed"]) for r in group] for group in cells.values()]
assert all(key == keys[0] for key in keys)
assert len(set(keys[0])) == 12 * 160


def data(arm, condition, field):
    return np.array([float(r[field]) for r in cells[arm, condition]]).reshape(12, 160)


def paired(first, second, condition, field):
    difference = data(first, condition, field) - data(second, condition, field)
    rng = np.random.default_rng(4421)
    runs = rng.integers(12, size=(3000, 12, 1))
    seeds = rng.integers(160, size=(3000, 1, 160))
    interval = np.quantile(difference[runs, seeds].mean(axis=(1, 2)), [.025, .975])
    return dict(mean=float(difference.mean()), interval=interval.tolist())


failure_labels = ["missed pad", "lateral speed", "vertical speed", "tilt", "timeout"]
summary = {}
for arm in arms:
    summary[arm] = {}
    for condition in conditions:
        items = cells[arm, condition]
        severities = np.sort(data(arm, condition, "severity").flatten())
        summary[arm][condition] = {
            "safe": float(data(arm, condition, "safe").mean()),
            "fuel": float(data(arm, condition, "fuel").mean()),
            "tail_severity_10pct": float(severities[-192:].mean()),
            "braking_impulse_2s": float(data(arm, condition, "braking_impulse_2s").mean()),
            "thrust_command_impulse_window": float(data(arm, condition, "thrust_impulse_window").mean()),
            "primary_failures": dict(Counter(row["failure"] for row in items if row["failure"])),
            "simultaneous_violations_at_contact": {
                field: sum(int(row[field]) for row in items if row["timeout"] == "0")
                for field in ["pad", "speed_x", "speed_y", "tilt"]
            }
        }
gains_labels = list(gains[0])[2:]
gain_statistics = {
    weight: {key: float(np.median([float(row[key]) for row in gains if row["weight"] == weight]))
             for key in gains_labels} for weight in sorted({row["weight"] for row in gains}, key=float)
}
contrasts = {arm: paired(arm, "fuel", "drift", "safe") for arm in ("lateral-swap", "vertical-swap", "drift-trained")}
contrasts["fuel_vs_zero_braking"] = paired("fuel", "zero", "drift", "braking_impulse_2s")
(root / "mechanism-summary.json").write_text(json.dumps({
    "trials": len(rows), "summary": summary, "contrasts": contrasts,
    "median_parameters": gain_statistics, "example": {key: example[key] for key in ("run", "seed")}
}, indent=2), encoding="utf-8")

figure, axes = plt.subplots(2, 4, figsize=(11.5, 5.3), layout="constrained")
figure.get_layout_engine().set(wspace=.16, w_pad=.10)
for row, condition in enumerate(("nominal", "drift")):
    for arm, color, label in zip(arms[:2], colors, labels):
        flight = example["cases"][condition][arm]
        frames = flight["frames"]
        time = .05 * np.arange(len(frames))
        axes[row, 0].plot([frame["x"] for frame in frames], [frame["y"] for frame in frames], color=color, label=label)
        for col, key in enumerate(("vx", "vy", "thrustCommand"), start=1):
            axes[row, col].plot(time[1:], [frame[key] for frame in frames[1:]], color=color)
    axes[row, 0].plot([-6, 6], [0, 0], color="black", lw=3)
    axes[row, 0].set(xlabel="Pad offset (m)", ylabel="Altitude (m)", title=f"{condition.capitalize()} path")
    for col, label in enumerate(("Lateral speed (m/s)", "Vertical speed (m/s)", "Thrust command (m/s²)"), start=1):
        axes[row, col].set(xlabel="Time (s)", ylabel=label)
    for axis in axes[row]:
        axis.grid(alpha=.2)
axes[0, 0].legend(frameon=False)
figure.suptitle(f"Paired replay | optimizer run {example['run'] + 1}, test seed {example['seed']}")
figure.savefig(root / "paired-trajectory.pdf")

figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
x = np.arange(len(arms))
bottom = np.zeros(len(arms))
for category, color in zip(failure_labels, ["#3e618d", "#bf4e30", "#45846e", "#9566a4", "#a39259"]):
    current = np.array([100 * summary[arm]["drift"]["primary_failures"].get(category, 0)
                        / len(cells[arm, "drift"]) for arm in arms])
    axes[0].bar(x, current, bottom=bottom, color=color, label=category)
    bottom += current
axes[0].set(xticks=x, xticklabels=labels, ylabel="Share of all drift attempts (%)", title="First violated landing criterion")
axes[0].tick_params(axis="x", rotation=25)
axes[0].legend(fontsize=8, frameon=False)
for index, (arm, color, label) in enumerate(zip(arms[:3], colors, labels)):
    rates = [summary[arm][condition]["safe"] * 100 for condition in conditions]
    axes[1].scatter(np.arange(len(conditions)) + (index - 1) * .13, rates, color=color, label=label)
axes[1].set(ylim=(0, 105), ylabel="Safe landings (%)", title="Drift and two thrust-loss windows",
            xticks=range(len(conditions)), xticklabels=["Nominal", "Drift", "1.2–3.2 s", "8–10 s"])
axes[1].legend(fontsize=8, frameon=False)
figure.savefig(root / "failure-and-timing.pdf")

figure, axes = plt.subplots(2, 4, figsize=(10.5, 5), layout="constrained")
for axis, parameter in zip(axes.flat, gains_labels):
    values = [[float(row[parameter]) for row in gains if row["weight"] == weight] for weight in gain_statistics]
    axis.boxplot(values, tick_labels=list(gain_statistics))
    axis.set(title=parameter.replace("_", " "), xlabel="Fuel penalty")
figure.savefig(root / "controller-parameters.pdf")
print(json.dumps({"contrasts": contrasts, "weights": gain_statistics, "fuel": summary["fuel"]}, indent=2))

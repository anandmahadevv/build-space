"""Build a two-panel vector summary from immutable study output."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
here = Path(__file__).resolve().parent
source = here.parent / "mechanism-evidence"
summary = json.loads((source / "mechanism-summary.json").read_text(encoding="utf-8"))
policies = dict(json.loads((here.parent / "conference-evidence" / "primary-policies.json").read_text()))
parameters = np.array([[entry["policy"] for entry in policies[arm]]
                       for arm in ("zero", "fuel", "drift-trained")])
base = np.median(parameters[0], axis=0)
normalized = np.median(parameters, axis=1) / base
figure, (gains, failure) = plt.subplots(1, 2, figsize=(8.5, 2.8), layout="constrained")
figure.get_layout_engine().set(w_pad=.12, h_pad=.10)
colors = ["#195b9a", "#a64222", "#25785d"]
labels = ["Fuel 0", "Fuel 8", "Fuel 8, drift-trained"]
x = np.arange(8)
for i, (color, label) in enumerate(zip(colors, labels)):
    gains.bar(x + (i - 1) * .23, normalized[i], width=.21, color=color, label=label)
gains.set_xticks(x, [r"$k_x$", r"$k_v$", r"$k_b$", r"$d$", r"$a$", r"$\phi_m$", r"$k_r$", r"$k_\omega$"],
                 fontsize=12)
gains.tick_params(axis="x", pad=5)
gains.set(ylabel="Median / Fuel 0 median", title="A. Parameter comparison", xlim=(-.6, 7.6))
gains.axhline(1, color="#555555", lw=.65, ls="--")
gains.legend(frameon=False, fontsize=8)

arms = ["zero", "fuel", "drift-trained", "lateral-swap", "vertical-swap"]
categories = ["missed pad", "lateral speed", "vertical speed", "tilt", "timeout"]
bottom = np.zeros(len(arms))
for color, reason in zip(["#3e618d", "#b84a2b", "#38866d", "#9566a4", "#857129"], categories):
    fraction = np.array([summary["summary"][arm]["drift"]["primary_failures"].get(reason, 0)
                         for arm in arms]) * 100 / (12 * 160)
    failure.bar(np.arange(len(arms)), fraction, bottom=bottom, label=reason, color=color)
    bottom += fraction
failure.set(xticks=range(5), xticklabels=["Fuel 0", "Fuel 8", "Drift-\ntrained", "Lateral\nswap", "Vertical\nswap"],
            ylabel="Share of all attempts (%)", title="B. First violation at 6 m/s drift")
failure.legend(frameon=False, fontsize=7, ncol=2)
figure.savefig(here / "mechanism.pdf")

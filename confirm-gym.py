"""Validation-selected comparison on fresh Gymnasium scenarios."""
import csv
import importlib.util
import json
from pathlib import Path
from statistics import mean

spec = importlib.util.spec_from_file_location("gym_study", Path(__file__).with_name("run-gym-study.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
study.UPDATES = 40
WEIGHTS = (0, .03, .08, .18, .35, .7)
RUNS = 6
BANK = tuple(range(56000, 56096))
VALIDATION = tuple(range(54000, 54032))
WINDS = (0, 6, 12, 18)
MATCH_BAND = .05


def main():
    env = study.gym.make("LunarLander-v3", enable_wind=True)
    validation = []
    policies = {}
    for weight in WEIGHTS:
        policies[weight] = [study.optimize(env, run + 30, weight) for run in range(RUNS)]
        trials = [study.rollout(env, policy, seed) for policy in policies[weight] for seed in VALIDATION]
        validation.append(dict(weight=weight, safe=mean(t[0] for t in trials), fuel=mean(t[1] for t in trials)))
        print("Validation", validation[-1], flush=True)
    base = validation[0]
    eligible = [arm for arm in validation[1:] if abs(arm["safe"] - base["safe"]) <= MATCH_BAND
                and arm["fuel"] < base["fuel"]]
    selected = min(eligible, key=lambda arm: arm["fuel"])["weight"] if eligible else None
    root = Path(__file__).resolve().parent / "conference-evidence"
    root.mkdir(exist_ok=True)
    (root / "gym-selection.json").write_text(json.dumps(dict(validation=validation, selected=selected,
        match_band=MATCH_BAND, configurations=policies), indent=2), encoding="utf-8")
    with (root / "gym-confirmation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("weight", "run", "seed", "wind", "safe", "fuel", "speed", "offset"))
        for weight in (0,) if selected is None else (0, selected):
            for run, policy in enumerate(policies[weight]):
                for wind in WINDS:
                    for seed in BANK:
                        safe, fuel, speed, offset = study.rollout(env, policy, seed, wind)
                        writer.writerow((weight, run, seed, wind, int(safe), fuel, speed, offset))
    env.close()


if __name__ == "__main__":
    main()

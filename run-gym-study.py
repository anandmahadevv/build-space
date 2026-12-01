"""Independent Box2D check with retuned controllers and an engine-command proxy."""
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean

import gymnasium as gym

ROOT = Path(__file__).resolve().parent
WEIGHTS = (0, 4)
RUNS = 6
UPDATES = 64
TRAIN_CASES = 5
TEST_CASES = 48
CONDITIONS = ((0, 0), (18, 0), (0, 0.5), (18, 0.5))
BASELINE = (0.5, 1, 0.4, 0.55, 0.5, 1, 0.5, 0.5)


def rollout(env, controller, seed, wind=0, dropout=0):
    env.unwrapped.wind_power = wind
    env.unwrapped.turbulence_power = wind / 12
    state, _ = env.reset(seed=seed)
    command_cost = 0
    speed = 0
    for step in range(600):
        x, y, vx, vy, angle, spin, left, right = map(float, state)
        kp, kd, limit, hover, turn, damping, elevation, descent = controller
        target = max(-limit, min(limit, x * kp + vx * kd))
        steer = (target - angle) * turn - spin * damping
        lift = (hover * abs(x) - y) * elevation - vy * descent
        if left or right:
            steer, lift = 0, -vy * descent
        if lift > abs(steer) and lift > .05:
            action = 2
        elif steer < -.05:
            action = 3
        elif steer > .05:
            action = 1
        else:
            action = 0
        command_cost += 1 if action == 2 else .1 if action else 0
        if dropout and 35 <= step < 115 and step % 2 == 0 and action == 2:
            action = 0
        if not (left or right):
            speed = max(0, -vy) * 7.5
        state, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            safe = bool(terminated and reward == 100 and abs(state[0]) <= .2
                        and state[6] and state[7])
            return safe, command_cost, speed, abs(float(state[0]))
    return False, command_cost, speed, abs(float(state[0]))


def optimize(env, run, weight):
    seed = 1801 + 997 * run
    start = 2000 + 64 * run
    rng = random.Random(seed)

    def score(controller):
        results = (rollout(env, controller, start + case) for case in range(TRAIN_CASES))
        return mean(100 * safe - 8 * speed - 60 * distance - weight * fuel
                    for safe, fuel, speed, distance in results)

    current = BASELINE
    best = score(current)
    for step in range(UPDATES):
        scale = .36 / math.sqrt(1 + step / 30)
        candidate = tuple(max(.03, min(4, value * math.exp(rng.uniform(-scale, scale))))
                          for value in current)
        result = score(candidate)
        if result > best:
            current, best = candidate, result
    return current


def main():
    env = gym.make("LunarLander-v3", enable_wind=True)
    rows = []
    summary = []
    for weight in (*WEIGHTS, None):
        by_condition = [[] for _ in CONDITIONS]
        for run in range(1 if weight is None else RUNS):
            policy = BASELINE if weight is None else optimize(env, run, weight)
            for i, (wind, dropout) in enumerate(CONDITIONS):
                tests = []
                for seed in range(45000, 45000 + TEST_CASES):
                    safe, fuel, speed, distance = rollout(env, policy, seed, wind, dropout)
                    tests.append((safe, fuel))
                    rows.append((weight, run, seed, wind, dropout, int(safe), fuel, speed, distance))
                by_condition[i].append((mean(safe for safe, _ in tests),
                                        mean(fuel for _, fuel in tests)))
        for (wind, dropout), results in zip(CONDITIONS, by_condition):
            summary.append(dict(weight=weight, wind=wind, dropout=dropout,
                                safe=mean(row[0] for row in results),
                                fuel=mean(row[1] for row in results),
                                safe_by_run=[row[0] for row in results]))
        print(f"Finished Gymnasium arm {weight}", flush=True)
    env.close()
    with (ROOT / "dist" / "gym-trials.csv").open("w", newline="", encoding="utf-8") as data:
        writer = csv.writer(data)
        writer.writerow(("fuel_weight", "training_run", "test_seed", "wind_power",
                         "dropout_fraction", "safe", "engine_command_cost",
                         "vertical_speed_proxy", "absolute_pad_offset"))
        writer.writerows(rows)
    (ROOT / "dist" / "gym-results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

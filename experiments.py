"""Compare movement and training rewards with matched evaluation settings."""

import csv
from pathlib import Path
from statistics import mean

from agents import QLearningAgent, RandomAgent
from training import Session, evaluate


def trial(seed, slippery, policy, episodes=10000, tests=1000):
    if policy == "random":
        agent = RandomAgent(seed)
    elif policy in ("sparse", "shaped"):
        agent = QLearningAgent(seed)
        Session(agent, seed=seed + 1, learn=True, slippery=slippery,
                shaped=policy == "shaped").run(episodes)
    else:
        raise ValueError("Unknown policy.")
    records = evaluate(agent, tests, seed=10000 + seed, slippery=slippery)
    return [mean(r.outcome == name for r in records)
            for name in ("goal", "hole", "timeout")] + [mean(r.steps for r in records)]


def main():
    path = Path("results/experiments.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ice", "policy", "seed", "goal_rate", "hole_rate", "timeout_rate", "mean_steps"])
        print("Ice        Policy     Goal     Hole    Timeout   Steps")
        for slippery in (False, True):
            ice = "slippery" if slippery else "dry"
            for policy in ("random", "sparse", "shaped"):
                runs = []
                for seed in range(40, 45):
                    row = trial(seed, slippery, policy)
                    runs.append(row)
                    writer.writerow([ice, policy, seed, *row])
                goal, hole, timeout, steps = map(mean, zip(*runs))
                print(f"{ice:10} {policy:7} {goal:8.2%} {hole:8.2%} {timeout:8.2%} {steps:7.2f}")


if __name__ == "__main__":
    main()

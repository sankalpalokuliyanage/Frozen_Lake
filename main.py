"""Train an agent, test it on new ice movements and save the results."""

import argparse
import csv
from dataclasses import astuple
from pathlib import Path

from agents import QLearningAgent, RandomAgent
from training import Session, evaluate
from visualization import report


def save_history(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "epsilon", "steps", "outcome", "reward", "learning_return"])
        writer.writerows(astuple(row) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--no-slip", action="store_true")
    parser.add_argument("--shaped", action="store_true")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--tests", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.08)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=1)
    parser.add_argument("--decay", type=float, default=0.999)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.random and args.shaped:
        parser.error("Reward shaping is for training only.")
    slippery = not args.no_slip
    out = args.out or Path("results/random" if args.random else "results/learned")
    out.mkdir(parents=True, exist_ok=True)
    history = []
    try:
        if args.random:
            agent = RandomAgent(args.seed)
        else:
            agent = QLearningAgent(args.seed, args.alpha, args.gamma)
            session = Session(agent, seed=args.seed + 1, slippery=slippery, learn=True,
                              shaped=args.shaped, limit=args.limit,
                              epsilon=args.epsilon, decay=args.decay)
            history = session.run(args.episodes)
        tests = evaluate(agent, args.tests, slippery=slippery,
                         seed=args.seed + 10000, limit=args.limit)
    except ValueError as exc:
        parser.error(str(exc))
    if history:
        report(out / "report.svg", agent, history, tests, slippery, args.shaped)
        save_history(out / "training.csv", history)
        with (out / "q_table.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["state", "up", "down", "left", "right"])
            writer.writerows([i, *row] for i, row in enumerate(agent.q))
    save_history(out / "evaluation.csv", tests)
    wins = sum(t.reward for t in tests)
    holes = sum(t.outcome == "hole" for t in tests)
    print(f"Goals {wins}/{len(tests)} ({wins/len(tests):.1%}), holes {holes}, "
          f"timeouts {len(tests)-wins-holes}. Files: {out}")


if __name__ == "__main__":
    main()

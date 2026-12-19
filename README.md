# Frozen Lake · Learning to move on slippery ice

**Why would a robot facing a lake choose to walk into the left edge?**

Look at the arrow in the top-left tile. The goal is down and to the right. Yet after 10,000 practice runs, our robot prefers **Left**. Try that move yourself and see where the ice takes you.

![Frozen Lake policy and training success. The seed 42 policy reaches the goal on 73.7% of 1,000 test walks.](docs/report.svg)

[Play by hand](#play-by-hand) · [Interactive lab](#interactive-lab) · [Training](#train-from-the-terminal) · [Experiments](#what-the-experiments-show) · [Tests](#tests)

## Play by hand

Use Python 3.10 or newer. The project uses the Python standard library. The optional GUI needs Tkinter and a desktop display. On Debian or Ubuntu, the Tkinter package is `python3-tk`.

```bash
git clone https://github.com/sankalpalokuliyanage/Frozen_Lake.git
cd Frozen_Lake
python environment.py --seed 42
```

Press **D** and Enter. In this example you choose Right, slide Down and land on tile 4. Press R to reset the board or Q to quit. Use W, A, S and D to move. Run `python environment.py --no-slip` to try the same board with predictable movement.

```text
   Lake             State IDs

 R . . .          0   1   2   3
 . H . H          4   5   6   7
 . . . H          8   9  10  11
 H . . G         12  13  14  15
```

- **R** starts on 0. Ordinary ice and blocked moves earn zero.
- **H** ends the trip with zero reward. **G** ends it with one point.
- Training and testing stop a walk after 100 moves by default. A timeout counts as an unsuccessful attempt.
- With slipping off, try **Down, Down, Right, Right, Down, Right** to reach the goal in six moves.

### Why Left can work

On slippery ice, the chosen direction and its two perpendicular directions each have probability 1/3. A move over an edge leaves the robot in place. Those outcomes still count.

| Choice at tile 0 | Possible destinations | What happens |
| --- | --- | --- |
| Left | 0, 0, 4 | Two chances to stay, one to go down |
| Right | 1, 0, 4 | Three different destinations |

Tile 1 sits directly above a hole. Choosing Left avoids entering 1 on this turn. At tile 4, Left also avoids a direct slip into hole 5. An arrow points to the **command** the agent prefers. The route can change on every run.

## Interactive lab

```bash
python simulator.py
```

1. In **Learn**, press **One move**. Compare **Chosen** with **Actual** and read the old and new state IDs. An edge can block the actual direction.
2. Press **Run** to train continuously. Adjust the delay or pause to inspect the four estimates at the current tile. Each safe tile shows its highest estimate and an arrow, or a tie.
3. **Train 10,000 from scratch** clears the old table, trains a fresh agent, then selects **Greedy test**. Click **Run** to follow the frozen policy. Run again for another walk.
4. Choose **Random** for a baseline. Test and Random stop after each walk. Switching modes restarts the walk. Returning to Learn keeps the training table.
5. Toggle **Slippery ice** or **Shaped training rewards** to begin a fresh experiment. Either change resets learning.

The goal percentage uses up to 100 completed walks in the current session. The GUI uses memory only. Use the terminal for files and larger evaluations.

## How the notebook changes

[agents.py](agents.py) has two policies. Random chooses each of four commands with equal probability. Q-learning has 16 rows of four estimates in the order Up, Down, Left, Right. It explores randomly with probability epsilon and otherwise samples uniformly among the highest estimates.

Imagine choosing Right on 0 and landing on 4. The robot updates **Q(0, Right)**, even though the ice moved it Down. That is how it learns the consequences of each command.

```python
target = reward
if not done:
    target += gamma * max(q[next_state])
q[state][chosen] += alpha * (target - q[state][chosen])
```

For example, if the best estimate on tile 4 is 0.5, the target is 0 + 0.99 × 0.5 = 0.495. An old estimate of zero moves to 0.0396 with alpha 0.08. The next attempt may land somewhere else. Repeated updates estimate the discounted return across these outcomes.

A hole ends all future chances of collecting the goal reward, even though both a safe step and a hole give zero. A time limit cuts off a walk without turning a safe tile into a terminal state, so its final update can still use the next estimate.

## Train from the terminal

```bash
python main.py --random
python main.py
python main.py --no-slip --out results/dry
python main.py --shaped --out results/shaped
python experiments.py
```

The default run uses seed 42, 10,000 training episodes and 1,000 evaluation episodes. Alpha is 0.08 and gamma is 0.99. Epsilon starts at 1.0 and is multiplied by 0.999 after each episode down to 0.05. Test runs disable exploration and learning. The policy and ice have separate random generators. Evaluation uses fresh streams. Use `python main.py --help` for all options.

| Output | What to look for |
| --- | --- |
| `results/learned/report.svg` | Open in a browser for the learned policy and training success curve |
| `results/learned/q_table.csv` | Four estimates per tile. Terminal rows stay zero |
| `results/learned/training.csv` | Steps, exploration, outcome, raw reward and sum of training signals |
| `results/learned/evaluation.csv` | One row per frozen test walk |
| `results/random/evaluation.csv` | Random baseline |
| `results/experiments.csv` | Per-seed comparisons for all six settings |

The graph groups training episodes into consecutive blocks. The percentages above it use separate evaluation walks. A Q-value includes discounting and can differ from the observed success rate. Choose a new `--out` folder to keep earlier reports.

## What the experiments show

Each row combines seeds 40–44 with 1,000 evaluation walks per seed. Each learned policy trained for 10,000 episodes per seed. The test used the same movement setting as training and the original goal reward throughout. [See the recorded runs](docs/experiments.csv).

| Ice | Policy | Goal | Hole | Timeout | Mean moves |
| --- | --- | ---: | ---: | ---: | ---: |
| No slip | Random | 1.38% | 98.62% | 0% | 7.74 |
| No slip | Q-learning, sparse | 100% | 0% | 0% | 6.00 |
| No slip | Q-learning, shaped | 100% | 0% | 0% | 6.00 |
| Slippery | Random | 1.44% | 98.56% | 0% | 7.88 |
| Slippery | Q-learning, sparse | 73.56% | 15.86% | 10.58% | 44.78 |
| Slippery | Q-learning, shaped | 71.80% | 17.56% | 10.64% | 45.05 |

Shaping gives +1 for the goal, −1 for a hole and −0.01 for each ordinary or blocked move during training. It changes the objective by adding a cost for waiting. Four slippery seeds produced identical outcome totals under both reward settings. On seed 43, success went from 72.7% to 63.9%. That single seed accounts for the difference in averages. More seeds would help determine how often the gap repeats.

**Try a new question.** How many timeouts disappear if the robot has more time? Run `python main.py --limit 200 --out results/long`. This option changes both training and evaluation limits. To isolate the test limit, call `evaluate` twice on one trained agent with different limits.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover movement, boundaries, all four holes, reset, reproducibility, intended-action credit, terminal updates, timeouts, frozen evaluation, experiments, SVG output and GUI controls. The GUI test uses a hidden window and skips when a display is unavailable.

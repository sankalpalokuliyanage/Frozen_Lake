"""Portable SVG dashboard for a trained policy and its measured outcomes."""

from environment import FrozenLakeEnvironment as Lake

NAVY = "#081928"
PANEL = "#102b41"
WHITE = "#f1faff"
MUTED = "#b2cce0"
MINT = "#68efcf"
GOLD = "#ffcf75"
PINK = "#ff938f"
ARROWS = "↑↓←→"


def tile(state, agent):
    if state in Lake.HOLES:
        return "#572c43", "Hole", PINK
    if state == Lake.GOAL:
        return "#79501e", "Goal", GOLD
    if agent is None:
        return "#204967", "", WHITE
    best = agent.best_actions(state)
    value = max(agent.q[state])
    t = min(1, max(0, value))
    color = f"#1a{int(62 + 62*t):02x}{int(98 + 40*t):02x}"
    return color, ARROWS[best[0]] if len(best) == 1 else "tie", WHITE


def rates(history, bins=100):
    size = (len(history) + bins - 1) // bins
    for i in range(0, len(history), size):
        group = history[i:i+size]
        yield sum(e.reward for e in group) / len(group)


def report(path, agent, history, tests, slippery, shaped):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="620" viewBox="0 0 1080 620">']

    def box(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{color}"/>')

    def text(x, y, label, size=17, color=WHITE, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="sans-serif" '
                   f'font-size="{size}" text-anchor="{anchor}">{label}</text>')

    box(0, 0, 1080, 620, NAVY)
    text(36, 49, "Frozen Lake", 31)
    ice = "Slippery" if slippery else "No slip"
    signal = "Shaped" if shaped else "Sparse"
    text(1044, 46, f"{ice}   /   {signal} rewards   /   {len(history):,} training episodes", 18, MINT, "end")
    text(36, 101, "Learned policy", 22)
    for state in range(Lake.num_states):
        row, col = divmod(state, 4)
        x, y = 36 + col*109, 125 + row*109
        color, label, fg = tile(state, agent)
        box(x, y, 101, 101, color)
        text(x+10, y+20, state if state else "0  START", 13, MUTED)
        if state in Lake.HOLES or state == Lake.GOAL:
            text(x+50, y+60, label, 21, fg, "middle")
        else:
            text(x+50, y+55, label, 28, fg, "middle")
            text(x+50, y+85, f"{max(agent.q[state]):.3f}", 16, WHITE, "middle")
    text(36, 588, "Intended direction and highest Q-value", 16, MUTED)

    text(504, 101, f"Evaluation   /   {len(tests):,} episodes", 22)
    for i, (name, color) in enumerate([("goal", MINT), ("hole", PINK), ("timeout", GOLD)]):
        x = 504 + i*182
        box(x, 125, 174, 103, PANEL)
        count = sum(t.outcome == name for t in tests)
        text(x+14, 159, name.title(), 17, MUTED)
        text(x+14, 204, f"{count/len(tests):.1%}", 31, color)
    text(504, 282, "Training success rate", 22)
    for p in (0, 25, 50, 75, 100):
        y = 516 - p*2
        text(553, y+5, f"{p}%", 14, MUTED, "end")
        svg.append(f'<path d="M566 {y} H1038" stroke="#36526b"/>')
    values = list(rates(history))
    points = " ".join(f"{566+472*i/max(1,len(values)-1):.2f},{516-200*v:.2f}"
                      for i, v in enumerate(values))
    svg.append(f'<polyline points="{points}" fill="none" stroke="{MINT}" stroke-width="3"/>')
    if len(values) == 1:
        svg.append(f'<circle cx="566" cy="{516-200*values[0]}" r="4" fill="{MINT}"/>')
    text(566, 545, "Start", 15, MUTED)
    text(1038, 545, f"Episode {len(history):,}", 15, MUTED, "end")
    text(504, 588, f"Goals per block of up to {(len(history)+99)//100} training episodes", 16, MUTED)
    path.write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")

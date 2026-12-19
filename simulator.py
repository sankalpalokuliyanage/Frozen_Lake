"""Interactive Frozen Lake lab. Start with python simulator.py."""

import tkinter as tk
from tkinter import ttk
from copy import deepcopy

from agents import QLearningAgent, RandomAgent
from training import Session
from visualization import ARROWS, GOLD, MINT, MUTED, NAVY, PANEL, WHITE, tile

NAMES = ("Up", "Down", "Left", "Right")


class Lab:
    def __init__(self, root):
        self.root = root
        root.title("Frozen Lake  /  Policy lab")
        root.configure(bg=NAVY)
        self.timer = None
        self.batch_left = 0
        self.slip = tk.BooleanVar(root, True)
        self.shaped = tk.BooleanVar(root, False)
        self.mode = tk.StringVar(root, "Learn")
        self.delay = tk.IntVar(root, 220)
        self.canvas = tk.Canvas(root, width=524, height=628, bg=NAVY, highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=14)
        panel = tk.Frame(root, bg=PANEL, padx=18, pady=12)
        panel.grid(row=0, column=1, padx=12, pady=12, sticky="ns")

        def label(value, size=11, color=WHITE):
            item = tk.Label(panel, text=value, bg=PANEL, fg=color, justify="left",
                            font=("Segoe UI", size, "bold"))
            item.pack(anchor="w", pady=3)
            return item

        label("FROZEN LAKE", 19, MINT)
        select = ttk.Combobox(panel, textvariable=self.mode, state="readonly",
                              values=("Learn", "Greedy test", "Random"), width=29)
        select.pack(fill="x", pady=6)
        select.bind("<<ComboboxSelected>>", lambda _: self.switch())
        label("Changing either setting resets training", 9, MUTED)
        for title, var in (("Slippery ice", self.slip), ("Shaped training rewards", self.shaped)):
            tk.Checkbutton(panel, text=title, variable=var, command=self.reset, bg=PANEL,
                           fg=WHITE, selectcolor=NAVY, activebackground=PANEL,
                           activeforeground=MINT).pack(anchor="w")
        self.stats = label("", 11)
        self.motion = label("", 12, GOLD)
        self.result = label("", 11, MINT)
        self.play = ttk.Button(panel, text="Run", command=self.toggle)
        self.play.pack(fill="x", pady=3)
        for title, callback in (("One move", self.single), ("Restart walk", self.restart),
                                ("Train 10,000 from scratch", self.batch), ("Reset learning", self.reset)):
            ttk.Button(panel, text=title, command=callback).pack(fill="x", pady=3)
        label("Delay per move (ms)", 10, MUTED)
        tk.Scale(panel, from_=20, to=800, orient="horizontal", variable=self.delay,
                 fg=WHITE, bg=PANEL, highlightthickness=0, troughcolor=NAVY).pack(fill="x")
        self.values = label("", 10, MUTED)
        self.reset()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = None
        self.batch_left = 0
        self.play.config(text="Run")

    def reset(self):
        self.pause()
        self.training = Session(QLearningAgent(42), learn=True, seed=43,
                                slippery=self.slip.get(), shaped=self.shaped.get())
        self.mode.set("Learn")
        self.switch()

    def switch(self):
        self.pause()
        if self.mode.get() == "Learn":
            self.session = self.training
        else:
            agent = RandomAgent() if self.mode.get() == "Random" else deepcopy(self.training.agent)
            agent.rng.seed(10042)
            self.session = Session(agent, slippery=self.slip.get(), seed=10043)
        self.restart()

    def restart(self):
        self.pause()
        self.session.begin()
        self.motion.config(text="Chosen     —\nActual       —")
        self.result.config(text="Ready")
        self.draw()

    def batch(self):
        self.reset()
        self.batch_left = 10000
        self.play.config(text="Stop training")
        self.chunk()

    def chunk(self):
        self.timer = None
        self.training.run(250)
        self.batch_left -= 250
        if self.batch_left:
            self.result.config(text=f"Training   {len(self.training.history):,} / 10,000")
            self.draw()
            self.timer = self.root.after(1, self.chunk)
        else:
            self.mode.set("Greedy test")
            self.switch()

    def advance(self):
        old, chosen, actual, nxt, reward = self.session.advance()
        self.motion.config(text=f"Chosen     {ARROWS[chosen]}  {NAMES[chosen]}\n"
                                f"Actual       {ARROWS[actual]}  {NAMES[actual]}")
        result = self.session.outcome or ("edge" if old == nxt else "moving")
        self.result.config(text=f"{old} → {nxt}    {result}    reward {reward}")
        self.draw()

    def single(self):
        self.pause()
        self.advance()

    def toggle(self):
        if self.timer is None:
            self.play.config(text="Pause")
            self.tick()
        else:
            self.pause()

    def tick(self):
        self.timer = None
        self.advance()
        if self.session.outcome and not self.session.learn:
            self.pause()
        else:
            self.timer = self.root.after(self.delay.get(), self.tick)

    def draw(self):
        board = self.canvas
        board.delete("all")
        session = self.session
        pos = session.env.state
        agent = session.agent if isinstance(session.agent, QLearningAgent) else None

        def text(x, y, message, size, color=WHITE):
            board.create_text(x, y, text=message, fill=color, font=("Segoe UI", size, "bold"))

        text(262, 32, "Slippery ice" if self.slip.get() else "No slip", 18, MINT)
        for s in range(16):
            r, c = divmod(s, 4)
            x, y = 73 + 126*c, 128 + 126*r
            bg, label, color = tile(s, agent)
            board.create_rectangle(x-58, y-58, x+58, y+58, fill=bg,
                                   outline=MINT if s == pos else bg, width=3)
            text(x-40, y-39, str(s), 10, MUTED)
            text(x, y, label, 17 if len(label) > 1 else 24, color)
            if agent and s not in session.env.HOLES and s != session.env.GOAL:
                text(x, y+38, f"{max(agent.q[s]):.3f}", 11)
            if s == pos:
                board.create_oval(x+16, y-53, x+50, y-19, fill=MINT, outline="")
                text(x+33, y-36, "R", 13, NAVY)
        text(262, 594, "R = robot     /     Arrow = intended move     /     Number = best Q"
             if agent else "R = robot    /    Each direction has a 25% chance", 11, MUTED)
        recent = session.history[-100:]
        rate = f"{sum(e.reward for e in recent)/len(recent):.0%}" if recent else "—"
        epsilon = f"{session.epsilon:.3f}" if agent else "n/a"
        self.stats.config(text=f"Training episodes   {len(self.training.history):,}\n"
                          f"Last {len(recent)} in mode   {rate} goals\n"
                          f"Step   {session.steps}/100      Epsilon   {epsilon}")
        if agent:
            up, down, left, right = agent.q[pos]
            self.values.config(text=f"State {pos}    /    Q-values\nUp {up:.3f}     Down {down:.3f}\n"
                               f"Left {left:.3f}    Right {right:.3f}")
        else:
            self.values.config(text="Random policy")


if __name__ == "__main__":
    window = tk.Tk()
    Lab(window)
    window.mainloop()

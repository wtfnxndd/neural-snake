"""Watch the trained network play, with its inputs and chosen move shown live.

Usage:  python play.py            (uses model_vision.npz)
        python play.py --model model_basic.npz
        python play.py --speed 30 (frames per second)
Keys:   Space = pause, R = restart, Esc = quit
"""
import argparse
import tkinter as tk

import numpy as np

from network import QNetwork
from snake_env import ACTION_NAMES, STATE_NAMES, VISION_NAMES, SnakeGame

CELL = 22
BG, GRID, SNAKE, HEAD, FOOD = "#0d1414", "#162222", "#1fa595", "#e6fffb", "#ff5a6a"
ON, OFF, TEXT = "#2dd4bf", "#2a3a3a", "#9ab"


class Viewer:
    def __init__(self, model, speed):
        self.net = QNetwork.load(model)
        vision = self.net.W1.shape[0] > len(STATE_NAMES)
        self.env = SnakeGame(vision=vision)
        self.names = STATE_NAMES + (VISION_NAMES if vision else [])
        self.delay = int(1000 / speed)
        self.paused = False
        self.best = 0

        self.root = tk.Tk()
        self.root.title("Neural network plays Snake")
        board_w, board_h = self.env.w * CELL, self.env.h * CELL
        self.canvas = tk.Canvas(self.root, width=board_w + 360, height=board_h + 50,
                                bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.board_w, self.board_h = board_w, board_h
        self.root.bind("<space>", lambda e: self.toggle_pause())
        self.root.bind("r", lambda e: self.restart())
        self.root.bind("<Escape>", lambda e: self.root.destroy())

        self.state = self.env.reset()
        self.tick()
        self.root.mainloop()

    def toggle_pause(self):
        self.paused = not self.paused

    def restart(self):
        self.state = self.env.reset()

    def tick(self):
        if not self.paused:
            q = self.net.predict(self.state)[0]
            action = int(np.argmax(q))  # no randomness when playing
            self.draw(q, action)
            self.state, _, done = self.env.step(action)
            if done:
                self.best = max(self.best, self.env.score)
                self.state = self.env.reset()
        self.root.after(self.delay, self.tick)

    def draw(self, q, action):
        c, env = self.canvas, self.env
        c.delete("all")
        ox, oy = 10, 40
        c.create_text(ox, 20, anchor="w", fill="#fff", font=("Segoe UI", 14, "bold"),
                      text=f"score {env.score}    best {self.best}")
        c.create_rectangle(ox, oy, ox + self.board_w, oy + self.board_h, fill=GRID, outline="")
        fx, fy = env.food
        c.create_oval(ox + fx * CELL + 4, oy + fy * CELL + 4,
                      ox + (fx + 1) * CELL - 4, oy + (fy + 1) * CELL - 4, fill=FOOD, outline="")
        for i, (x, y) in enumerate(env.snake):
            c.create_rectangle(ox + x * CELL + 1, oy + y * CELL + 1,
                               ox + (x + 1) * CELL - 1, oy + (y + 1) * CELL - 1,
                               fill=HEAD if i == 0 else SNAKE, outline="")

        # Network panel: 11 inputs -> 3 outputs
        px = ox + self.board_w + 30
        c.create_text(px, 20, anchor="w", fill=TEXT,
                      text=f"{len(self.names)} > 64 > 3, NumPy only")
        gap = (self.board_h - 20) / len(self.names)
        for i, name in enumerate(self.names):
            y = oy + 10 + i * gap
            value = self.state[i]
            on = value > 0.5
            if name.startswith("space"):
                name = f"{name} {value:.0%}"
            c.create_text(px + 120, y, anchor="e", fill="#fff" if on else TEXT, text=name)
            c.create_oval(px + 128, y - 7, px + 142, y + 7, fill=ON if on else BG,
                          outline=ON if on else OFF)
            for j in range(3):
                if on:
                    c.create_line(px + 142, y, px + 260, oy + 110 + j * 120,
                                  fill=ON if j == action else OFF)
        for j, name in enumerate(ACTION_NAMES):
            y = oy + 110 + j * 120
            chosen = j == action
            r = 12 if chosen else 9
            c.create_oval(px + 260 - r, y - r, px + 260 + r, y + r,
                          fill=ON if chosen else BG, outline=ON)
            c.create_text(px + 280, y - 8, anchor="w", fill="#fff" if chosen else TEXT, text=name)
            c.create_text(px + 280, y + 8, anchor="w", fill=TEXT, text=f"Q = {q[j]:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="model_vision.npz")
    p.add_argument("--speed", type=int, default=15)
    args = p.parse_args()
    Viewer(args.model, args.speed)

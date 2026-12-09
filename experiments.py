"""Run every experiment with several random seeds and compare the results.

Experiment 1, what the snake can see (inputs):
    basic   11 inputs (danger next to the head, direction, food direction)
    vision  18 inputs (adds free space after each move, and where the tail is)
    grid    60 inputs (basic + a 7 x 7 grid of walls and body around the head)

Experiment 2, how it learns (all with the 11 basic inputs):
    basic         replay memory + Adam (the standard setup)
    no_replay     learns only from each move as it happens
    target_net    targets come from a frozen copy refreshed every 500 steps
    sgd           plain gradient descent instead of Adam

Usage:  python experiments.py --seeds 3 --games 400   (about 15 minutes, uses every CPU core)
Saves results.csv, chart_inputs.svg, chart_learning.svg, and for each variant the
best-testing network as model_<variant>.npz.
"""
import argparse
import os
import shutil
from multiprocessing import Pool

import numpy as np

from network import QNetwork
from snake_env import SnakeGame
from train import train

VARIANTS = {
    "basic":      dict(inputs="basic"),
    "vision":     dict(inputs="vision"),
    "grid":       dict(inputs="grid"),
    "no_replay":  dict(inputs="basic", replay=False),
    "target_net": dict(inputs="basic", target_every=500),
    "sgd":        dict(inputs="basic", optimizer="sgd", lr=1e-2),
}
GROUPS = {
    "inputs":   ["basic", "vision", "grid"],
    "learning": ["basic", "no_replay", "target_net", "sgd"],
}
LABELS = {
    "basic": "basic (11 inputs)", "vision": "vision (18 inputs)", "grid": "7 x 7 grid (60 inputs)",
    "no_replay": "no replay memory", "target_net": "target network", "sgd": "plain gradient descent",
}
COLOURS = {"basic": "#1c1916", "vision": "#b34a24", "grid": "#d98b4e",
           "no_replay": "#b34a24", "target_net": "#5b7a3a", "sgd": "#d98b4e"}
TEST_GAMES = 50


def test_network(path, inputs):
    """Play TEST_GAMES new games with no random moves. Returns the scores."""
    net, scores = QNetwork.load(path), []
    for g in range(TEST_GAMES):
        env = SnakeGame(seed=10_000 + g, inputs=inputs)
        state, done = env.reset(), False
        while not done:
            state, _, done = env.step(int(np.argmax(net.predict(state)[0])))
        scores.append(env.score)
    return scores


def run(job):
    variant, seed, games = job
    cfg = VARIANTS[variant]
    model = f"runs/model_{variant}_seed{seed}.npz"
    scores = train(games=games, seed=seed, out=model, quiet=True, tag=variant, **cfg)
    test = test_network(model, cfg["inputs"])
    print(f"{variant:10s} seed {seed}: last 100 training {np.mean(scores[-100:]):5.1f}, "
          f"test average {np.mean(test):5.1f}", flush=True)
    return variant, seed, scores, test


def smooth(scores, k=20):
    return np.array([np.mean(scores[max(0, i - k + 1):i + 1]) for i in range(len(scores))])


def chart(curves, names, title, path):
    """Line chart in the project's cream-and-rust style: mean over seeds, shaded min to max."""
    W, H, pad, left = 780, 420, 50, 60
    n = len(curves[names[0]][0])
    top = max(np.max(np.array(curves[v])) for v in names)
    top = int(np.ceil(top / 10) * 10)

    def px(i, v):
        return left + i * (W - left - pad) / (n - 1), H - pad - v * (H - 2 * pad - 30) / top

    body = ""
    for k in range(0, top + 1, 10 if top <= 80 else 20):
        _, y = px(0, k)
        body += (f'<line x1="{left}" y1="{y:.1f}" x2="{W - pad}" y2="{y:.1f}" stroke="#e4d7c8"/>'
                 f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{k}</text>')
    for g in range(0, n + 1, 100):
        x, _ = px(min(g, n - 1), 0)
        body += f'<text x="{x:.1f}" y="{H - pad + 20}" text-anchor="middle">{g}</text>'
    for li, v in enumerate(names):
        runs = np.array(curves[v])
        mean, lo, hi = runs.mean(0), runs.min(0), runs.max(0)
        band = [px(i, y) for i, y in enumerate(hi)] + [px(i, y) for i, y in reversed(list(enumerate(lo)))]
        body += (f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in band)}" '
                 f'fill="{COLOURS[v]}" opacity="0.12"/>')
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (px(i, y) for i, y in enumerate(mean)))
        body += f'<polyline points="{pts}" fill="none" stroke="{COLOURS[v]}" stroke-width="2.5"/>'
        ly = 62 + li * 20
        body += (f'<rect x="{left + 12}" y="{ly - 6}" width="16" height="4" fill="{COLOURS[v]}"/>'
                 f'<text x="{left + 36}" y="{ly}" fill="#1c1916">{LABELS[v]}</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Consolas, monospace" font-size="12" fill="#7b6d62">
<rect width="{W}" height="{H}" rx="12" fill="#fbf7f1" stroke="#e4d7c8"/>
<text x="{left}" y="34" font-family="Segoe UI, sans-serif" font-size="16" font-weight="700" fill="#1c1916">{title}</text>
{body}
<text x="{(W + left) / 2}" y="{H - 12}" text-anchor="middle">game</text>
<text x="18" y="{H / 2}" transform="rotate(-90 18 {H / 2})" text-anchor="middle">apples per game (20-game average)</text>
</svg>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--games", type=int, default=400)
    args = p.parse_args()
    os.makedirs("runs", exist_ok=True)

    # slowest variants first so the CPU cores stay busy
    order = ["vision", "grid", "basic", "no_replay", "target_net", "sgd"]
    jobs = [(v, s, args.games) for v in order for s in range(args.seeds)]
    with Pool(min(len(jobs), os.cpu_count() or 4)) as pool:
        results = pool.map(run, jobs)

    curves = {v: [] for v in VARIANTS}
    rows = ["variant,seed,best_training_game,last_100_training_average,test_average,test_best"]
    summary = {}
    for variant, seed, scores, test in sorted(results):
        curves[variant].append(smooth(scores))
        rows.append(f"{variant},{seed},{max(scores)},{np.mean(scores[-100:]):.1f},"
                    f"{np.mean(test):.1f},{max(test)}")
        summary.setdefault(variant, []).append((np.mean(scores[-100:]), np.mean(test), max(test), seed))
    with open("results.csv", "w") as f:
        f.write("\n".join(rows) + "\n")

    chart(curves, GROUPS["inputs"], "What the snake can see", "chart_inputs.svg")
    chart(curves, GROUPS["learning"], "How the snake learns (11 basic inputs)", "chart_learning.svg")

    print(f"\n{'variant':12s}{'train (last 100)':>18s}{'test average':>15s}{'test best':>11s}{'spread':>16s}")
    for v in order:
        r = summary[v]
        tests = [x[1] for x in r]
        print(f"{v:12s}{np.mean([x[0] for x in r]):18.1f}{np.mean(tests):15.1f}"
              f"{max(x[2] for x in r):11d}   {min(tests):5.1f} to {max(tests):5.1f}")
        # keep the best-testing seed as the model the viewer uses
        best_seed = max(r, key=lambda x: x[1])[3]
        shutil.copy(f"runs/model_{v}_seed{best_seed}.npz", f"model_{v}.npz")
    print("\nSaved results.csv, chart_inputs.svg, chart_learning.svg and model_<variant>.npz files")

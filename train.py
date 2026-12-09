"""Train the network to play Snake with Q-learning.

Q-learning target:  y = r + gamma * max_a' Q(s', a')   (y = r when the game ends)
Move choice:        a = argmax_a Q(s, a) with probability 1 - epsilon, otherwise random

Usage:  python train.py --games 400
        python train.py --games 400 --vision   (18 inputs instead of 11)
        python train.py --games 400 --grid     (60 inputs: a 7 x 7 grid around the head)
Saves model_basic.npz or model_vision.npz (the network with the best 20-game average), a scores CSV and a chart.
"""
import argparse
import random
from collections import deque

import numpy as np

from network import QNetwork, gradient_check
from snake_env import SnakeGame


class Agent:
    def __init__(self, n_in=11, gamma=0.9, lr=1e-3, memory_size=100_000, batch_size=1000, seed=0,
                 optimizer="adam", replay=True, target_every=0):
        """replay: relearn from past moves after each game.
        target_every: if > 0, targets come from a frozen copy of the network that is
        refreshed every this many training steps (a "target network")."""
        self.net = QNetwork(n_in=n_in, lr=lr, seed=seed, optimizer=optimizer)
        self.replay, self.target_every, self.steps = replay, target_every, 0
        self.target = None
        if target_every:
            self.target = QNetwork(n_in=n_in, seed=seed)
            self.target.copy_weights_from(self.net)
        self.gamma = gamma
        self.memory = deque(maxlen=memory_size)
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def epsilon(self, game_no):
        # Mostly random at first, then less and less random until game 80.
        return max(0.0, 0.8 - game_no / 100)

    def act(self, state, game_no):
        if self.rng.random() < self.epsilon(game_no):
            return self.rng.randrange(3)
        return int(np.argmax(self.net.predict(state)[0]))

    def learn(self, states, actions, rewards, next_states, dones):
        q_next = (self.target or self.net).predict(next_states).max(axis=1)
        targets = rewards + self.gamma * q_next * (1 - dones)
        loss = self.net.train_step(states, actions, targets)
        self.steps += 1
        if self.target_every and self.steps % self.target_every == 0:
            self.target.copy_weights_from(self.net)
        return loss

    def learn_one(self, s, a, r, s2, done):
        """Learn from the move just made (short-term memory)."""
        self.memory.append((s, a, r, s2, done))
        return self.learn(s[None], np.array([a]), np.array([r], float),
                          s2[None], np.array([float(done)]))

    def learn_replay(self):
        """After each game, relearn from a random batch of past moves (long-term memory)."""
        if not self.replay:
            return 0.0
        n = min(len(self.memory), self.batch_size)
        batch = self.rng.sample(self.memory, n)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return self.learn(s, a, r.astype(float), s2, d.astype(float))


def save_chart(scores, path):
    """Draw the 'score per game while training' chart as an SVG, with no extra libraries."""
    W, H, pad = 720, 360, 50
    n, top = len(scores), max(5, max(scores))
    avg = [np.mean(scores[max(0, i - 19):i + 1]) for i in range(n)]

    def px(i, v):
        return pad + i * (W - 2 * pad) / max(1, n - 1), H - pad - v * (H - 2 * pad) / top

    def line(vals, colour, width, opacity):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (px(i, v) for i, v in enumerate(vals)))
        return (f'<polyline points="{pts}" fill="none" stroke="{colour}" '
                f'stroke-width="{width}" opacity="{opacity}"/>')

    grid = ""
    for k in range(0, top + 1, max(1, top // 5)):
        _, y = px(0, k)
        grid += (f'<line x1="{pad}" y1="{y:.1f}" x2="{W - pad}" y2="{y:.1f}" stroke="#2a3a3a"/>'
                 f'<text x="{pad - 8}" y="{y + 4:.1f}" text-anchor="end">{k}</text>')
    for g in range(0, n + 1, max(1, n // 4)):
        x, _ = px(g, 0)
        grid += f'<text x="{x:.1f}" y="{H - pad + 20}" text-anchor="middle">{g}</text>'

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12" fill="#9ab">
<rect width="{W}" height="{H}" rx="10" fill="#101818"/>
<text x="{pad}" y="28" font-size="15" fill="#fff">score per game while training</text>
<text x="{W - pad}" y="28" text-anchor="end">best game: {max(scores)}</text>
{grid}
{line(scores, "#2dd4bf", 1, 0.45)}
{line(avg, "#2dd4bf", 3, 1)}
<text x="{W / 2}" y="{H - 10}" text-anchor="middle">game</text>
<text x="15" y="{H / 2}" transform="rotate(-90 15 {H / 2})" text-anchor="middle">apples eaten</text>
</svg>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def train(games=400, seed=0, vision=False, out=None, quiet=False, inputs=None,
          optimizer="adam", lr=1e-3, replay=True, target_every=0, tag=None):
    np.random.seed(seed)
    inputs = inputs or ("vision" if vision else "basic")
    tag = tag or inputs
    out = out or f"model_{tag}.npz"
    env = SnakeGame(seed=seed, inputs=inputs)
    agent = Agent(n_in=len(env.get_state()), seed=seed, optimizer=optimizer, lr=lr,
                  replay=replay, target_every=target_every)
    scores, best, best_avg = [], 0, -1.0

    for game_no in range(games):
        state, done = env.reset(), False
        while not done:
            action = agent.act(state, game_no)
            next_state, reward, done = env.step(action)
            agent.learn_one(state, action, reward, next_state, done)
            state = next_state
        agent.learn_replay()

        scores.append(env.score)
        best = max(best, env.score)
        # Keep the network with the best 20-game average, counting only games played
        # without random moves, so one lucky game can't decide which network is saved.
        if agent.epsilon(game_no - 19) == 0:
            avg = np.mean(scores[-20:])
            if avg > best_avg:
                best_avg = avg
                agent.net.save(out)
        if not quiet and (game_no + 1) % 20 == 0:
            recent = np.mean(scores[-20:])
            print(f"game {game_no + 1:4d} | score {env.score:3d} | "
                  f"average of last 20 {recent:5.1f} | best {best}")

    if best_avg < 0:  # too few games to judge: keep the final network
        agent.net.save(out)
    if not quiet:
        with open(f"scores_{tag}.csv", "w") as f:
            f.write("game,score\n" + "".join(f"{i + 1},{s}\n" for i, s in enumerate(scores)))
        save_chart(scores, f"training_chart_{tag}.svg")
        print(f"\nBest game: {best}. Best 20-game average: {best_avg:.1f}. Saved {out}, scores_{tag}.csv and training_chart_{tag}.svg")
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vision", action="store_true", help="add the 7 extra vision inputs")
    p.add_argument("--grid", action="store_true", help="use a 7 x 7 grid of vision (60 inputs)")
    args = p.parse_args()
    print(f"Gradient check: {gradient_check():.2e} (hand-written backprop is correct if below 1e-6)\n")
    train(args.games, args.seed, inputs="grid" if args.grid else ("vision" if args.vision else "basic"))

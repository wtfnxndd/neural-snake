# Neural network that plays Snake (plain NumPy)

A neural network written from scratch in NumPy learns to play Snake through Q-learning.
No PyTorch or TensorFlow: the forward pass, loss, backprop and optimiser are all hand-written.

**Live demo:** https://neural-snake-ten.vercel.app

## Run it

Only NumPy is needed (Tkinter comes with Python on Windows). Run everything from this folder.

```
pip install numpy
python train.py --games 400            # basic snake, about 20 seconds
python train.py --games 400 --vision   # snake with vision (18 inputs), a few minutes
python train.py --games 400 --grid     # snake with a 7 x 7 grid of vision (60 inputs)
python experiments.py --seeds 3        # every experiment below, about 25 minutes
python play.py                         # simple Tkinter window
```

### Retro arcade viewer (browser)

```
python export_weights.py               # writes weights.js from the trained models
python -m http.server 8000             # then open http://localhost:8000/viewer.html
```

The page needs the local server: opening `viewer.html` directly won't load the weights. No sound.

| Mode | What it does |
|---|---|
| Watch AI | The trained network plays. Inputs light up, the 64 hidden neurons show as an 8 × 8 grid, and wires trace the strongest paths to the chosen move |
| Learn live | A new network with random weights learns in the browser, with the same Q-learning, backprop and Adam as the Python code. A chart under the board shows the score per game. **Turbo** trains as fast as possible |
| You vs AI | Two boards side by side. Steer yours with the arrow keys or WASD and race the network |
| Best replay | Replays the network's highest-scoring game, move for move |

Other controls:

- **Sees:** picks the basic, vision or grid network.
- **Board:** switches between 20 × 20 and 30 × 30. The networks were trained on 20 × 20, but their inputs don't depend on board size.
- **Speed:** sets how fast it plays. Space pauses and R restarts.

`train.py` saves `model_<inputs>.npz`: the network with the best 20-game average once random moves have stopped.

## Files

| File | What it holds |
|---|---|
| `snake_env.py` | The game, the three input sets (basic, vision, grid) and the rewards |
| `network.py` | The 64-neuron network, hand-written backprop, Adam and plain gradient descent, and a gradient check |
| `train.py` | The Q-learning agent (replay memory, optional target network) and the training loop |
| `experiments.py` | Runs every experiment with several seeds and draws the charts |
| `results.csv` | Every run's results |
| `export_weights.py` | Saves the trained weights to `weights.js` for the browser viewer |
| `viewer.html` | Retro arcade viewer with the four modes above |
| `play.py` | Simple Tkinter view |

## How it works

**Inputs (11):** danger ahead, right or left; current direction (4); food left, right, up or down.
**Outputs (3):** a Q-value for straight, turn right and turn left. The highest one is played.

**Network:** `h = max(0, x W1 + b1)`, `q = h W2 + b2`.

**Rewards:** +10 for food, −10 for a crash (or for circling 100 × length steps without eating).

**Q-learning target:** `y = r + γ · max Q(s′, a′)` with γ = 0.9, or just `y = r` when the game ends.

**Loss:** `(Q(s, a) − y)²`, so `∂L/∂Q = 2 (Q(s, a) − y)`. Backprop:
```
dW2 = h.T @ dq
dh  = (dq @ W2.T) * (h > 0)
dW1 = x.T @ dh
```
`python network.py` compares these with numerical gradients to prove they're right.

**Exploration:** a random move with probability ε = 0.8 − game/100, so play is mostly random
until game 80, then the network takes over.

**Memory:** the network learns from every move as it happens, and after each game it
relearns from a random batch of 1,000 past moves (experience replay).

## Results

Each variant was trained 3 times (seeds 0, 1 and 2) for 400 games. Each trained network was then
tested on 50 new games with no random moves. Full numbers are in `results.csv`.

### Experiment 1: what the snake can see

| Inputs | What they are | Training (last 100 games) | Test average | Test best | Spread of test averages |
|---|---|---|---|---|---|
| Basic, 11 | Danger next to the head, direction, food direction | 28.0 | 28.0 | 57 | 27.2 to 28.5 |
| Vision, 18 | Basic + free space after each move (flood fill) + tail direction | 66.0 | **68.0** | 109 | 63.4 to 72.6 |
| Grid, 60 | Basic + a 7 × 7 grid of walls and body around the head, turned so ahead is up | 29.1 | 35.4 | 68 | 33.6 to 36.5 |

![What the snake can see](chart_inputs.svg)

- **Vision more than doubles the score.** Every vision run beat every other run. The free-space
  inputs warn the snake before it enters a dead end, which is exactly what the basic snake can't see.
- **The grid learns slowly but beats basic in testing (35.4 against 28.0).** It has to work out
  for itself which of its 60 inputs matter, so it only starts improving around game 230, and it
  is still rising at game 400. More games would probably help. Even so, a 7 × 7 view can't
  see dead ends larger than itself, which the flood fill can.
- **Cost:** vision training takes several minutes instead of 20 seconds, because games are
  longer and the flood fill runs 3 times per move.

### Experiment 2: how the snake learns (11 basic inputs)

| Method | Training (last 100 games) | Test average | Test best | Spread of test averages |
|---|---|---|---|---|
| Replay memory + Adam (standard) | 28.0 | 28.0 | 57 | 27.2 to 28.5 |
| No replay memory | 29.4 | 27.1 | 49 | 24.9 to 30.5 |
| Target network (refreshed every 500 steps) | 27.0 | 28.1 | 58 | 24.2 to 31.4 |
| Plain gradient descent instead of Adam | 20.6 | 19.4 | 57 | 12.7 to 28.4 |

![How the snake learns](chart_learning.svg)

- **Adam matters most.** Plain gradient descent plateaus around 20 and varies widely between seeds
  (12.7 to 28.4). Adam adjusts the step size for each weight, which suits these sparse 0/1 inputs.
- **Replay memory and the target network make little difference here.** All three reach about 28.
  The standard setup is the most consistent across seeds (27.2 to 28.5).
  These tools matter more for bigger networks and harder inputs. With 11 inputs and a small network,
  learning is already stable, and the inputs, not the learning method, limit the score.
- **Saving the best average fixed a weak model.** When `train.py` kept the network from the single
  best game, one basic run tested at only 5.1, because that game was lucky. Keeping the network
  with the best 20-game average gives 27–29 for every seed.

## Ideas to extend it further

- Train the grid snake for 1,000 games to see where it levels off.
- Combine the grid with the free-space inputs.
- Use a bigger network (two hidden layers) for the grid inputs.

"""A two-layer neural network written in plain NumPy: 11 -> 64 -> 3.

Forward pass:  h = max(0, x @ W1 + b1),  q = h @ W2 + b2
Loss:          L = mean((Q(s, a) - y)^2), only for the move actually taken
Backprop:      every gradient below is written out by hand.
"""
import numpy as np


class QNetwork:
    def __init__(self, n_in=11, n_hidden=64, n_out=3, lr=1e-3, seed=0, optimizer="adam"):
        rng = np.random.default_rng(seed)
        # He initialisation suits ReLU layers.
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.lr = lr
        self.optimizer = optimizer  # "adam" or "sgd" (plain gradient descent)
        self._init_adam()

    # ---------- forward pass ----------
    def forward(self, x):
        """x has shape (batch, 11). Returns Q-values (batch, 3) and the hidden layer."""
        z = x @ self.W1 + self.b1
        h = np.maximum(0, z)  # ReLU
        q = h @ self.W2 + self.b2
        return q, h

    def predict(self, x):
        return self.forward(np.atleast_2d(x))[0]

    # ---------- backward pass ----------
    def train_step(self, x, actions, targets):
        """One gradient step on a batch.

        x: states (B, 11), actions: moves taken (B,), targets: y values (B,).
        Returns the loss.
        """
        B = x.shape[0]
        q, h = self.forward(x)
        q_taken = q[np.arange(B), actions]
        error = q_taken - targets
        loss = np.mean(error ** 2)

        # dL/dQ = 2 (Q(s, a) - y) / B, and zero for moves not taken.
        dq = np.zeros_like(q)
        dq[np.arange(B), actions] = 2 * error / B

        # Layer 2: q = h @ W2 + b2
        dW2 = h.T @ dq
        db2 = dq.sum(axis=0)
        # Back through W2, then through ReLU (gradient passes only where h > 0)
        dh = (dq @ self.W2.T) * (h > 0)
        # Layer 1: z = x @ W1 + b1
        dW1 = x.T @ dh
        db1 = dh.sum(axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        if self.optimizer == "sgd":
            for k, g in grads.items():
                setattr(self, k, getattr(self, k) - self.lr * g)
        else:
            self._adam_update(grads)
        return loss

    def copy_weights_from(self, other):
        """Used for the target network: a frozen copy of the main network."""
        for k in ("W1", "b1", "W2", "b2"):
            setattr(self, k, getattr(other, k).copy())

    # ---------- Adam optimiser (also by hand) ----------
    def _init_adam(self):
        self.t = 0
        self.m = {k: np.zeros_like(getattr(self, k)) for k in ("W1", "b1", "W2", "b2")}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in ("W1", "b1", "W2", "b2")}

    def _adam_update(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * g ** 2
            m_hat = self.m[k] / (1 - beta1 ** self.t)
            v_hat = self.v[k] / (1 - beta2 ** self.t)
            setattr(self, k, getattr(self, k) - self.lr * m_hat / (np.sqrt(v_hat) + eps))

    # ---------- saving ----------
    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        net = cls(n_in=data["W1"].shape[0], n_hidden=data["W1"].shape[1],
                  n_out=data["W2"].shape[1])
        for k in ("W1", "b1", "W2", "b2"):
            setattr(net, k, data[k])
        return net


def gradient_check(seed=1):
    """Compare hand-written gradients with numerical ones. Returns the largest relative error."""
    rng = np.random.default_rng(seed)
    net = QNetwork(n_hidden=8, seed=seed)
    x = rng.random((5, 11))
    a = rng.integers(0, 3, 5)
    y = rng.normal(size=5)

    def loss_fn():
        q, _ = net.forward(x)
        return np.mean((q[np.arange(5), a] - y) ** 2)

    # Hand-written gradient for W1
    q, h = net.forward(x)
    dq = np.zeros_like(q)
    dq[np.arange(5), a] = 2 * (q[np.arange(5), a] - y) / 5
    dW1 = x.T @ ((dq @ net.W2.T) * (h > 0))

    worst = 0.0
    for i, j in [(0, 0), (3, 2), (10, 7)]:
        old = net.W1[i, j]
        net.W1[i, j] = old + 1e-5
        up = loss_fn()
        net.W1[i, j] = old - 1e-5
        down = loss_fn()
        net.W1[i, j] = old
        numeric = (up - down) / 2e-5
        worst = max(worst, abs(numeric - dW1[i, j]) / max(1e-8, abs(numeric) + abs(dW1[i, j])))
    return worst


if __name__ == "__main__":
    print(f"Gradient check, largest relative error: {gradient_check():.2e} (should be below 1e-6)")

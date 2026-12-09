"""Snake game with no graphics, so the agent can train fast.

The agent sees 11 inputs and chooses one of 3 moves:
0 = straight, 1 = turn right, 2 = turn left.
"""
import numpy as np

# Directions in clockwise order: right, down, left, up (x, y steps).
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]

STATE_NAMES = [
    "danger ahead", "danger right", "danger left",
    "going right", "going down", "going left", "going up",
    "food left", "food right", "food up", "food down",
]
VISION_NAMES = [
    "space ahead", "space right", "space left",
    "tail left", "tail right", "tail up", "tail down",
]
ACTION_NAMES = ["straight", "right", "left"]

GRID_RADIUS = 3  # grid inputs see a 7 x 7 square around the head

REWARD_FOOD = 10
REWARD_CRASH = -10


class SnakeGame:
    def __init__(self, width=20, height=20, seed=None, vision=False, inputs=None):
        """inputs: "basic" (11), "vision" (18) or "grid" (60). vision=True is the same as inputs="vision"."""
        self.w, self.h = width, height
        self.inputs = inputs or ("vision" if vision else "basic")
        self.vision = self.inputs == "vision"
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        cx, cy = self.w // 2, self.h // 2
        self.direction = 0  # moving right
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]  # head first
        self.score = 0
        self.steps_since_food = 0
        self._place_food()
        return self.get_state()

    def _place_food(self):
        free = [(x, y) for x in range(self.w) for y in range(self.h)
                if (x, y) not in self.snake]
        self.food = free[self.rng.integers(len(free))]

    def is_collision(self, point):
        x, y = point
        if x < 0 or x >= self.w or y < 0 or y >= self.h:
            return True
        # The tail moves away on the next step, so it is not a danger.
        return point in self.snake[:-1]

    def _point_in(self, direction):
        dx, dy = DIRS[direction]
        hx, hy = self.snake[0]
        return (hx + dx, hy + dy)

    def get_state(self):
        d = self.direction
        right, left = (d + 1) % 4, (d - 1) % 4
        hx, hy = self.snake[0]
        fx, fy = self.food
        state = [
            self.is_collision(self._point_in(d)),
            self.is_collision(self._point_in(right)),
            self.is_collision(self._point_in(left)),
            d == 0, d == 1, d == 2, d == 3,
            fx < hx, fx > hx, fy < hy, fy > hy,
        ]
        if self.vision:
            state += [self._free_space(self._point_in(dd)) for dd in (d, right, left)]
            tx, ty = self.snake[-1]
            state += [tx < hx, tx > hx, ty < hy, ty > hy]
        elif self.inputs == "grid":
            state += self._grid_view(GRID_RADIUS)
        return np.array(state, dtype=np.float32)

    def _grid_view(self, radius):
        """A (2r+1) x (2r+1) square around the head, turned so 'ahead' is always up.

        Each cell is 1 if it holds a wall or the snake's body, otherwise 0. The network
        decides for itself which cells matter, instead of using hand-picked inputs.
        """
        fx, fy = DIRS[self.direction]
        rx, ry = DIRS[(self.direction + 1) % 4]
        hx, hy = self.snake[0]
        body = set(self.snake[:-1])
        cells = []
        for ahead in range(radius, -radius - 1, -1):
            for side in range(-radius, radius + 1):
                x, y = hx + fx * ahead + rx * side, hy + fy * ahead + ry * side
                blocked = (ahead, side) != (0, 0) and (
                    x < 0 or x >= self.w or y < 0 or y >= self.h or (x, y) in body)
                cells.append(float(blocked))
        return cells

    def _free_space(self, start):
        """Share of the board the snake could still reach after moving to `start` (flood fill).

        Near 0 means the move leads into a closed pocket where the snake would trap itself.
        """
        if self.is_collision(start):
            return 0.0
        blocked = set(self.snake[:-1])
        seen, stack = {start}, [start]
        while stack:
            x, y = stack.pop()
            for dx, dy in DIRS:
                n = (x + dx, y + dy)
                if (0 <= n[0] < self.w and 0 <= n[1] < self.h
                        and n not in blocked and n not in seen):
                    seen.add(n)
                    stack.append(n)
        free_cells = self.w * self.h - len(blocked)
        return min(1.0, len(seen) / free_cells)

    def step(self, action):
        """Apply a move. Returns (next_state, reward, done)."""
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4

        new_head = self._point_in(self.direction)
        self.steps_since_food += 1

        # Crash, or wandering in circles for too long, ends the game.
        if self.is_collision(new_head) or self.steps_since_food > 100 * len(self.snake):
            return self.get_state(), REWARD_CRASH, True

        self.snake.insert(0, new_head)
        if new_head == self.food:
            self.score += 1
            self.steps_since_food = 0
            if len(self.snake) == self.w * self.h:  # board full: a perfect game
                return self.get_state(), REWARD_FOOD, True
            self._place_food()
            return self.get_state(), REWARD_FOOD, False

        self.snake.pop()
        return self.get_state(), 0, False

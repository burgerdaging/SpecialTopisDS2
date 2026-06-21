"""
Section C - Autonomous Path Optimization (30 Marks)
MAXD 5143 - Applied Machine Learning

Run everything at once:
    python section_c_rl.py

Dependencies: numpy, matplotlib   (both ship with Colab / Anaconda)
    pip install numpy matplotlib

What this script delivers
-------------------------
1. MDP formulation of the warehouse (state, actions, transition P(s'|s,a),
   reward) implemented as a *non-deterministic* GridWorld environment - the
   forklift "slips" with some probability, so the Bellman backup must take an
   expectation over next states (see WarehouseEnv.step + the docstring below).
2. A dynamic-obstacle-injection module that consumes DEFECT COORDINATES coming
   from the Section B vision module (YOLO/CNN). If those coordinates are not
   available it falls back to reproducible synthetic defects, so the script is
   fully self-contained.
3. A tabular Q-Learning agent.
4. Policy analysis: trains the agent under several epsilon-decay schedules and
   plots how decay speed trades off exploration vs. convergence to the optimal
   policy.

All figures are shown AND saved as PNGs next to this script.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42
rng = np.random.default_rng(SEED)


# ============================================================================
# 1. MDP FORMULATION  -  the warehouse as a Markov Decision Process
# ============================================================================
# State  s      : the agent's (row, col) cell on a GRID x GRID warehouse floor.
# Action a       : {0:up, 1:down, 2:left, 3:right}.
# Transition P(s'|s,a):
#     With probability (1 - slip) the agent moves in the intended direction.
#     With probability  slip      it "slips" to one of the two PERPENDICULAR
#     cells (random worker / uneven floor). Any move into a wall or an obstacle
#     leaves the agent in place. This stochasticity is what makes the warehouse
#     NON-DETERMINISTIC: the Bellman equation must use the expectation
#         Q(s,a) = E_{s'~P}[ r + gamma * max_a' Q(s',a') ]
#     rather than a single deterministic successor.
# Reward R(s,a,s'):
#     +GOAL_REWARD   on reaching the goal (terminal),
#     -OBSTACLE_PEN  for bumping an obstacle/wall (and staying put),
#     -STEP_COST     for every ordinary step (encourages the shortest path).
# Discount gamma : future rewards are discounted to value short routes.
# ============================================================================

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # up, down, left, right
ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}
PERPENDICULAR = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}  # slip targets


class WarehouseEnv:
    """Non-deterministic grid warehouse for path optimization."""

    def __init__(self, grid=10, obstacles=None, slip=0.1,
                 step_cost=1.0, obstacle_pen=10.0, goal_reward=100.0,
                 start=(0, 0), goal=None):
        self.grid = grid
        self.slip = slip
        self.step_cost = step_cost
        self.obstacle_pen = obstacle_pen
        self.goal_reward = goal_reward
        self.start = start
        self.goal = goal if goal is not None else (grid - 1, grid - 1)
        self.obstacles = set(obstacles) if obstacles else set()
        # never block start or goal
        self.obstacles.discard(self.start)
        self.obstacles.discard(self.goal)
        self.state = self.start

    # ---- MDP mechanics -----------------------------------------------------
    def reset(self):
        self.state = self.start
        return self.state

    def _in_bounds(self, r, c):
        return 0 <= r < self.grid and 0 <= c < self.grid

    def _attempt(self, state, action):
        """Deterministic outcome of taking `action` in `state`."""
        dr, dc = ACTIONS[action]
        nr, nc = state[0] + dr, state[1] + dc
        if not self._in_bounds(nr, nc) or (nr, nc) in self.obstacles:
            return state, True            # blocked -> stay, flag a bump
        return (nr, nc), False

    def step(self, action):
        """Sample s' ~ P(.|s,a); return (next_state, reward, done)."""
        # choose the *actually executed* action given slip probability
        if rng.random() < self.slip:
            executed = rng.choice(PERPENDICULAR[action])
        else:
            executed = action

        next_state, bumped = self._attempt(self.state, executed)
        self.state = next_state

        if next_state == self.goal:
            return next_state, self.goal_reward, True
        reward = -(self.obstacle_pen if bumped else self.step_cost)
        return next_state, reward, False


# ============================================================================
# 2. DYNAMIC OBSTACLE INJECTION  -  fed by the Section B vision module
# ============================================================================
def load_defect_coordinates(path="defect_coords.npy"):
    """Load defect coordinates exported by the Section B CNN/YOLO module.

    Expected format: an (N, 2) array of NORMALISED (x, y) centres in [0, 1]
    (this is exactly YOLO's bbox centre format). Returns None if absent so the
    caller can fall back to synthetic defects.

    To produce this file from Section B, after running YOLO inference do e.g.:
        import numpy as np
        centres = []                       # collect (x_center, y_center)
        for r in results:                  # ultralytics Results
            centres.extend(r.boxes.xywhn[:, :2].cpu().numpy())
        np.save("defect_coords.npy", np.array(centres))
    """
    if os.path.exists(path):
        coords = np.load(path)
        print(f"[obstacles] loaded {len(coords)} defect coordinates from {path}")
        return coords
    print(f"[obstacles] '{path}' not found - using synthetic defects instead")
    return None


def inject_obstacles(grid, n_random=12, defect_coords=None):
    """Map defect coordinates (or synthetic defects) onto grid cells.

    Normalised (x, y) defect centres from the vision model are quantised to
    grid cells: col = round(x * (grid-1)), row = round(y * (grid-1)).
    """
    obstacles = set()
    if defect_coords is not None and len(defect_coords):
        for x, y in defect_coords:
            c = int(round(float(x) * (grid - 1)))
            r = int(round(float(y) * (grid - 1)))
            if 0 <= r < grid and 0 <= c < grid:
                obstacles.add((r, c))
    else:
        # reproducible synthetic defects
        while len(obstacles) < n_random:
            obstacles.add((int(rng.integers(grid)), int(rng.integers(grid))))
    return obstacles


# ============================================================================
# 3. TABULAR Q-LEARNING AGENT
# ============================================================================
def epsilon_at(episode, total, schedule, eps_start=1.0, eps_end=0.05, rate=5.0):
    """Epsilon for the given episode under the chosen decay schedule."""
    frac = episode / max(1, total - 1)
    if schedule == "linear":
        return eps_start + (eps_end - eps_start) * frac
    if schedule == "exponential":
        return eps_end + (eps_start - eps_end) * np.exp(-rate * frac)
    if schedule == "constant":
        return eps_start
    raise ValueError(schedule)


def train_q_learning(env, episodes=600, alpha=0.1, gamma=0.95,
                     schedule="exponential", rate=5.0, max_steps=200):
    """Q-Learning. Returns (Q, rewards_per_episode, steps_per_episode, eps_log)."""
    n = env.grid
    Q = np.zeros((n, n, len(ACTIONS)))
    rewards, steps, eps_log = [], [], []

    for ep in range(episodes):
        eps = epsilon_at(ep, episodes, schedule, rate=rate)
        eps_log.append(eps)
        s = env.reset()
        total_r, done = 0.0, False
        for t in range(max_steps):
            # epsilon-greedy action selection
            if rng.random() < eps:
                a = int(rng.integers(len(ACTIONS)))
            else:
                a = int(np.argmax(Q[s[0], s[1]]))

            s2, r, done = env.step(a)
            # Q-learning update (off-policy TD control)
            best_next = np.max(Q[s2[0], s2[1]])
            td_target = r + gamma * best_next * (not done)
            Q[s[0], s[1], a] += alpha * (td_target - Q[s[0], s[1], a])

            s = s2
            total_r += r
            if done:
                break
        rewards.append(total_r)
        steps.append(t + 1)
    return Q, rewards, steps, eps_log


def greedy_path(env, Q, max_steps=200):
    """Roll out the greedy policy (no slip) to extract the learned route."""
    saved_slip = env.slip
    env.slip = 0.0                      # evaluate the intended policy
    s = env.reset()
    path = [s]
    for _ in range(max_steps):
        a = int(np.argmax(Q[s[0], s[1]]))
        s, _, done = env.step(a)
        path.append(s)
        if done:
            break
    env.slip = saved_slip
    return path


# ============================================================================
# 4. POLICY ANALYSIS + VISUALISATION
# ============================================================================
def moving_average(x, w=20):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def plot_epsilon_study(env, schedules, episodes, outfile="section_c_epsilon_study.png"):
    """Train under each schedule and compare convergence."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    results = {}
    for name, kwargs in schedules.items():
        # fresh env each run so obstacles are identical but Q starts from scratch
        e = WarehouseEnv(grid=env.grid, obstacles=env.obstacles, slip=env.slip,
                         start=env.start, goal=env.goal)
        Q, rewards, steps, eps_log = train_q_learning(e, episodes=episodes, **kwargs)
        results[name] = dict(Q=Q, rewards=rewards, steps=steps, eps=eps_log)

        ax[0].plot(eps_log, label=name)
        ax[1].plot(moving_average(rewards), label=name)
        ax[2].plot(moving_average(steps), label=name)

    ax[0].set(title="Epsilon decay schedule", xlabel="Episode", ylabel="Epsilon")
    ax[1].set(title="Reward per episode (smoothed)", xlabel="Episode", ylabel="Total reward")
    ax[2].set(title="Steps to goal (smoothed)", xlabel="Episode", ylabel="Steps")
    for a in ax:
        a.legend(); a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile, dpi=120)
    print(f"[saved] {outfile}")
    plt.show()
    return results


def plot_policy_and_path(env, Q, path, outfile="section_c_optimal_path.png"):
    """Draw the warehouse, obstacles, greedy policy arrows and the learned path."""
    n = env.grid
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.grid(True, alpha=0.3); ax.invert_yaxis(); ax.set_aspect("equal")

    for (r, c) in env.obstacles:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#444"))
    # greedy policy arrows on free cells
    for r in range(n):
        for c in range(n):
            if (r, c) in env.obstacles or (r, c) == env.goal:
                continue
            a = int(np.argmax(Q[r, c]))
            dr, dc = ACTIONS[a]
            ax.arrow(c, r, dc * 0.3, dr * 0.3, head_width=0.12,
                     color="#1f77b4", alpha=0.6)
    # learned path
    pr = [p[0] for p in path]; pc = [p[1] for p in path]
    ax.plot(pc, pr, "-o", color="crimson", lw=2, ms=4, label="Learned path")
    ax.scatter([env.start[1]], [env.start[0]], c="green", s=200, marker="*", label="Start", zorder=5)
    ax.scatter([env.goal[1]], [env.goal[0]], c="gold", s=200, marker="*", label="Goal", zorder=5)
    ax.set_title("Warehouse - obstacles, greedy policy & learned path")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(outfile, dpi=120)
    print(f"[saved] {outfile}")
    plt.show()


# ============================================================================
# MAIN  -  runs the whole Section C pipeline
# ============================================================================
def main():
    GRID = 10
    EPISODES = 600

    # --- build the environment from vision-module defect coordinates ---------
    defects = load_defect_coordinates("defect_coords.npy")
    obstacles = inject_obstacles(GRID, n_random=12, defect_coords=defects)
    env = WarehouseEnv(grid=GRID, obstacles=obstacles, slip=0.1,
                       start=(0, 0), goal=(GRID - 1, GRID - 1))
    print(f"[env] {GRID}x{GRID} warehouse, {len(env.obstacles)} obstacles, "
          f"start={env.start}, goal={env.goal}, slip={env.slip}")

    # --- 1) epsilon-decay policy analysis -----------------------------------
    schedules = {
        "exponential (fast)": dict(schedule="exponential", rate=8.0),
        "exponential (slow)": dict(schedule="exponential", rate=3.0),
        "linear":             dict(schedule="linear"),
        "constant eps=1.0":   dict(schedule="constant"),
    }
    results = plot_epsilon_study(env, schedules, EPISODES)

    # --- 2) report final performance per schedule ---------------------------
    print("\n=== Policy analysis: last-50-episode averages ===")
    print(f"{'schedule':22s} {'avg reward':>11s} {'avg steps':>10s}")
    best_name, best_reward = None, -1e9
    for name, res in results.items():
        ar = float(np.mean(res["rewards"][-50:]))
        as_ = float(np.mean(res["steps"][-50:]))
        print(f"{name:22s} {ar:11.2f} {as_:10.2f}")
        if ar > best_reward:
            best_name, best_reward = name, ar
    print(f"\nBest schedule by final reward: {best_name}")

    # --- 3) visualise the best policy & its learned route -------------------
    bestQ = results[best_name]["Q"]
    path = greedy_path(env, bestQ)
    reached = path[-1] == env.goal
    print(f"Greedy rollout reached goal: {reached} in {len(path) - 1} steps")
    plot_policy_and_path(env, bestQ, path)

    print("\nDone. Discussion points for your report:")
    print(" - Fast decay exploits early but risks a sub-optimal policy if it")
    print("   stops exploring before mapping the obstacle field.")
    print(" - Slow/linear decay explores longer -> usually the most reliable")
    print("   optimal policy here, at the cost of slower early convergence.")
    print(" - Constant eps=1.0 never commits to a policy (pure random) -> worst.")


if __name__ == "__main__":
    main()

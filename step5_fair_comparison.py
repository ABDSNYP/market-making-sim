import numpy as np
import matplotlib.pyplot as plt

# Same market as before
S0, T, sigma, dt = 100.0, 1.0, 2.0, 0.005
A, k = 140.0, 1.5
n_steps = int(T / dt)
n_paths = 1000


def as_spread(t, gamma):
    return gamma * sigma**2 * (T - t) + (2 / gamma) * np.log(1 + gamma / k)


def as_quotes(mid, q, t, gamma):
    """Inventory-aware: centred on the reservation price."""
    r = mid - q * gamma * sigma**2 * (T - t)
    half = as_spread(t, gamma) / 2
    return r - half, r + half


def symmetric_quotes(mid, q, t, gamma):
    """Fair benchmark: the EXACT same spread as A-S, but centred on the mid.
    The only difference between the two strategies is the inventory lean."""
    half = as_spread(t, gamma) / 2
    return mid - half, mid + half


def run(strategy, gamma, seed=7):
    rng = np.random.default_rng(seed)
    # Pre-draw all randomness so both strategies see identical prices and fill draws
    u_bid = rng.random((n_steps, n_paths))
    u_ask = rng.random((n_steps, n_paths))
    moves = rng.choice([-1.0, 1.0], size=(n_steps, n_paths))

    mid = np.full(n_paths, S0)
    cash = np.zeros(n_paths)
    q = np.zeros(n_paths)
    for i in range(n_steps):
        bid, ask = strategy(mid, q, i * dt, gamma)
        bid_hit = u_bid[i] < np.minimum(A * np.exp(-k * (mid - bid)) * dt, 1.0)
        ask_hit = u_ask[i] < np.minimum(A * np.exp(-k * (ask - mid)) * dt, 1.0)
        cash += np.where(ask_hit, ask, 0.0) - np.where(bid_hit, bid, 0.0)
        q += bid_hit.astype(float) - ask_hit.astype(float)
        mid = mid + moves[i] * sigma * np.sqrt(dt)
    return cash + q * mid, q


# 1) Results table for the three gammas used in the original paper
print(f"{'gamma':>6} {'strategy':<10}{'mean PnL':>10}{'std PnL':>10}{'mean/std':>10}{'std final q':>13}")
for gamma in (0.01, 0.1, 0.5):
    for name, strat in [("A-S", as_quotes), ("symmetric", symmetric_quotes)]:
        pnl, q = run(strat, gamma)
        print(f"{gamma:>6} {name:<10}{pnl.mean():10.2f}{pnl.std():10.2f}"
              f"{pnl.mean() / pnl.std():10.2f}{q.std():13.2f}")

# 2) Risk/return frontier: sweep gamma and plot mean PnL vs risk
gammas = np.geomspace(0.005, 1.0, 14)
pts = {"A-S": [], "symmetric": []}
for g in gammas:
    for name, strat in [("A-S", as_quotes), ("symmetric", symmetric_quotes)]:
        pnl, _ = run(strat, g)
        pts[name].append((pnl.std(), pnl.mean()))

fig, ax = plt.subplots(figsize=(7, 4.5))
for name, marker in [("A-S", "o-"), ("symmetric", "s--")]:
    arr = np.array(pts[name])
    ax.plot(arr[:, 0], arr[:, 1], marker, label=name)
ax.set_xlabel("Std of PnL (risk)")
ax.set_ylabel("Mean PnL")
ax.set_title("Same spread, only difference is the inventory lean")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("step5_frontier.png", dpi=150)
print("saved step5_frontier.png")

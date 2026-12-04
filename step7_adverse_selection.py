import numpy as np
import matplotlib.pyplot as plt

# Same market as before, plus ADVERSE SELECTION:
# every time we get filled, the mid jumps AGAINST us by kappa.
#   - our bid gets hit (we buy)  -> price drops by kappa  (we bought too high)
#   - our ask gets hit (we sell) -> price rises by kappa  (we sold too low)
# This mimics informed traders who trade with us right before the price moves.
S0, T, sigma, dt = 100.0, 1.0, 2.0, 0.005
A, k = 140.0, 1.5
gamma = 0.1
n_steps = int(T / dt)
n_paths = 1000


def as_quotes(mid, q, t, widen):
    """Avellaneda-Stoikov quotes, with each side pushed out by an extra `widen`."""
    r = mid - q * gamma * sigma**2 * (T - t)
    half = (gamma * sigma**2 * (T - t) + (2 / gamma) * np.log(1 + gamma / k)) / 2 + widen
    return r - half, r + half


def run(kappa, widen, seed=7):
    rng = np.random.default_rng(seed)
    u_bid = rng.random((n_steps, n_paths))
    u_ask = rng.random((n_steps, n_paths))
    moves = rng.choice([-1.0, 1.0], size=(n_steps, n_paths))

    mid = np.full(n_paths, S0)
    cash = np.zeros(n_paths)
    q = np.zeros(n_paths)
    spread_pnl = np.zeros(n_paths)
    fills = np.zeros(n_paths)
    for i in range(n_steps):
        bid, ask = as_quotes(mid, q, i * dt, widen)
        bid_hit = u_bid[i] < np.minimum(A * np.exp(-k * (mid - bid)) * dt, 1.0)
        ask_hit = u_ask[i] < np.minimum(A * np.exp(-k * (ask - mid)) * dt, 1.0)

        cash += np.where(ask_hit, ask, 0.0) - np.where(bid_hit, bid, 0.0)
        q += bid_hit.astype(float) - ask_hit.astype(float)
        spread_pnl += np.where(bid_hit, mid - bid, 0.0) + np.where(ask_hit, ask - mid, 0.0)
        fills += bid_hit.astype(float) + ask_hit.astype(float)

        # adverse move right after the fill, then the normal random move
        impact = kappa * (ask_hit.astype(float) - bid_hit.astype(float))
        mid = mid + impact + moves[i] * sigma * np.sqrt(dt)

    pnl = cash + q * mid
    return {"mean": pnl.mean(), "std": pnl.std(), "spread": spread_pnl.mean(),
            "fills": fills.mean(), "cost_per_fill": (spread_pnl - pnl).mean() / fills.mean()}


kappas = np.arange(0.0, 2.01, 0.25)
strategies = {
    "standard": lambda kap: 0.0,          # ignore adverse selection
    "widen by k": lambda kap: kap,        # naive fix: add the full adverse move
    "widen by k/2": lambda kap: kap / 2,  # add the average cost per fill (see below)
}
results = {name: [run(kap, w(kap)) for kap in kappas] for name, w in strategies.items()}

print(f"{'kappa':>6}" + "".join(f"{name:>22}" for name in strategies))
print(f"{'':>6}" + "".join(f"{'mean / std / fills':>22}" for _ in strategies))
for i, kap in enumerate(kappas):
    cells = "".join(f"{r[i]['mean']:>9.1f} /{r[i]['std']:>5.1f} /{r[i]['fills']:>4.0f}"
                    for r in results.values())
    print(f"{kap:>6.2f}{cells}")

cost = np.array([r["cost_per_fill"] for r in results["standard"]])
print("\ncost per fill / kappa (standard quotes):",
      np.round(cost[1:] / kappas[1:], 2))

std_means = np.array([r["mean"] for r in results["standard"]])
breakeven = np.interp(0, std_means[::-1], kappas[::-1])
print(f"standard A-S breaks even at kappa ~ {breakeven:.2f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
for name, marker in zip(strategies, ["o-", "s--", "^-"]):
    a1.plot(kappas, [r["mean"] for r in results[name]], marker, label=name.replace("k", "κ"))
a1.axhline(0, color="gray", lw=0.6)
a1.set_xlabel("Adverse move per fill (κ)")
a1.set_ylabel("Mean PnL")
a1.set_title("Widening by κ/2 keeps the market maker profitable")
a1.legend(frameon=False)

a2.plot(kappas[1:], cost[1:], "o-", label="measured cost per fill")
a2.plot(kappas, kappas / 2, "k--", lw=1, label="κ / 2")
a2.set_xlabel("Adverse move per fill (κ)")
a2.set_ylabel("Average loss per fill")
a2.set_title("Each fill costs about half the adverse move")
a2.legend(frameon=False)

for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("step7_adverse_selection.png", dpi=150)
print("saved step7_adverse_selection.png")
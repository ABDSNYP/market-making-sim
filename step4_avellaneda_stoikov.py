import numpy as np
import matplotlib.pyplot as plt

# Same market as before
S0, T, sigma, dt = 100.0, 1.0, 2.0, 0.005
A, k = 140.0, 1.5
n_steps = int(T / dt)
n_paths = 1000
gamma = 0.1      # risk aversion: how much we care about holding inventory


def naive_quotes(mid, q, t):
    """Step 3 strategy: fixed distance from mid, ignores inventory."""
    half = 1 / k
    return mid - half, mid + half


def as_quotes(mid, q, t):
    """Avellaneda-Stoikov: centre quotes on a reservation price that leans against inventory."""
    time_left = T - t
    reservation = mid - q * gamma * sigma**2 * time_left           # long -> lower, short -> higher
    spread = gamma * sigma**2 * time_left + (2 / gamma) * np.log(1 + gamma / k)
    return reservation - spread / 2, reservation + spread / 2


def run(strategy, seed=3):
    """Simulate n_paths sessions. Same seed = same prices and same random fill draws."""
    rng = np.random.default_rng(seed)
    mid = np.full(n_paths, S0)
    cash = np.zeros(n_paths)
    q = np.zeros(n_paths)
    rec = {"mid": [S0], "q": [0.0], "bid": [], "ask": []}

    for i in range(n_steps):
        t = i * dt
        bid, ask = strategy(mid, q, t)
        rec["bid"].append(bid[0]); rec["ask"].append(ask[0])

        # fill probability depends on how far each quote is from the mid
        p_bid = np.minimum(A * np.exp(-k * (mid - bid)) * dt, 1.0)
        p_ask = np.minimum(A * np.exp(-k * (ask - mid)) * dt, 1.0)
        bid_hit = rng.random(n_paths) < p_bid
        ask_hit = rng.random(n_paths) < p_ask

        cash -= np.where(bid_hit, bid, 0.0)
        cash += np.where(ask_hit, ask, 0.0)
        q += bid_hit.astype(float) - ask_hit.astype(float)

        mid = mid + rng.choice([-1.0, 1.0], size=n_paths) * sigma * np.sqrt(dt)
        rec["mid"].append(mid[0]); rec["q"].append(q[0])

    return cash + q * mid, q, rec


pnl_n, q_n, rec_n = run(naive_quotes)
pnl_as, q_as, rec_as = run(as_quotes)

print(f"{'':12}{'mean PnL':>10}{'std PnL':>10}{'mean/std':>10}{'std final q':>13}")
for name, pnl, q in [("naive", pnl_n, q_n), ("A-S", pnl_as, q_as)]:
    print(f"{name:12}{pnl.mean():10.2f}{pnl.std():10.2f}{pnl.mean() / pnl.std():10.2f}{q.std():13.2f}")

# Charts
t = np.linspace(0, T, n_steps + 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].step(t, rec_n["q"], where="post", label="naive", alpha=0.8)
axes[0].step(t, rec_as["q"], where="post", label="A-S", alpha=0.8)
axes[0].axhline(0, color="gray", lw=0.5)
axes[0].set_title("Inventory, same session: A-S stays near flat")
axes[0].legend(frameon=False)

axes[1].plot(t, rec_as["mid"], color="black", lw=1, label="mid")
axes[1].plot(t[:-1], rec_as["bid"], lw=0.8, label="A-S bid")
axes[1].plot(t[:-1], rec_as["ask"], lw=0.8, label="A-S ask")
axes[1].set_title("A-S quotes lean against inventory")
axes[1].legend(frameon=False, fontsize=8)

bins = np.linspace(min(pnl_n.min(), pnl_as.min()), max(pnl_n.max(), pnl_as.max()), 50)
axes[2].hist(pnl_n, bins=bins, alpha=0.5, label=f"naive (sd {pnl_n.std():.1f})")
axes[2].hist(pnl_as, bins=bins, alpha=0.6, label=f"A-S (sd {pnl_as.std():.1f})")
axes[2].set_title("PnL across 1,000 sessions")
axes[2].legend(frameon=False)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("step4_avellaneda_stoikov.png", dpi=150)
print("saved step4_avellaneda_stoikov.png")

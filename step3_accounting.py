import numpy as np
import matplotlib.pyplot as plt

# Market + order-flow parameters (same as steps 1 and 2)
S0, T, sigma, dt = 100.0, 1.0, 2.0, 0.005
A, k = 140.0, 1.5
n_steps = int(T / dt)

# Our strategy for now: always quote a fixed distance either side of the mid,
# using the "best" distance from step 2. It ignores inventory completely.
half_spread = 1 / k          # ~0.67

n_paths = 1000
rng = np.random.default_rng(2)

mid = np.full(n_paths, S0)
cash = np.zeros(n_paths)
q = np.zeros(n_paths)               # inventory: + means long, - means short
spread_pnl = np.zeros(n_paths)      # money from capturing the spread
inventory_pnl = np.zeros(n_paths)   # money from price moving while we hold stuff

# Record one session (path 0) so we can plot it
rec_mid, rec_q, rec_pnl = [S0], [0], [0.0]

p_fill = A * np.exp(-k * half_spread) * dt   # same for bid and ask here

for i in range(n_steps):
    bid = mid - half_spread
    ask = mid + half_spread

    bid_hit = rng.random(n_paths) < p_fill   # someone sells to us at our bid
    ask_hit = rng.random(n_paths) < p_fill   # someone buys from us at our ask

    # Buying at the bid costs cash and adds a unit; selling at the ask does the opposite
    cash -= np.where(bid_hit, bid, 0.0)
    cash += np.where(ask_hit, ask, 0.0)
    q += bid_hit.astype(float) - ask_hit.astype(float)

    # Each fill earns half_spread versus the mid at that moment
    spread_pnl += half_spread * (bid_hit.astype(float) + ask_hit.astype(float))

    # Then the price moves, and whatever we hold gains or loses value
    dS = rng.choice([-1.0, 1.0], size=n_paths) * sigma * np.sqrt(dt)
    inventory_pnl += q * dS
    mid = mid + dS

    rec_mid.append(mid[0])
    rec_q.append(q[0])
    rec_pnl.append(cash[0] + q[0] * mid[0])

# Final PnL: cash plus inventory valued at the final mid ("mark to market")
pnl = cash + q * mid

# Sanity check: total PnL must equal spread captured + inventory gains/losses
assert np.allclose(pnl, spread_pnl + inventory_pnl), "accounting doesn't add up!"

print(f"mean PnL:            {pnl.mean():6.2f}")
print(f"std of PnL:          {pnl.std():6.2f}")
print(f"mean spread PnL:     {spread_pnl.mean():6.2f}   (theory: {2 * A * np.exp(-1) / k * T:.2f})")
print(f"mean inventory PnL:  {inventory_pnl.mean():6.2f}   (std {inventory_pnl.std():.2f})")
print(f"std of final inventory: {q.std():.2f}")

# Charts: one session (price, inventory, PnL) + PnL distribution across sessions
t = np.linspace(0, T, n_steps + 1)
fig, axes = plt.subplots(2, 2, figsize=(11, 6))
axes[0, 0].plot(t, rec_mid); axes[0, 0].set_title("One session: mid price")
axes[1, 0].step(t, rec_q, where="post"); axes[1, 0].axhline(0, color="gray", lw=0.5)
axes[1, 0].set_title("Inventory wanders: nothing pulls it back to 0")
axes[0, 1].plot(t, rec_pnl); axes[0, 1].set_title("One session: PnL")
axes[1, 1].hist(pnl, bins=40); axes[1, 1].set_title(f"PnL across {n_paths} sessions")
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("step3_accounting.png", dpi=150)
print("saved step3_accounting.png")

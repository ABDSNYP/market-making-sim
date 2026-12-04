# Market-Making Simulator: Inventory Risk and Adverse Selection

A market maker earns the bid–ask spread, but every trade leaves it holding inventory that can lose value, and some of the traders it deals with know where the price is going next. This project builds a market-making simulator from scratch in Python to measure both risks and test how to quote against them.

**Headline results**
- Leaning quotes against inventory (Avellaneda–Stoikov) **cuts PnL volatility in half** for about 6% less profit, nearly **doubling risk-adjusted return**, even against a benchmark with the exact same spread.
- With informed flow, each fill costs about **0.44× the adverse price move**, and a standard market maker stops making money at κ ≈ 1.5.
- Widening quotes by the *full* adverse move overreacts and kills volume. Widening by the *actual cost per fill* (≈ κ/2) is more profitable at every level tested.

![Avellaneda-Stoikov vs naive](step4_avellaneda_stoikov.png)

## How it's built

Each step is one script that builds on the last:

| Step | File | What it shows |
|---|---|---|
| 1 | `step1_price.py` | Mid-price as a random walk; checks that volatility scales with √time |
| 2 | `step2_fills.py` | Fill model λ(δ) = A·e^(−kδ); the profit-maximising quote distance is 1/k |
| 3 | `step3_accounting.py` | A naive market maker; PnL splits into spread capture + inventory risk |
| 4 | `step4_avellaneda_stoikov.py` | Inventory-aware quoting via the reservation price |
| 5 | `step5_fair_comparison.py` | Same-spread benchmark and risk/return frontier across risk aversion γ |
| 7 | `step7_adverse_selection.py` | Informed flow: price jumps κ against us after every fill |

## The model

- **Price:** the mid moves ±σ√dt each step (σ = 2, dt = 0.005, 200 steps).
- **Order flow:** a quote δ away from the mid gets hit with probability A·e^(−kδ)·dt per step (A = 140, k = 1.5). Quoting tighter means more fills but less earned per fill.
- **PnL:** cash + inventory × final mid.
- **Avellaneda–Stoikov:** quotes are centred on a reservation price r = S − q·γ·σ²·(T − t). When long, r drops below the mid, so you buy less and sell more until you're back near flat.

All strategy comparisons use the **same random price paths and fill draws**, so the differences come from the strategy and not from luck.

## Results

### Where the money comes from (step 3)
A naive maker earns **68.6** from the spread, almost exactly the theoretical 2·A·e^(−1)/k. Its inventory PnL averages **0** but has a std of **12.3**. **The spread is the edge; the inventory is the risk.**

### Inventory risk (step 5), 1,000 sessions each
The symmetric benchmark uses the *exact same spread* as A-S, centred on the mid, so the only difference is the inventory lean.

| γ | Strategy | Mean PnL | Std PnL | Mean/Std | Std final inventory |
|---|---|---|---|---|---|
| 0.01 | A-S | 68.7 | 9.2 | 7.5 | 5.5 |
| 0.01 | Symmetric | 69.3 | 13.4 | 5.2 | 8.9 |
| 0.1 | A-S | 64.9 | 6.7 | 9.7 | 3.0 |
| 0.1 | Symmetric | 68.9 | 13.5 | 5.1 | 8.6 |
| 0.5 | A-S | 48.5 | 5.7 | 8.4 | 1.9 |
| 0.5 | Symmetric | 58.7 | 11.6 | 5.1 | 7.3 |

![Risk/return frontier](step5_frontier.png)

Too much risk aversion backfires: at high γ the spread gets so wide you stop trading. The sweet spot is around γ ≈ 0.1.

### Adverse selection (step 7)
After every fill, the mid jumps κ against the market maker, mimicking informed traders.

| κ | Standard A-S | Widen by κ | Widen by κ/2 |
|---|---|---|---|
| 0.0 | 64.9 | 64.9 | 64.9 |
| 0.5 | 43.8 | 41.3 | **44.9** |
| 1.0 | 22.7 | 23.3 | **29.3** |
| 1.5 | 1.6 | 12.0 | **18.1** |
| 2.0 | −19.4 | 5.8 | **10.5** |

*(Mean PnL over 1,000 sessions.)*

![Adverse selection](step7_adverse_selection.png)

- Each fill costs about **0.44κ**, not the full κ, because the loss depends on the inventory held after the fill.
- Widening by the full κ cuts fills from 97 to as few as 5 and underperforms doing nothing for κ ≤ 1.
- Widening by roughly the measured cost per fill (κ/2) wins at every κ.

## Run it

```bash
pip install -r requirements.txt
python step7_adverse_selection.py   # each script runs on its own and saves its chart
```

## Limitations and next steps
- **Constant adverse selection:** real informed flow varies over time. A next step is to estimate κ from recent fills and adapt the spread live.
- **No calibration:** A, k and σ come from the original paper, not from real order-book data.
- **No ticks or queue position:** real quotes sit on a price grid, and fills depend on your place in the queue.

## Reference
Avellaneda, M. & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.
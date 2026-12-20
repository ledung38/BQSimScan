# Research Brief (1h) — 2026-12-19 13:41 UTC
- **PAUSE_ACTIVE**: NO
- **Data**: `bluequant_1h` = 20251110..20261211 (397 days) | IS=255d, Val(OOS)=110d, Holdout=45d(LOCKED), bars/day=24
- **Budget**: max `2` alphas/run, max `2` attempts/family (anti-tunnel-vision).
- **Gate**: IS>=1.2, OOS>=0.8, OOS/IS>=0.5, RetOOS>=15.0%, DD<=35.0%, Act>=0.15, Corr<0.65, RecentRet>=0.0%, RecentSharpe>=0.0.
- **Spot Rules**: Long-only (`alpha_long_only`, max_w=0.4), fee=15bps, delay=1, univ=TOP30. NO look-ahead (`index <= di - delay`).
- **DataPool Keys**: `open/high/low/close/volume/quote_volume`, `taker_buy_volume/taker_buy_quote_volume/ofi` (Order Flow Imbalance `[-1,1]`), `return`, `btc_beta/idiosyncratic_return/market_excess_return` (causal 20d BTC-beta residual), `funding_rate/open_interest/perp_basis/perp_basis_high/perp_basis_low`.

## Gap-Targeted Discovery (Next Run — Mandatory)
- **Pool Weaknesses**: Idle=24.3% bars (avg alpha Act=54.5%), WorstDD=[1791187200000..1792854000000(-14.37%), 1787878800000..1788350400000(-7.8%)], WorstMonths=[1791-47(-2.91%), 1787-88(-2.68%)] -> target `delta_sharpe_oos > 0` & profit when pool is idle/drawing down.
- **Target Cell #1**: `[TREND_QUAL]` | Struct: CS_RANK (rank all TOP30 coins cross-sectionally, no single-coin gate) | Sizing: Act 60-100% (always-in continuous softmax/inv-vol rotation, NO 0/1 gate)
- **Target Cell #2**: `[MEAN_REV]` | Struct: RESIDUAL_VS_BTC (coin return/strength minus BTC beta) | Sizing: Act 15-35% (selective sniper, distinct trigger & basket)
- **Negative Constraints (BANNED next run)**: FundingRate (do NOT reuse these indicators/baskets).

## Exploration Policy (Anti-Tunnel-Vision)
- **Unexplored / Priority Archetypes**: MEAN_REV, SESSION, TREND_QUAL
- **Locked/Exhausted Families (DO NOT RETRY)**: OFI_FLOW:HourlyOFIWinRa(2), CS_MOM:RiskAdjMom168_(2)
- **Rule**: Tag `--hypothesis` with `[ARCHETYPE] <FamilyName>: <economic mechanism>`. Always pass numeric `--params`. Never reuse banned/locked patterns.

## Promoted Pool (2 alphas, formulas hidden to prevent anchor bias)
- **COMBINED EW POOL (2 alphas)**: OOS Sh=1.4491, Ret=50.67%, DD=14.37%, AvgCorr=0.5496
- `alpha_ai_1h_20261219_13` `[DERIV]`: IS=1.5798 | OOS=1.4992 (Ret=62.22%, DD=21.13%, Act=71%)
- `alpha_ai_1h_20261219_19` `[OFI_FLOW]`: IS=1.8175 | OOS=1.0316 (Ret=39.12%, DD=15.81%, Act=38%)

## Recent Failure Diagnosis (Learn & Pivot)
- `alpha_ai_1h_20261219_22` [FAIL_OOS]: **IS overfit / regime decay -> ABANDON family** | [CS_MOM] RiskAdjMom168_PerpBasisFloor_T20_s48: 48h-step
- `alpha_ai_1h_20261219_23` [FAIL_OOS]: **near-miss OOS -> max 1-2 targeted fixes allowed** | [BREAKOUT] NearHigh336_PerpBasisFloor_T20_s48: 48h-step
- `alpha_ai_1h_20261219_24` [FAIL_OOS]: **weak OOS (0.61) -> pivot to new archetype** | [SESSION] EU_SessionTStat168_PerpBasisFloor_T20_s48: 48
- `alpha_ai_1h_20261219_25` [FAIL_OOS]: **failed recent regime -> non-stationary; tail-DD (35.3%) -> add crash/vol filter** | [BREAKOUT] NearHigh336_PerpBasisFloor72_T20_s72: 72h-st
- `alpha_ai_1h_20261219_26` [FAIL_OOS]: **failed recent regime -> non-stationary; IS overfit / regime decay -> ABANDON family** | [MICROSTRUCT] BasisSpreadComp_OFI48_T10_s72: 72h-steppe

## Eval Command (1 line)
`.venv\Scripts\python.exe research_factory\evaluator.py --alpha research_factory\alphas_generated\<name>.py --interval 1h --universe TOP30 --params "..." --hypothesis "[ARCHETYPE] ..."`
# Research Brief (4h) — 2026-12-19 16:59 UTC
- **PAUSE_ACTIVE**: NO
- **Data**: `bluequant_4h` = 20240720..20261217 (881 days) | IS=510d, Val(OOS)=220d, Holdout=90d(LOCKED), bars/day=6
- **Budget**: max `2` alphas/run, max `2` attempts/family (anti-tunnel-vision).
- **Gate**: IS>=1.2, OOS>=0.8, OOS/IS>=0.5, RetOOS>=15.0%, DD<=35.0%, Act>=0.15, Corr<0.65, RecentRet>=0.0%, RecentSharpe>=0.0.
- **Spot Rules**: Long-only (`alpha_long_only`, max_w=0.4), fee=15bps, delay=1, univ=TOP30. NO look-ahead (`index <= di - delay`).
- **DataPool Keys**: `open/high/low/close/volume/quote_volume`, `taker_buy_volume/taker_buy_quote_volume/ofi` (Order Flow Imbalance `[-1,1]`), `return`, `btc_beta/idiosyncratic_return/market_excess_return` (causal 20d BTC-beta residual), `funding_rate/open_interest/perp_basis/perp_basis_high/perp_basis_low`.

## Gap-Targeted Discovery (Next Run — Mandatory)
- **Pool Weaknesses**: Idle=75.6% bars (avg alpha Act=24.4%), WorstDD=[1778443200000..1787011200000(-24.22%), 1787371200000..1788120000000(-9.87%)], WorstMonths=[1778-84(-3.85%), 1787-38(-3.79%)] -> target `delta_sharpe_oos > 0` & profit when pool is idle/drawing down.
- **Target Cell #1**: `[CS_MOM]` | Struct: DISPERSION_SPREAD (cross-sectional dispersion / alt-vs-leader lag) | Sizing: Act 60-100% (always-in continuous softmax/inv-vol rotation, NO 0/1 gate)
- **Target Cell #2**: `[MEAN_REV]` | Struct: VOL_REGIME_CONTINUOUS (continuous vol-targeted exposure, no 0/1 switch) | Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)
- **Negative Constraints (BANNED next run)**: Omega, FundingRate (do NOT reuse these indicators/baskets).

## Exploration Policy (Anti-Tunnel-Vision)
- **Unexplored / Priority Archetypes**: CS_MOM, MEAN_REV, VOL_MICRO, LEAD_LAG, BREADTH, SESSION
- **Locked/Exhausted Families (DO NOT RETRY)**: SM_DIV_Z:WhaleRetailDiv(2)
- **Rule**: Tag `--hypothesis` with `[ARCHETYPE] <FamilyName>: <economic mechanism>`. Always pass numeric `--params`. Never reuse banned/locked patterns.

## Promoted Pool (1 alphas, formulas hidden to prevent anchor bias)
- **COMBINED EW POOL (1 alphas)**: OOS Sh=1.3339, Ret=38.97%, DD=24.22%, AvgCorr=0.0 | 1789: Sh=0.0, Ret=0.0%, DD=0.0%
- `alpha_ai_4h_20261219_11` `[TLS_Z]`: IS=1.3669 | OOS=1.3339 (Ret=38.97%, DD=24.22%, Act=24%)

## Recent Failure Diagnosis (Learn & Pivot)
- `alpha_ai_4h_20261219_14` [FAIL_OOS]: **failed recent regime -> non-stationary; IS overfit / regime decay -> ABANDON family** | [DERIV_BREADTH] DualFR_OIZ_Breadth_OFI42_T10_s24: 24-ba
- `alpha_ai_4h_20261219_15` [FAIL_OOS]: **failed recent regime -> non-stationary; IS overfit / regime decay -> ABANDON family** | [SM_DIV_Z] BTC_DD92_WhaleRetailDivZ_OIZ_T10_s42: 42-bar
- `alpha_ai_4h_20261219_16` [FAIL_OOS]: **failed recent regime -> non-stationary; IS overfit / regime decay -> ABANDON family** | [OI_FLOW] BTC_DD88_OIZ_OFIZ_T20_s36: 36-bar 4h stepped 
- `alpha_ai_4h_20261219_17` [FAIL_OOS]: **under-active -> broaden trigger/multi-coin; IS overfit / regime decay -> ABANDON family** | [VOL_SQZ] BTC_DD88_VolSqz88_SMA120_PBZ_T20_s24: 24-bar 
- `alpha_ai_4h_20261219_18` [FAIL_OOS]: **under-active -> broaden trigger/multi-coin; IS overfit / regime decay -> ABANDON family** | [TREND_QUAL] Omega180_PBZ_T20_s24: 24-bar 4h stepped TO

## Eval Command (1 line)
`.venv\Scripts\python.exe research_factory\evaluator.py --alpha research_factory\alphas_generated\<name>.py --interval 4h --universe TOP30 --params "..." --hypothesis "[ARCHETYPE] ..."`
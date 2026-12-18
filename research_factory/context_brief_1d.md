# Research Brief (1d) — 2026-12-18 10:01 UTC
- **PAUSE_ACTIVE**: NO
- **Data**: `bluequant_daily` = 20170817..20261109 (3372 days) | IS=1277d, Val(OOS)=548d, Holdout=180d(LOCKED), bars/day=1
- **Budget**: max `2` alphas/run, max `2` attempts/family (anti-tunnel-vision).
- **Gate**: IS>=1.2, OOS>=0.8, OOS/IS>=0.5, RetOOS>=15.0%, DD<=35.0%, Act>=0.15, Corr<0.65, RecentRet>=0.0%, RecentSharpe>=0.0.
- **Spot Rules**: Long-only (`alpha_long_only`, max_w=0.4), fee=15bps, delay=1, univ=TOP30. NO look-ahead (`index <= di - delay`).
- **DataPool Keys**: `open/high/low/close/volume/quote_volume`, `taker_buy_volume/taker_buy_quote_volume/ofi` (Order Flow Imbalance `[-1,1]`), `return`, `btc_beta/idiosyncratic_return/market_excess_return` (causal 20d BTC-beta residual), `funding_rate/open_interest/perp_basis/perp_basis_high/perp_basis_low`.

## Gap-Targeted Discovery (Next Run — Mandatory)
- **Pool Weaknesses**: Idle=67.8% bars (avg alpha Act=21.0%), WorstDD=[20241208..20241222(-8.16%), 20250728..20251011(-7.47%)], WorstMonths=[2026-04(-0.85%), 2025-04(-0.64%)] -> target `delta_sharpe_oos > 0` & profit when pool is idle/drawing down.
- **Target Cell #1**: `[MEAN_REV]` | Struct: RESIDUAL_VS_BTC (coin return/strength minus BTC beta) | Sizing: Act 60-100% (always-in continuous softmax/inv-vol rotation, NO 0/1 gate)
- **Target Cell #2**: `[VOL_SQZ]` | Struct: DISPERSION_SPREAD (cross-sectional dispersion / alt-vs-leader lag) | Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)
- **Negative Constraints (BANNED next run)**: Chandelier, Omega, Donchian, dnrng30, FundingRate (do NOT reuse these indicators/baskets).

## Exploration Policy (Anti-Tunnel-Vision)
- **Unexplored / Priority Archetypes**: VOL_SQZ, MEAN_REV, DERIV
- **Locked/Exhausted Families (DO NOT RETRY)**: DERIV_ZSCORE:CS_FR_Z60_LowC(2)
- **Rule**: Tag `--hypothesis` with `[ARCHETYPE] <FamilyName>: <economic mechanism>`. Always pass numeric `--params`. Never reuse banned/locked patterns.

## Promoted Pool (2 alphas, formulas hidden to prevent anchor bias)
- **COMBINED EW POOL (2 alphas)**: OOS Sh=2.5387, Ret=49.49%, DD=8.16%, AvgCorr=0.439 | 2026: Sh=0.9434, Ret=5.81%, DD=2.43%
- `alpha_ai_20261212_168` `[TREND_QUAL]`: IS=1.5941 | OOS=2.328 (Ret=49.08%, DD=13.96%, Act=17%)
- `alpha_ai_20261212_25` `[TREND_QUAL]`: IS=1.2947 | OOS=2.0101 (Ret=49.9%, DD=16.32%, Act=25%)

## Recent Failure Diagnosis (Learn & Pivot)
- `alpha_ai_deriv_06` [FAIL_OOS]: **under-active -> broaden trigger/multi-coin** | [DERIV_HYBRID] FRZ60_Macro50_LowCrowd: funding Z-score 
- `alpha_ai_deriv_07` [FAIL_IS]: **weak IS edge -> needs stronger structural filter or new family** | [DERIV_VELOCITY] FRVel_Macro50_LowCrowd: funding veloci
- `alpha_ai_deriv_08` [FAIL_IS]: **weak IS edge -> needs stronger structural filter or new family** | [DERIV_ANTIEUPHORIA] Donch90_AntiEuph: 90d Donchian gat
- `alpha_ai_deriv_09` [FAIL_IS]: **weak IS edge -> needs stronger structural filter or new family** | [DERIV_SPREAD] AltVsBTC_FR_Reset: altcoin funding below
- `alpha_ai_deriv_10` [FAIL_IS]: **no IS edge -> ABANDON family, pivot archetype** | [DERIV_BREADTH] CS_FR_Z30_Breadth: coin-level 30d fundi

## Eval Command (1 line)
`python research_factory\evaluator.py --alpha research_factory\alphas_generated\<name>.py --interval 1d --universe TOP30 --params "..." --hypothesis "[ARCHETYPE] ..."`
# Research Brief (1d) — 2026-12-19 10:14 UTC
- **PAUSE_ACTIVE**: NO
- **Data**: `bluequant_daily` = 20170817..20261109 (3372 days) | IS=1277d, Val(OOS)=548d, Holdout=180d(LOCKED), bars/day=1
- **Budget**: max `2` alphas/run, max `2` attempts/family (anti-tunnel-vision).
- **Gate**: IS>=1.2, OOS>=0.8, OOS/IS>=0.5, RetOOS>=15.0%, DD<=35.0%, Act>=0.15, Corr<0.65, RecentRet>=0.0%, RecentSharpe>=0.0.
- **Spot Rules**: Long-only (`alpha_long_only`, max_w=0.4), fee=15bps, delay=1, univ=TOP30. NO look-ahead (`index <= di - delay`).
- **DataPool Keys**: `open/high/low/close/volume/quote_volume`, `taker_buy_volume/taker_buy_quote_volume/ofi` (Order Flow Imbalance `[-1,1]`), `return`, `btc_beta/idiosyncratic_return/market_excess_return` (causal 20d BTC-beta residual), `funding_rate/open_interest/perp_basis/perp_basis_high/perp_basis_low`.

## Gap-Targeted Discovery (Next Run — Mandatory)
- **Pool Weaknesses**: Idle=45.9% bars (avg alpha Act=20.3%), WorstDD=[20250723..20250802(-9.56%), 20241209..20250504(-7.02%)], WorstMonths=[2025-04(-1.89%), 2026-01(-1.07%)] -> target `delta_sharpe_oos > 0` & profit when pool is idle/drawing down.
- **Target Cell #1**: `[VOL_SQZ]` | Struct: RESIDUAL_VS_BTC (coin return/strength minus BTC beta) | Sizing: Act 60-100% (always-in continuous softmax/inv-vol rotation, NO 0/1 gate)
- **Target Cell #2**: `[MEAN_REV]` | Struct: DISPERSION_SPREAD (cross-sectional dispersion / alt-vs-leader lag) | Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)
- **Negative Constraints (BANNED next run)**: Chandelier, Omega, dnrng30, FundingRate (do NOT reuse these indicators/baskets).

## Exploration Policy (Anti-Tunnel-Vision)
- **Unexplored / Priority Archetypes**: MEAN_REV, VOL_SQZ, DERIV
- **Locked/Exhausted Families (DO NOT RETRY)**: (none yet)
- **Rule**: Tag `--hypothesis` with `[ARCHETYPE] <FamilyName>: <economic mechanism>`. Always pass numeric `--params`. Never reuse banned/locked patterns.

## Promoted Pool (6 alphas, formulas hidden to prevent anchor bias)
- **COMBINED EW POOL (6 alphas)**: OOS Sh=2.2771, Ret=39.63%, DD=9.56%, AvgCorr=0.344 | 2026: Sh=1.2832, Ret=11.76%, DD=4.6%
- `alpha_ai_1d_20261218_39` `[DERIV]`: IS=1.3791 | OOS=1.3131 (Ret=34.79%, DD=26.58%, Act=15%)
- `alpha_ai_1d_20261218_43` `[LEAD_LAG]`: IS=1.3739 | OOS=1.3042 (Ret=27.23%, DD=16.16%, Act=26%)
- `alpha_ai_20261212_168` `[TREND_QUAL]`: IS=1.5941 | OOS=2.328 (Ret=49.08%, DD=13.96%, Act=17%)
- `alpha_ai_1d_20261218_27` `[OFI_FLOW]`: IS=1.3031 | OOS=1.2616 (Ret=39.32%, DD=18.93%, Act=15%)
- `alpha_ai_1d_20261218_28` `[LEAD_LAG]`: IS=1.287 | OOS=1.2357 (Ret=37.45%, DD=22.15%, Act=23%)

## Recent Failure Diagnosis (Learn & Pivot)
- `alpha_ai_1d_20261218_59` [FAIL_IS]: **fee-drag (tvr=45.4%); no IS edge -> ABANDON family, pivot archetype** | [DERIV] EW10_BasisExp7_30_IdioZ_T10: Equal-weighted TOP
- `alpha_ai_1d_20261218_60` [FAIL_OOS]: **failed recent regime -> non-stationary; fee-drag (tvr=39.1%)** | [LEAD_LAG] DualBTCTRX_Tstat40_LowBetaOFI_T10NB: Dual-an
- `alpha_ai_1d_20261218_61` [FAIL_OOS]: **near-miss OOS -> max 1-2 targeted fixes allowed** | [LEAD_LAG] BTCTstat30_ExchangeBeta_BNB: BTC 30d return 
- `alpha_ai_1d_20261218_62` [FAIL_OOS]: **near-miss OOS -> max 1-2 targeted fixes allowed** | [LEAD_LAG] BTCSortino30_ExchangeBeta_BNB: BTC 30d Sorti
- `alpha_ai_1d_20261218_63` [FAIL_OOS]: **weak OOS (0.56) -> pivot to new archetype** | [LEAD_LAG] BTCSortino30_ExchangeBeta_BNB: BTC 30d Sorti

## Eval Command (1 line)
`.venv\Scripts\python.exe research_factory\evaluator.py --alpha research_factory\alphas_generated\<name>.py --interval 1d --universe TOP30 --params "..." --hypothesis "[ARCHETYPE] ..."`
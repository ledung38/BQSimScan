# Research Brief (4h) — 2026-12-18 10:01 UTC
- **PAUSE_ACTIVE**: NO
- **Data**: `bluequant_4h` = NO DATA | IS=510d, Val(OOS)=220d, Holdout=90d(LOCKED), bars/day=6
- **Budget**: max `2` alphas/run, max `2` attempts/family (anti-tunnel-vision).
- **Gate**: IS>=1.2, OOS>=0.8, OOS/IS>=0.5, RetOOS>=15.0%, DD<=35.0%, Act>=0.15, Corr<0.65, RecentRet>=0.0%, RecentSharpe>=0.0.
- **Spot Rules**: Long-only (`alpha_long_only`, max_w=0.4), fee=15bps, delay=1, univ=TOP30. NO look-ahead (`index <= di - delay`).
- **DataPool Keys**: `open/high/low/close/volume/quote_volume`, `taker_buy_volume/taker_buy_quote_volume/ofi` (Order Flow Imbalance `[-1,1]`), `return`, `btc_beta/idiosyncratic_return/market_excess_return` (causal 20d BTC-beta residual), `funding_rate/open_interest/perp_basis/perp_basis_high/perp_basis_low`.

## Gap-Targeted Discovery (Next Run — Mandatory)
- **Pool Weaknesses**: Pool empty -> establish diverse baseline alphas across distinct archetypes.
- **Target Cell #1**: `[CS_MOM]` | Struct: CS_RANK (rank all TOP30 coins cross-sectionally, no single-coin gate) | Sizing: Act 60-100% (always-in continuous softmax/inv-vol rotation, NO 0/1 gate)
- **Target Cell #2**: `[MEAN_REV]` | Struct: RESIDUAL_VS_BTC (coin return/strength minus BTC beta) | Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)

## Exploration Policy (Anti-Tunnel-Vision)
- **Unexplored / Priority Archetypes**: CS_MOM, MEAN_REV, VOL_SQZ, VOL_MICRO, LEAD_LAG, TREND_QUAL, BREADTH, DERIV, SESSION
- **Locked/Exhausted Families (DO NOT RETRY)**: (none yet)
- **Rule**: Tag `--hypothesis` with `[ARCHETYPE] <FamilyName>: <economic mechanism>`. Always pass numeric `--params`. Never reuse banned/locked patterns.

## Promoted Pool (0 alphas, formulas hidden to prevent anchor bias)
- (Empty — first promoted alpha sets the baseline)

## Recent Failure Diagnosis (Learn & Pivot)
- (None yet — start by testing 2 distinct archetypes)

## Eval Command (1 line)
`python research_factory\evaluator.py --alpha research_factory\alphas_generated\<name>.py --interval 4h --universe TOP30 --params "..." --hypothesis "[ARCHETYPE] ..."`
# Research Brief (1h) — 2026-12-18 10:01 UTC
- **PAUSE_ACTIVE**: NO
- **Data**: `bluequant_1h` = 20251110..20261211 (397 days) | IS=255d, Val(OOS)=110d, Holdout=45d(LOCKED), bars/day=24
- **Budget**: max `2` alphas/run, max `2` attempts/family (anti-tunnel-vision).
- **Gate**: IS>=1.2, OOS>=0.8, OOS/IS>=0.5, RetOOS>=15.0%, DD<=35.0%, Act>=0.15, Corr<0.65, RecentRet>=0.0%, RecentSharpe>=0.0.
- **Spot Rules**: Long-only (`alpha_long_only`, max_w=0.4), fee=15bps, delay=1, univ=TOP30. NO look-ahead (`index <= di - delay`).
- **DataPool Keys**: `open/high/low/close/volume/quote_volume`, `taker_buy_volume/taker_buy_quote_volume/ofi` (Order Flow Imbalance `[-1,1]`), `return`, `btc_beta/idiosyncratic_return/market_excess_return` (causal 20d BTC-beta residual), `funding_rate/open_interest/perp_basis/perp_basis_high/perp_basis_low`.

## Gap-Targeted Discovery (Next Run — Mandatory)
- **Pool Weaknesses**: Pool empty -> establish diverse baseline alphas across distinct archetypes.
- **Target Cell #1**: `[CS_MOM]` | Struct: CS_RANK (rank all TOP30 coins cross-sectionally, no single-coin gate) | Sizing: Act 60-100% (always-in continuous softmax/inv-vol rotation, NO 0/1 gate)
- **Target Cell #2**: `[LEAD_LAG]` | Struct: RESIDUAL_VS_BTC (coin return/strength minus BTC beta) | Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)

## Exploration Policy (Anti-Tunnel-Vision)
- **Unexplored / Priority Archetypes**: CS_MOM, LEAD_LAG, TREND_QUAL, DERIV, SESSION
- **Locked/Exhausted Families (DO NOT RETRY)**: (none yet)
- **Rule**: Tag `--hypothesis` with `[ARCHETYPE] <FamilyName>: <economic mechanism>`. Always pass numeric `--params`. Never reuse banned/locked patterns.

## Promoted Pool (0 alphas, formulas hidden to prevent anchor bias)
- (Empty — first promoted alpha sets the baseline)

## Recent Failure Diagnosis (Learn & Pivot)
- `alpha_ai_1h_20261214_01` [FAIL_IS]: **fee-drag (tvr=14.6%); no IS edge -> ABANDON family, pivot archetype** | [VOL_MICRO] VWAP_BuyPress: bottom-up 1h VWAP48+BuyPress
- `alpha_ai_1h_20261214_02` [FAIL_IS]: **fee-drag (tvr=22.1%); no IS edge -> ABANDON family, pivot archetype** | [MEAN_REV] FlushReversal: 1h TOP30 capitulation flush +
- `alpha_ai_1h_20261214_03` [FAIL_IS]: **weak IS edge -> needs stronger structural filter or new family** | [VOL_SQZ] SqueezeBreak72h: fix 1h fee-drag via 12h-step
- `alpha_ai_1h_20261214_04` [FAIL_IS]: **no IS edge -> ABANDON family, pivot archetype** | [BREADTH] NHNL168h_Stepped: fix 1h fee-drag via 12h-ste

## Eval Command (1 line)
`python research_factory\evaluator.py --alpha research_factory\alphas_generated\<name>.py --interval 1h --universe TOP30 --params "..." --hypothesis "[ARCHETYPE] ..."`
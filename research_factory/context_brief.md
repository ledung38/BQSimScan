# Research Brief (1d) — 2026-12-14 14:12 UTC
- **PAUSE_ACTIVE**: NO
- **Data**: `bluequant_daily` = 20170817..20261109 (3372 days) | IS=1277d, OOS=548d, bars/day=1
- **Budget**: max `2` alphas/run, max `2` attempts/family (anti-tunnel-vision).
- **Gate**: IS>=1.2, OOS>=0.8, OOS/IS>=0.5, RetOOS>=15.0%, DD<=35.0%, Act>=0.15, Corr<0.65, RecentRet>=0.0%, RecentSharpe>=0.0.
- **Spot Rules**: Long-only (`alpha_long_only`, max_w=0.4), fee=15bps, delay=1, univ=TOP30. NO look-ahead (`index <= di - delay`).

## Exploration Policy (Anti-Tunnel-Vision)
- **Unexplored / Priority Archetypes**: VOL_SQZ, MEAN_REV, LEAD_LAG
- **Locked/Exhausted Families (DO NOT RETRY)**: DERIV_ZSCORE:CS_FR_Z60_LowC(2)
- **Rule**: Tag every `--hypothesis` with `[ARCHETYPE] <FamilyName>: <lesson applied>`. Never tune a dead family (>2 tries); diagnose weakness and pivot to a NEW archetype + distinct coin-selection.

## Promoted Pool (5 alphas, top 5)
- **COMBINED EW POOL (5 alphas)**: OOS Sh=1.5847, Ret=87.2%, DD=4.63%, AvgCorr=0.3561 | 2026: Sh=0.9191, Ret=42.47%, DD=3.76%
- `alpha_ai_20261212_168`: IS=1.5941 | OOS=1.2838 (Ret=149.63%, DD=13.96%) | F87 Leader Chand14 4.043 h6 + TOP10 SMA20 dnrng30
- `alpha_ai_20261212_61`: IS=1.2109 | OOS=1.1612 (Ret=73.3%, DD=13.01%) | 14d MFI >=70 (5d hold) + log(qv30)/dvol60 top-4 (7d smoothed)
- `alpha_ai_20261212_48`: IS=1.4394 | OOS=1.1203 (Ret=59.05%, DD=6.98%) | 30d Money Flow Index (MFI>=63, 5d hold) rotating into top-3 non-leader log(
- `alpha_ai_20261212_113`: IS=1.569 | OOS=1.032 (Ret=128.36%, DD=14.31%) | NEW BASE F20: 120d NH-NL Breadth ge 0.25 (15d hold) to TOP10 sma15 dnrng30
- `alpha_ai_20261212_25`: IS=1.2947 | OOS=0.8277 (Ret=53.7%, DD=9.03%) | 7d-smoothed top-4 BTC-led defensive rotation with 30d Omega Ratio >= 1.70 (

## Recent Failure Diagnosis (Learn & Pivot)
- `alpha_ai_deriv_06` [FAIL_OOS]: **under-active -> broaden trigger/multi-coin** | [DERIV_HYBRID] FRZ60_Macro50_LowCrowd: funding Z-score 
- `alpha_ai_deriv_07` [FAIL_IS]: **weak IS edge -> needs stronger structural filter or new family** | [DERIV_VELOCITY] FRVel_Macro50_LowCrowd: funding veloci
- `alpha_ai_deriv_08` [FAIL_IS]: **weak IS edge -> needs stronger structural filter or new family** | [DERIV_ANTIEUPHORIA] Donch90_AntiEuph: 90d Donchian gat
- `alpha_ai_deriv_09` [FAIL_IS]: **weak IS edge -> needs stronger structural filter or new family** | [DERIV_SPREAD] AltVsBTC_FR_Reset: altcoin funding below
- `alpha_ai_deriv_10` [FAIL_IS]: **no IS edge -> ABANDON family, pivot archetype** | [DERIV_BREADTH] CS_FR_Z30_Breadth: coin-level 30d fundi

## Eval Command (1 line)
`.venv\Scripts\python.exe research_factory\evaluator.py --alpha research_factory\alphas_generated\<name>.py --interval 1d --universe TOP30 --params "..." --hypothesis "[ARCHETYPE] ..."`
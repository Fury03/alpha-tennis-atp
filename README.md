# alpha-tennis

A pre-match win-probability model for ATP tennis built on surface-weighted Elo,
with a chronological train/validation/test split and a comparison against
three baselines and the Pinnacle closing price.

The question this project answers is **"does a transparent rating model have
signal, and how far is it from the market?"** It is not "how do I make money
betting". The second question only becomes worth asking once the first one
has a clear yes.

## Results (data through June 2026)

Each tour was tuned on its own validation window (Dec 2024 to Nov 2025), then
scored once on its own test window (Dec 2025 to June 2026). Validation chose
the same settings for both tours: K_overall 64, K_surface 24, surface weight 0.5.

### Model vs baselines, all test matches (lower Brier = better)

| model | ATP (n = 6,915) | WTA (n = 3,967) |
|---|---|---|
| coin | 0.2500 | 0.2500 |
| rank_logistic (ranking only) | 0.2185 | 0.2184 |
| elo_default (May 2026 settings) | 0.2180 | 0.2142 |
| elo_overall_only (no surface) | 0.2150 | 0.2134 |
| **elo_surface (tuned)** | **0.2135** | **0.2102** |

The May prototype's 0.2179 reproduces (0.2180). But with those settings it
was **no better than ATP rankings alone**. Tuning on validation fixes that.

### Model vs the closing market (tour-level matches with odds)

| | ATP (n = 1,215) | WTA (n = 1,133) |
|---|---|---|
| rank_logistic | 0.2175 | 0.2130 |
| elo_surface | 0.2095 | 0.2021 |
| **closing market (vig-free)** | **0.1975** | **0.1930** |

**The market is clearly better than the model on both tours.** Betting the
model at edge >= 3% with quarter-Kelly stakes:

| odds taken | ATP bets, ROI (95% CI) | WTA bets, ROI (95% CI) |
|---|---|---|
| sharpest close (Pinnacle, then Betfair, then average) | 847, -7.2% (-16.1% to +2.1%) | 786, -4.7% (-13.6% to +4.4%) |
| bookmaker average | 851, **-13.3% (-23.2% to -3.7%)** | 772, **-14.0% (-23.8% to -4.0%)** |

At the prices a retail bettor actually gets, the losses are statistically
clear. The ~+15% ROI from the May prototype's 30 bets was noise. Betfair
prices are also shown before commission, so the real figures are worse.

Odds source: tennis-data.co.uk stopped publishing Pinnacle prices in mid-
January 2026, so most of the test window uses the Betfair Exchange close
(`--book auto` falls back Pinnacle, then Betfair Exchange, then the bookmaker
average). The results hold for each source separately (`--book BFE`,
`--book Avg`). There are no odds for Challengers, WTA 125s or ITF events.

### Men vs women

![ATP vs WTA](docs/compare_tours.png)

Full tables: [docs/compare_tours_report.md](docs/compare_tours_report.md).

- **The women's tour is not "more random".** For the same pre-match Elo gap,
  favourites win at nearly the same rate on both tours (left panel). WTA
  Brier is slightly *lower* (like for like, best-of-3 tour-level and
  Challenger/125 events: 0.2083 vs 0.2157, with overlapping 95% intervals)
  because WTA matchups are more lopsided (mean |Elo gap| 132 vs 117), not
  because outcomes are more predictable at the same gap.
- **Rankings are a worse guide at the top of the women's game.** Elo's gain
  over rankings is 0.024 at WTA Slams and 0.020 at WTA 1000s, against 0.004
  and 0.013 for the men. That fits players returning from breaks on protected
  or depressed rankings; Elo catches up faster.
- **Best-of-5 is the most predictable format in tennis.** Men's Slam matches
  score 0.1886, lower than anything else, but on only about 250 matches.
- **In the betting universe the two tours are the same**: 250/500 Brier is
  0.2170 for both.
- **Calibration holds for both tours.**
- Small samples per tier (Slams: about 240 matches each) mean tier-level
  differences under about 0.02 are within noise.

## Model

Each player has an **overall** rating and a rating for each **surface**
(hard, clay, grass; carpet counts as hard). After a match, both streams update
independently, each from its own expected score:

```
E = 1 / (1 + 10^((R_loser - R_winner) / 400))
R_winner += K * (1 - E)        R_loser -= K * (1 - E)
K_overall = 24, K_surface = 32 (defaults; can be tuned on validation)
```

A clay match never touches hard or grass ratings, so a clay specialist's clay
strength does not inflate their hard-court number. At prediction time the two
are blended:

```
R_eff = w * R_surface + (1 - w) * R_overall        (default w = 0.7)
P(A beats B) = 1 / (1 + 10^((R_eff_B - R_eff_A) / 400))
```

## Evaluation design

```
|------------- train -------------|----- validation -----|--- test ---|
 ratings warm up, nothing scored    hyperparameters chosen  scored once
                                    here (--tune)
```

- **Walk-forward, no look-ahead.** Every prediction uses ratings as they stood
  before the match. Ratings keep updating through validation and test, as they
  would in live use. Only the choice of hyperparameters is frozen.
- **Symmetric framing.** Sackmann rows are always (winner, loser). Players are
  relabelled alphabetically as `player_a` / `player_b`, so the label carries
  no information about the result.
- **Round ordering.** Sackmann dates every match with the tournament *start*
  date, so matches are ordered by date, then tournament, then round.
- **Cleaning.** Retirements, walkovers, defaults and the March–September 2020
  pandemic window are dropped. Futures are not loaded.

### Baselines (same test rows)

| model | what it tells you |
|---|---|
| `coin` | the floor (Brier 0.25) |
| `rank_logistic` | `sigmoid(β·(log rank_b − log rank_a))`, β fitted on **train only**. If Elo can't beat ATP rankings, it adds nothing. |
| `elo_overall_only` | same Elo with w = 0. Measures what surface ratings add. |
| `elo_default` | the May configuration (24 / 32 / 0.7) |
| `elo_surface` | the chosen model (tuned on validation if `--tune`) |
| `market_pinnacle` | vig-free Pinnacle closing price, on rows with odds. **This is the real benchmark.** |

A betting edge needs the model to compete with `market_pinnacle` on Brier score.
A positive backtest ROI is not enough. The report prints a bootstrap 95%
interval for ROI, and if that interval includes 0, no edge has been shown.

## Repo layout

```
alpha_tennis/          library code
  config.py            every tunable number, with reasons
  data.py              load / clean / chronological sort / symmetrize
  elo.py               EloEngine (JSON save/load)
  backtest.py          splits, walk-forward, tuning
  baselines.py         rank logistic
  odds.py              tennis-data loader, cross-source name keys, odds join
  betting.py           vig removal, edge, Kelly, PnL, bootstrap CI
  metrics.py           Brier, log-loss, accuracy, calibration
  synthetic.py         fake data with known true probabilities
  analysis.py          tier mapping and breakdowns for compare_tours
scripts/
  backtest.py          the experiment: split, tune, compare, report
  compare_tours.py     men vs women, like-for-like breakdowns
  save_ratings.py      train on all history, write ratings JSON
  predict_today.py     price upcoming matches against live Pinnacle odds
  combine_odds.py      merge yearly tennis-data spreadsheets
tests/                 pytest suite
```

## Running it

```bash
pip install -r requirements.txt
pytest                                     # a few seconds

# no data needed: the whole pipeline on synthetic matches
python scripts/backtest.py --demo --tune
```

With real data:

```bash
# 1. Match results (gitignored, not ours to redistribute): download
#    atp_matches_YYYY.csv and atp_matches_qual_chall_YYYY.csv into data/tennis_atp
#    from the atp/ folder of huggingface.co/datasets/Aneeshers/tennis-sackmann-archive

# 2. Odds: download yearly .xlsx files from tennis-data.co.uk/alldata.php
python scripts/combine_odds.py data/odds/2025.xlsx data/odds/2026.xlsx \
    --out data/odds_atp.csv

# 3. Experiment
python scripts/backtest.py --data-dir data/tennis_atp --odds data/odds_atp.csv \
    --val-months 12 --test-months 6 --tune --filter-levels

# Women: same steps with --tour wta, data/tennis_wta (wta/ folder of the
# mirror: wta_matches_YYYY.csv + wta_matches_qual_itf_YYYY.csv) and the
# women's tennis-data files. Then compare:
python scripts/compare_tours.py --atp-dir data/tennis_atp --wta-dir data/tennis_wta

# 4. Live paper trading
python scripts/save_ratings.py --params-from outputs/run_config.json
export ODDS_API_KEY=...
python scripts/predict_today.py --hours-ahead 24
```

## Changes from the May 2026 prototype

Bugs found while rebuilding:

1. **Odds join window.** The prototype joined odds on ±1 day. Sackmann's date
   is the tournament start, so most matches after round one never matched.
   This is the likely reason the odds test produced only 30 bets. The join
   window is now −1 to +16 days.
2. **Name keys.** `"De Minaur A."` was keyed as `"de a"`, which never matched
   `"Alex de Minaur"`. Multi-word and hyphenated surnames now match
   (tested on de Minaur, Auger-Aliassime, Bautista Agut, Davidovich Fokina,
   del Potro and accented names).
3. **Order within a tournament.** Sorting on the start date alone left the
   order of matches within an event undefined. Matches are now sorted by
   round.
4. **Ambiguous surnames in live matching.** The last-name fallback could send
   "Zverev" to the wrong brother. Fuzzy matches must now be clearly ahead of
   the runner-up, and a surname match must identify exactly one player.
5. **Date parsing.** UK `dd/mm/yyyy` and ISO dates are now handled
   explicitly. In pandas' `mixed` mode, `dayfirst=True` reads `2019-09-01` as
   9 January.

Additions:

- Train / validation / test split with tuning on validation only
- Four baselines plus the market comparison
- Bootstrap confidence interval on backtest ROI
- Ratings saved as JSON instead of pickle
- Count of prior matches per player, to flag thin-history predictions
- A pytest suite, including tests that check for look-ahead and that tuning never
  reads test data

## Known limitations

- tennis-data.co.uk has no Challenger, WTA 125 or ITF odds, so the market
  comparison covers tour-level main draws only.
- Women's data drops ITF events below $60k, the equivalent of leaving out
  men's Futures.
- Closing odds only, so true closing-line value (price taken vs close) is not
  measurable yet. That needs live snapshots from `predict_today.py`.
- Surface inference for live matches is a keyword list.
- Ratings for players with few matches stay near 1500, so those predictions
  are close to 50/50. `n_prior_min` shows how many players this affects.

## Next steps (one at a time, keep only what improves validation Brier)

The model is about 0.01 Brier behind the market on both tours. Candidates, in order:
K that shrinks with match count (validation keeps choosing the largest K),
margin of victory (games won), Bo3 vs Bo5, isotonic calibration, and
rolling-origin cross-validation across several test windows.

## Data and references

- Results: Jeff Sackmann, [tennis_atp](https://github.com/JeffSackmann/tennis_atp) (CC BY-NC-SA 4.0)
- Odds: [tennis-data.co.uk](http://www.tennis-data.co.uk/alldata.php)
- Kovalchik (2016), *Searching for the GOAT of tennis win prediction*, JQAS
- Klaassen & Magnus (2003), *Forecasting the winner of a tennis match*, EJOR

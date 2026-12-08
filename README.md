# alpha-tennis

A pre-match win-probability model for ATP tennis built on surface-weighted Elo,
with a chronological train/validation/test split and a comparison against
three baselines and the Pinnacle closing price.

The question this project answers is **"does a transparent rating model have
signal, and how far is it from the market?"** It is not "how do I make money
betting". The second question only becomes worth asking once the first one
has a clear yes.

## Results (ATP main tour and Challengers, data through June 2026)

130,076 cleaned matches from 2015 to 2026. Validation: Dec 2024 to Nov 2025.
Test: 6,915 matches from Dec 2025 to June 2026, scored once.

| model | Brier | log-loss | accuracy |
|---|---|---|---|
| coin | 0.2500 | 0.6931 | 0.500 |
| rank_logistic (ATP ranking only) | 0.2185 | 0.6271 | 0.649 |
| elo_default (May 2026 settings: K 24/32, w 0.7) | 0.2180 | 0.6256 | 0.651 |
| elo_overall_only (tuned K, no surface) | 0.2150 | 0.6203 | 0.660 |
| **elo_surface (tuned: K 64/24, w 0.5)** | **0.2135** | **0.6153** | **0.661** |

What the table shows:

- The May prototype's 0.2179 reproduces (0.2180). But with those settings
  Elo was **no better than ATP rankings alone**.
- Validation-tuned K values move the model clearly ahead of rankings. Most of
  the gain comes from faster-moving overall ratings. The surface blend adds a
  further 0.0015.
- 12.9% of test matches involve a player with fewer than 10 prior matches.
  Those predictions are close to 50/50.
- **Not yet compared with the market.** The tennis-data.co.uk odds have not
  been run through this version yet.

Data came from a [Hugging Face mirror](https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive)
of Sackmann's archive. The original GitHub repo returned 404 in December 2026.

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
scripts/
  backtest.py          the experiment: split, tune, compare, report
  save_ratings.py      train on all history, write ratings JSON
  predict_today.py     price upcoming matches against live Pinnacle odds
  combine_odds.py      merge yearly tennis-data spreadsheets
tests/                 49 tests (pytest)
```

## Running it

```bash
pip install -r requirements.txt
pytest                                     # 49 tests, a few seconds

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
- 49 tests, including tests that check for look-ahead and that tuning never
  reads test data

## Known limitations

- tennis-data.co.uk has no Challenger odds, so the market comparison covers
  ATP main-tour rows only.
- Closing odds only, so true closing-line value (price taken vs close) is not
  measurable yet. That needs live snapshots from `predict_today.py`.
- Surface inference for live matches is a keyword list.
- Ratings for players with few matches stay near 1500, so those predictions
  are close to 50/50. `n_prior_min` shows how many players this affects.

## Next steps (one at a time, keep only what improves validation Brier)

Recency decay, margin-of-victory K, Bo3 vs Bo5, isotonic calibration,
rolling-origin cross-validation across several test windows.

## Data and references

- Results: Jeff Sackmann, [tennis_atp](https://github.com/JeffSackmann/tennis_atp) (CC BY-NC-SA 4.0)
- Odds: [tennis-data.co.uk](http://www.tennis-data.co.uk/alldata.php)
- Kovalchik (2016), *Searching for the GOAT of tennis win prediction*, JQAS
- Klaassen & Magnus (2003), *Forecasting the winner of a tennis match*, EJOR

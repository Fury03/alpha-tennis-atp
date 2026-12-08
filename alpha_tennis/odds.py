"""tennis-data.co.uk odds: loading, name keys and joining onto Sackmann rows."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ODDS_DATE_WINDOW_AFTER, ODDS_DATE_WINDOW_BEFORE


# Preference order for book="auto". tennis-data stopped publishing Pinnacle
# (PS) in mid-January 2026; Betfair Exchange (BFE) is the sharpest source
# left after that, and Avg (mean across bookmakers) is always present.
BOOK_PRIORITY = ("PS", "BFE", "Avg")


def load_odds(path: str | Path, book: str = "auto") -> pd.DataFrame:
    """Load a combined tennis-data CSV (see scripts/combine_odds.py).

    book: column prefix ("PS" = Pinnacle, "BFE" = Betfair Exchange,
    "Avg" = bookmaker average, "B365", "Max"), or "auto" to take, per match,
    the first of BOOK_PRIORITY that has both prices. Adds odds_winner,
    odds_loser and odds_source.
    """
    df = pd.read_csv(path)
    df["Date"] = parse_dates(df["Date"])
    books = BOOK_PRIORITY if book == "auto" else (book,)
    df["odds_winner"] = np.nan
    df["odds_loser"] = np.nan
    df["odds_source"] = None
    for b in books:
        w, l = f"{b}W", f"{b}L"
        if w not in df.columns or l not in df.columns:
            continue
        ow, ol = pd.to_numeric(df[w], errors="coerce"), pd.to_numeric(df[l], errors="coerce")
        take = df["odds_winner"].isna() & ow.notna() & ol.notna() & (ow > 1) & (ol > 1)
        df.loc[take, "odds_winner"] = ow[take]
        df.loc[take, "odds_loser"] = ol[take]
        df.loc[take, "odds_source"] = b
    return df.dropna(subset=["Date", "Winner", "Loser"])


def parse_dates(s: pd.Series) -> pd.Series:
    """ISO (2019-09-01) if the strings look ISO, else UK day-first (01/09/2019).

    Never pass dayfirst=True to ISO strings: in pandas 'mixed' mode it turns
    2019-09-01 into 9 January.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    text = s.astype(str)
    if text.str.match(r"^\d{4}-\d{2}-\d{2}").all():
        return pd.to_datetime(text.str[:10], format="%Y-%m-%d", errors="coerce")
    return pd.to_datetime(text, dayfirst=True, format="mixed", errors="coerce")


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def name_keys(name: str) -> tuple[str, str] | None:
    """Two matching keys for a player name, from either source.

    Sackmann:    'Felix Auger Aliassime'  ->  first name, then surname
    tennis-data: 'Auger-Aliassime F.'     ->  surname, then initial(s)

    Returns (full_key, short_key):
      full_key  = whole surname with spaces/hyphens removed + first initial
                  ('augeraliassime f')
      short_key = last surname word + first initial ('aliassime f'), the
                  fallback for names like 'Juan Martin del Potro'.

    The May version used only the first word of a tennis-data name, so
    'De Minaur A.' became 'de a' and never matched 'Alex de Minaur'.
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    raw = _ascii(str(name)).strip()
    if not raw:
        return None
    tokens = raw.replace(".", ". ").split()
    is_initial = [bool(re.fullmatch(r"[A-Za-z](\.|-[A-Za-z]\.?)?", t)) for t in tokens]

    if len(tokens) >= 2 and is_initial[-1]:
        # tennis-data style: surname words, then initials
        cut = len(tokens)
        while cut > 0 and is_initial[cut - 1]:
            cut -= 1
        surname_tokens = tokens[:cut]
        initial = tokens[cut][0]
    elif len(tokens) >= 2:
        # Sackmann style: first name, then surname words
        surname_tokens = tokens[1:]
        initial = tokens[0][0]
    else:
        surname_tokens, initial = tokens, ""

    words = [w for t in surname_tokens for w in re.split(r"[-']", t) if w]
    if not words:
        return None
    full = "".join(words).lower()
    return (f"{full} {initial.lower()}".strip(), f"{words[-1].lower()} {initial.lower()}".strip())


def attach_odds(log: pd.DataFrame, odds: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Add odds_a / odds_b to a prediction log (needs date, player_a, player_b).

    A row matches an odds row with the same player pair whose Date lies in
    [tourney_date - 1 day, tourney_date + 16 days]. The May version used
    +/- 1 day, but Sackmann's date is the tournament START, so most matches
    after the first round failed to match. That is the most likely reason
    the May odds test only produced 30 bets.
    """
    index: dict[str, dict] = {"full": defaultdict(list), "short": defaultdict(list)}
    src_col = odds["odds_source"] if "odds_source" in odds.columns else [None] * len(odds)
    for date, w, l, ow, ol, src in zip(odds["Date"], odds["Winner"], odds["Loser"],
                                       odds["odds_winner"], odds["odds_loser"], src_col):
        if pd.isna(ow) or pd.isna(ol):
            continue
        kw, kl = name_keys(w), name_keys(l)
        if not kw or not kl:
            continue
        for i, kind in enumerate(("full", "short")):
            index[kind][frozenset((kw[i], kl[i]))].append((date, kw[i], ow, ol, src))

    odds_a, odds_b, sources = [], [], []
    for date, a, b in zip(log["date"], log["player_a"], log["player_b"]):
        ka, kb = name_keys(a), name_keys(b)
        hit = None
        if ka and kb:
            for i, kind in enumerate(("full", "short")):
                if ka[i] == kb[i]:
                    continue
                cands = [c for c in index[kind].get(frozenset((ka[i], kb[i])), [])
                         if date - ODDS_DATE_WINDOW_BEFORE <= c[0] <= date + ODDS_DATE_WINDOW_AFTER]
                if cands:
                    c = min(cands, key=lambda c: abs(c[0] - date))
                    hit = ((c[2], c[3]) if c[1] == ka[i] else (c[3], c[2])) + (c[4],)
                    break
        odds_a.append(hit[0] if hit else np.nan)
        odds_b.append(hit[1] if hit else np.nan)
        sources.append(hit[2] if hit else None)

    out = log.copy()
    out["odds_a"] = odds_a
    out["odds_b"] = odds_b
    out["odds_source"] = sources
    if verbose and len(out):
        n = int(out["odds_a"].notna().sum())
        print(f"[odds] matched {n:,}/{len(out):,} rows ({n / len(out):.1%})")
    return out

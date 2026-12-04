"""
Churn model v7 (final): a sharper Markov model and sturdier validation (built on v6).

What changed in v7
------------------
1. gen_markov_pp: four small Poisson models forecast each user's visits to Downgrade,
   Roll Advert, Settings and Thumbs Down over the next 10 days (instead of total clicks x
   historical share), then P(churn) = 1 - exp(- sum of visits x risk per visit).
2. Better "risk per click" for the Markov models, chosen on early training cutoffs only:
   - recent shares: the last 14 days, pulled towards the user's whole history, itself
     pulled towards the free/paid average (two-level shrinkage);
   - plan switching: risk per visit mixed between its free and paid values according to
     the share of the last 14 days the user spent on each plan.
3. A third validation cutoff (4 Nov); learned blends (greedy, stack) are checked
   leave-one-cutoff-out. "Mean AUC on 31 Oct + 10 Nov" is printed to compare with v6 (0.717).
4. The recency-weight control is dropped (it was confirmed twice: weights help a little).
Outputs: submission/hybrid_v7_submission.csv, hybrid_v7_submission_flagshare.csv,
hybrid_v7_scores.csv (v6 files are no longer touched).

v6 notes (still apply)
----------------------
Churn model v6: Markov-style generative model + learned blends (built on v5).

What changed in v6
------------------
1. gen_markov, a generative model that follows how churn happens:
       P(churn) = 1 - exp( - future clicks x share of risky clicks x risk per risky click )
   - future clicks over the next 10 days: a small Poisson model trained on what users
     actually did after each cutoff (recent rates, recency, free/paid...);
   - each user's share of clicks on each risky page, from their own history, pulled
     towards the average of their free/paid group when the history is short
     (Bayesian shrinkage, strength chosen on early training cutoffs only);
   - risk per risky click from the click model (as in v5).
2. Click model: targeted history features (ads per session, days since the last ad /
   Downgrade visit, upgrades and downgrades submitted, playlist additions).
3. Recent cutoffs weigh more in training (half-life 21 days, --recency-halflife),
   because churn drifts down over time and the test window is the latest. An unweighted
   copy of the main boosting model is validated as a control.
4. Blends learned from validation instead of fixed:
   - blend4fix: v5's blend4 with gen_rate instead of gen_tm (the stronger one);
   - blend_greedy: members added one by one while the AUC improves;
   - stack: non-negative weights per member.
   Greedy and stack are evaluated honestly: chosen on one validation cutoff, scored on
   the other (and vice versa).
5. Outputs (the base-rate correction is gone: it failed on validation and on Kaggle):
   submission/hybrid_v6_submission.csv           validated threshold
   submission/hybrid_v6_submission_flagshare.csv flags the same share of users as in validation
   submission/hybrid_v6_scores.csv

v5 notes (still apply)
----------------------
Churn model v5: a click-level risk model at the core (generative), combined with v4.

What the process diagnostics showed (churn_process_diagnostics.py)
--------------------------------------------------------------------
- Churn is a "Cancel" click right after a Downgrade / Roll Advert / Settings /
  Thumbs Down visit. The MOMENT of the click does not matter (previous page,
  position or time in the session, hour, weekday add nothing), but the USER does:
  the user's history raises the click-level AUC from 0.687 to 0.725.
- Users have a personal page mix (risk per event correlates 0.26-0.32 between
  the two halves of the data), and future exposure explains churn much better
  than future volume (oracle AUC 0.813 vs 0.722).

The v5 engine
-------------
1. Click model: P(next click is Cancel | risky page, free/paid, user history),
   learned from ~675k visits and ~4.3k cancellations (instead of ~700 churners
   per window). At EVERY cutoff it is retrained on visits before that cutoff
   only, so no row ever benefits from its own future.
2. Personal risk per click for each of the 4 pages, for every user and cutoff.
3. Expected cancels in the next 10 days = sum over pages of
   (expected visits) x (personal risk per click), with expected visits from
   recent rates (14 days, whole history) or from Timestral's forecasts; then
   P(churn) = 1 - exp(-expected cancels). These are standalone generative models
   (gen_rate, gen_tm) and also features for the v4 models.
4. blend4 = v4's blend3 + the generative model.
5. Population: users with >= 20 events in the 10 days after the cutoff
   (--min-return-events), between the two rules that matched the test users
   best (>= 10 and >= 30 events).

Outputs: submission/hybrid_v5_submission.csv (validated threshold),
hybrid_v5_submission_shift.csv (base-rate corrected, for reference),
hybrid_v5_scores.csv. The v2-v4 Timestral cache is reused.

v4 notes (still apply)
----------------------
Hybrid churn model v4: v3, trained and validated on the same kind of users as the test set.

What changed in v4
------------------
The test users are not a random sample of not-yet-cancelled users. Their recency
profile matches training users who show up again in the 10 days after the
cutoff (share gone 7+ days: 22% test vs 25% "returning" train vs 31% all train),
which makes sense: the grading needs users who can still cancel after 20 Nov,
and a churner always "returns" (cancelling is itself a visit).

So at every cutoff v4 keeps only users with at least one event in the 10 days
after it (--population returning, the default). Features still use only data
before the cutoff; only the choice of rows changes, to match how the test users
were picked. Consequences:
  - the ~25% of training rows that never come back (all non-churners, easy
    negatives) are gone, so AUCs are LOWER than in v3: that is the honest number
    for the graded population, not a regression;
  - validation has the right churn rate (~5.8% instead of ~4.3%), so the
    validated threshold is the one to submit: submission/hybrid_v4_submission.csv.
    The base-rate-corrected variant is still written for reference
    (hybrid_v4_submission_shift.csv).
--population all reproduces v3. The v2/v3 Timestral cache is reused.

v3 notes (still apply)
----------------------
Hybrid churn model v3: predict each user's future cancel exposure, then churn.

Background (from the v2 run)
----------------------------
"Cancel" is a random click that follows Downgrade, Roll Advert, Settings or
Thumbs Down with a small fixed probability. A user's churn risk is therefore
their *exposure*: how often they will visit those pages in the next 10 days,
weighted by P(next click is Cancel | page, paid/free). In v2:
  - the exposure models clearly beat the baseline (AUC 0.743 vs 0.68);
  - an 8-feature exposure logistic model was as good as boosting on 113 features;
  - the ceiling (AUC if future exposure were known exactly) was ~0.85, so the
    remaining gap is in *forecasting exposure*;
  - test users are ~50% more active than training users, and the model flagged
    47% of them vs ~28% in validation.

What v3 adds
------------
1. Exposure regression: a gradient-boosting model (Poisson loss) trained to
   predict the exposure each user actually had in the 10 days after each
   cutoff. That target uses every pre-cancel page visit instead of ~700
   churners per window, so it is far less noisy than the churn label. Its
   prediction turns into a churn score 1 - exp(-10 * predicted daily exposure).
2. Blends of models on a common scale: each model's score is mapped through the
   distribution of its own validation scores (a fixed reference, so test scores
   are mapped the same way) and averaged.
     blend2 = boosting + exposure logistic (like v2)
     blend3 = boosting + exposure logistic + exposure regression
3. Threshold corrected for the train/test shift. For balanced accuracy the best
   threshold on a calibrated probability is close to the base rate, so a test
   population with more churners needs a *higher* threshold. Scores are
   calibrated (isotonic regression on validation predictions), the test base
   rate is estimated from the calibrated test predictions, and the validated
   threshold is shifted accordingly. The correction is checked on validation
   (tuned on 31 Oct, applied to 10 Nov) and BOTH submissions are written:
     submission/hybrid_v3_submission.csv          (shift-corrected threshold)
     submission/hybrid_v3_submission_noshift.csv  (validated threshold as is)
4. Timestral features are identical to v2, so the v2 cache in
   data/timestral_cache/ is reused (no 3-hour forecasting step). Optional
   --fast-timestral turns off Timestral's mirrored second pass (~2x faster,
   separate cache) and --device mps uses the Mac GPU.

Setup (one time, in the project venv, Python >= 3.10):
    uv pip install "git+https://github.com/mistralai/timestral.git" \
        pandas pyarrow scikit-learn kagglehub python-dotenv

Run from the project folder:
    .venv/bin/python timestral_hybrid_v7.py                       # reuses the Timestral cache
    .venv/bin/python timestral_hybrid_v7.py --no-timestral        # without Timestral
    .venv/bin/python timestral_hybrid_v7.py --min-return-events 1 # v4 population
"""

import argparse
import functools
import os
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DATA_START = pd.Timestamp("2018-10-01")
TEST_CUTOFF = pd.Timestamp("2018-11-20")
HORIZON = 10                      # churn window after the cutoff, in days
HAND_WINDOW = 14                  # longest fixed hand-feature window (complete for every cutoff)
DSL_CAP = HAND_WINDOW + 1         # days_since_last_event is capped (same scale train/test)
BACKTEST_DAYS = 7                 # Timestral "surprise" window
BASELINE_ACTIVE_DAYS = 20         # population of 03_baseline_model.ipynb
VALIDATION_CUTOFFS = pd.to_datetime(["2018-10-31", "2018-11-04", "2018-11-10"])
COMPARE_CUTOFFS = pd.to_datetime(["2018-10-31", "2018-11-10"])   # the two cutoffs used up to v6
WEIGHTS_UNTIL = VALIDATION_CUTOFFS[0]   # transition table uses events before this date only
N_FOLDS = 5
N_BOOTSTRAP = 300
CHURN_PAGE = "Cancellation Confirmation"
CANCEL_PAGE = "Cancel"
MIN_VISITS_FOR_WEIGHT = 500       # pages seen less often than this get weight 0 (too noisy)
SEED = 42

# Series forecast jointly by Timestral (pages or cube channels summed per day).
# Keep identical to v2 so the v2 Timestral cache is reused.
TM_VARIATES = {
    "songs": ["NextSong"],
    "exposure": ["cancel_exposure"],
    "downgrade": ["Downgrade"],
    "settings": ["Settings"],
    "adverts": ["Roll Advert"],
    "thumbs_down": ["Thumbs Down"],
}
TM_EPS = {"exposure": 0.001}      # smoothing for ratios (default 0.1 events/day)
# Pages turned into "per song" ratios over the 14-day window.
RATIO_PAGES = ["Thumbs Down", "Thumbs Up", "Roll Advert", "Add to Playlist", "Add Friend",
               "Help", "Error", "Downgrade", "Settings", "Home", "Logout", "Upgrade"]
# Channels turned into long-run daily rates over each user's whole history.
RATE_CHANNELS = ["NextSong", "Downgrade", "Settings", "Roll Advert", "Thumbs Down",
                 "Thumbs Up", "Add to Playlist", "Home", "Help", "Error", "Upgrade",
                 "cancel_exposure", "sessions", "listen_seconds"]


def slug(name):
    return name.lower().replace(" ", "_")


# ------------------------------------------------------- progress & timing --

T_START = time.perf_counter()
TIMINGS = defaultdict(float)      # total seconds per step label, summarised at the end


def fmt_seconds(s):
    return f"{s:.1f}s" if s < 60 else f"{int(s // 60)}m{int(s % 60):02d}s"


def log(msg, indent=0):
    elapsed = fmt_seconds(time.perf_counter() - T_START)
    print(f"[{elapsed:>7}] {'  ' * indent}{msg}", flush=True)


@contextmanager
def step(label, indent=0, key=None, record=True):
    """Print when a step starts and ends, and add its duration to TIMINGS[key or label]
    (record=False for steps whose sub-steps are already timed, to avoid double counting)."""
    log(f"> {label}...", indent)
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if record:
        TIMINGS[key or label] += dt
    log(f"done: {label} ({fmt_seconds(dt)})", indent)


def print_timing_summary():
    total = time.perf_counter() - T_START
    print("\n" + "=" * 64)
    print(f"Timing summary (total {fmt_seconds(total)}), slowest first:")
    for label, secs in sorted(TIMINGS.items(), key=lambda kv: -kv[1]):
        print(f"  {fmt_seconds(secs):>8}  {100 * secs / total:5.1f}%  {label}")
    print("=" * 64)


BASELINE_FEATURES = ["events_14d", "active_days_14d", "nextsong_14d", "sessions_14d",
                     "days_since_last_event", "account_age_days"]
EXPOSURE_LR_FEATURES = ["rate_all_cancel_exposure", "cancel_exposure_14d", "cancel_exposure_7d",
                        "cancel_exposure_3d", "rate_all_events", "active_share_all",
                        "days_since_last_event", "paid_now"]
META_COLUMNS = ["userId", "cutoff", "target", "active_recent", "fold", "expo_rate", "expo_days",
                "vol_rate", "fut_downgrade_rate", "fut_roll_advert_rate", "fut_settings_rate",
                "fut_thumbs_down_rate"]

# Click-level risk model (v5).
RISK_PAGES = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down"]
HISTORY_PAGES = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down", "Thumbs Up", "Error", "Help",
                 "Submit Downgrade", "Submit Upgrade", "Add to Playlist"]
TM_PAGE_VARIATES = {"Downgrade": "downgrade", "Roll Advert": "adverts", "Settings": "settings",
                    "Thumbs Down": "thumbs_down"}
CLICK_FEATURES = (["page_code", "paid", "log_events_before", "account_age_days"]
                  + [f"n_{slug(p)}_before" for p in HISTORY_PAGES]
                  + [f"share_{slug(p)}_before" for p in HISTORY_PAGES]
                  + ["log_sessions_before", "ads_per_session", "days_since_roll_advert",
                     "days_since_downgrade"])
NO_HISTORY_DAYS = 60             # "days since last ..." when it never happened
MARKOV_ALPHAS = (50, 200, 1000)  # shrinkage strength (pseudo-events) tried for gen_markov
MARKOV_BETAS = (30, 100, 300)    # pull of the last-14-days shares towards the whole history
VOLUME_FEATURES = ["events_3d", "events_7d", "events_14d", "active_days_3d", "active_days_7d",
                   "active_days_14d", "sessions_3d", "sessions_7d", "sessions_14d", "rate_all_events",
                   "rate_all_sessions", "active_share_all", "days_since_last_event", "trend_events_7v7",
                   "trend_active_7v7", "paid_now", "account_age_days", "std_daily_songs_14d",
                   "events_per_session_14d", "listen_hours_per_active_day_14d"]
MONOTONE_PREFIXES = ("risk_", "intensity_", "p_gen_", "tm_intensity", "tm_p_gen", "markov_",
                     "cancel_exposure_", "rate_all_cancel_exposure", "p_naive_",
                     "tm_exposure_fc_mean_raw", "tm_p_churn")
MODEL_CHOICES = ["lr_baseline", "lr_exposure", "hgb_hand", "hgb_timestral", "exposure_reg",
                 "gen_rate", "gen_tm", "gen_markov", "gen_markov_pp",
                 "blend4fix", "blend_greedy", "stack",
                 "blend2", "blend3"]


# --------------------------------------------------------------------- args --

def parse_args():
    p = argparse.ArgumentParser(description="Final churn model (v7): per-page Markov model + learned blends.")
    p.add_argument("--model", default="mistralai/Timestral-28M",
                   help="Timestral repo id: -5M / -28M (default, fast) / -123M / -209M")
    p.add_argument("--device", default="cpu", help="cpu, cuda or mps (Mac GPU)")
    p.add_argument("--batch-size", type=int, default=512, help="series per Timestral call")
    p.add_argument("--context-days", type=int, default=40,
                   help="Timestral context length (days before the data start are NaN)")
    p.add_argument("--fast-timestral", action="store_true",
                   help="skip Timestral's mirrored second pass (~2x faster, separate cache)")
    p.add_argument("--cutoff-step", type=int, default=2, help="days between training cutoffs")
    p.add_argument("--population", default="returning", choices=["returning", "all"],
                   help="returning (default): training/validation rows only for users seen in the\n"
                        "10 days after the cutoff, like the test users; all: every not-cancelled user")
    p.add_argument("--recency-halflife", type=float, default=21,
                   help="training weight halves every N days back from the latest cutoff (0 = off)")
    p.add_argument("--min-return-events", type=int, default=20,
                   help="with --population returning: minimum number of events in the 10 days after\n"
                        "the cutoff (20 = between the best-matching rules; 1 = v4)")
    p.add_argument("--no-timestral", action="store_true", help="hand-crafted features only")
    p.add_argument("--no-covariates", action="store_true",
                   help="do not pass the weekend / paid-level covariates to Timestral")
    p.add_argument("--threshold-metric", default="balanced_accuracy",
                   choices=["balanced_accuracy", "f1"], help="what the churn threshold maximises")
    p.add_argument("--force-model", default=None, choices=MODEL_CHOICES,
                   help="use this model for the submission instead of the best validated one")
    p.add_argument("--final-seeds", type=int, default=3, help="seeds averaged in the final model")
    p.add_argument("--sample-users", type=int, default=None,
                   help="only use N random training users (smoke test)")
    p.add_argument("--data-dir", default=None,
                   help="folder with train.parquet, test.parquet, example_submission.csv "
                        "(default: download with kagglehub)")
    return p.parse_args()


# --------------------------------------------------------------------- data --

def load_data(data_dir):
    if data_dir is None:
        import kagglehub
        from dotenv import load_dotenv
        load_dotenv()  # KAGGLE_API_TOKEN lives in .env
        with step("locating / downloading the Kaggle data", 1, key="load: kaggle download"):
            data_dir = kagglehub.competition_download("churn-prediction-26-27")
    wanted = ["userId", "time", "page", "sessionId", "itemInSession", "registration",
              "level", "length", "gender"]

    def read(name):
        path = os.path.join(data_dir, name)
        cols = [c for c in wanted if c in pq.read_schema(path).names]
        with step(f"reading {name}", 1, key=f"load: read {name}"):
            df = pd.read_parquet(path, columns=cols)
            df["userId"] = df["userId"].astype(str)  # text in the parquets
        log(f"{name}: {len(df):,} events, {df['userId'].nunique():,} users", 2)
        return df

    train, test = read("train.parquet"), read("test.parquet")
    example = pd.read_csv(os.path.join(data_dir, "example_submission.csv"),
                          usecols=["id"], dtype={"id": str})
    log(f"example_submission.csv: {len(example):,} ids to predict", 2)
    return train, test, example


def find_logged_out_users(test, train_pages):
    """Visitors with pages that exist only in the test file (Login / Register...).
    Same rule as 02_rolling_dataset_test.ipynb; they get target 0."""
    only_in_test = set(test["page"].unique()) - train_pages
    ids = test.loc[test["page"].isin(only_in_test), "userId"].unique().tolist()
    if len(ids) != 1:
        log(f"note: expected 1 logged-out user, found {len(ids)}", 1)
    return set(ids)


def paid_code(events):
    if "level" in events:
        return (events["level"] == "paid").to_numpy().astype(int)
    return np.zeros(len(events), dtype=int)


def cancel_transition_table(train_ev, pages, until):
    """P(next click in the session is Cancel | page, free=0/paid=1), shape (2, len(pages)).
    Estimated on events before `until` only, so validation targets are never seen."""
    ev = train_ev.loc[train_ev["time"] < until]
    order = ["userId", "sessionId", "itemInSession" if "itemInSession" in ev else "time"]
    ev = ev.sort_values(order, kind="stable")
    nxt = ev.groupby(["userId", "sessionId"], sort=False)["page"].shift(-1)
    is_cancel = nxt.eq(CANCEL_PAGE).to_numpy(dtype=float)
    level = paid_code(ev)
    code = pd.Index(pages).get_indexer(ev["page"])
    table = np.zeros((2, len(pages)))
    for lvl in (0, 1):
        m = (code >= 0) & (level == lvl)
        num = np.bincount(code[m], weights=is_cancel[m], minlength=len(pages))
        den = np.bincount(code[m], minlength=len(pages))
        table[lvl] = np.where(den >= MIN_VISITS_FOR_WEIGHT, num / np.maximum(den, 1), 0.0)
    return table


def print_transition_table(table, pages):
    rows = [(pages[j], table[0, j], table[1, j]) for j in range(len(pages)) if table[:, j].any()]
    rows.sort(key=lambda r: -max(r[1], r[2]))
    log("P(next click is Cancel | page), free vs paid users:", 1)
    for page, free, paid in rows:
        log(f"{page:<16} free {free:.4f}   paid {paid:.4f}", 2)


def event_exposure(events, pages, table):
    """Per-event weight = P(next click is Cancel | page, level); 0 for other pages."""
    code = pd.Index(pages).get_indexer(events["page"])
    w = np.zeros(len(events))
    ok = code >= 0
    w[ok] = table[paid_code(events)[ok], code[ok]]
    return w


class Cube:
    """Per-user daily activity, shared by every cutoff of one split."""

    EXTRA = ["listen_seconds", "sessions", "cancel_exposure"]

    def __init__(self, events, feature_pages, end, table, name=""):
        tag = f"cube {name}: "
        n_days = (end - DATA_START).days
        with step(tag + "filtering and sorting events", 2, key="cube: filter + sort"):
            ev = events[events["page"].isin(feature_pages) & (events["time"] < end)
                        & (events["time"] >= DATA_START)]
            ev = ev.sort_values("time", kind="stable")
        t_counts = time.perf_counter()
        self.users = pd.Index(sorted(ev["userId"].unique()), name="userId")
        self.pages = sorted(feature_pages)
        self.channel_names = [slug(p) for p in self.pages] + self.EXTRA
        n_pages = len(self.pages)
        n_users, n_ch = len(self.users), len(self.channel_names)
        self.n_days = n_days

        u = self.users.get_indexer(ev["userId"])
        d = ((ev["time"] - DATA_START) // pd.Timedelta(days=1)).to_numpy()
        cell = u * n_days + d
        size = n_users * n_days * n_ch

        page_code = pd.Index(self.pages).get_indexer(ev["page"])
        counts = np.bincount(cell * n_ch + page_code, minlength=size).astype(np.float32)
        length = np.nan_to_num(ev["length"].to_numpy(dtype=float)) if "length" in ev else np.zeros(len(ev))
        counts += np.bincount(cell * n_ch + n_pages, weights=length, minlength=size).astype(np.float32)
        first_of_session = ~ev.duplicated(["userId", "sessionId"])
        counts += np.bincount(cell[first_of_session] * n_ch + n_pages + 1,
                              minlength=size).astype(np.float32)
        counts += np.bincount(cell * n_ch + n_pages + 2, weights=event_exposure(ev, self.pages, table),
                              minlength=size).astype(np.float32)
        self.counts = counts.reshape(n_users, n_days, n_ch)
        self.active = self.counts[:, :, :n_pages].sum(2) > 0
        dt = time.perf_counter() - t_counts
        TIMINGS["cube: daily counts + exposure"] += dt
        log(f"done: {tag}daily counts + exposure, {n_users:,} users x {n_days} days x {n_ch} channels "
            f"({fmt_seconds(dt)})", 2)
        t_meta = time.perf_counter()

        # Time of day of the last event of each (user, day), for exact recency.
        tod = (ev["time"] - ev["time"].dt.floor("D")).dt.total_seconds().to_numpy()
        last_tod = np.full(n_users * n_days, np.nan)
        g = pd.Series(tod).groupby(cell).max()
        last_tod[g.index.to_numpy()] = g.to_numpy()
        self.last_tod = last_tod.reshape(n_users, n_days)

        # Paid level at the end of each day, forward filled (past only).
        paid = np.full(n_users * n_days, np.nan)
        if "level" in ev:
            g = pd.Series(paid_code(ev).astype(float)).groupby(cell).last()
            paid[g.index.to_numpy()] = g.to_numpy()
        self.paid = pd.DataFrame(paid.reshape(n_users, n_days)).ffill(axis=1).to_numpy()

        per_user = ev.groupby("userId", sort=True)
        self.registration = per_user["registration"].min().reindex(self.users).to_numpy()
        reg_day = (pd.Series(self.registration) - DATA_START).dt.days.to_numpy()
        self.reg_day = np.nan_to_num(reg_day, nan=-10_000).astype(int)
        if "gender" in ev:
            self.male = (per_user["gender"].first().reindex(self.users) == "M").to_numpy(dtype=float)
        else:
            self.male = np.zeros(n_users)
        self.first_day = np.where(self.active.any(1), self.active.argmax(1), n_days)
        dt = time.perf_counter() - t_meta
        TIMINGS["cube: recency / level / user info"] += dt
        log(f"done: {tag}recency, paid level, registration, gender ({fmt_seconds(dt)})", 2)

    def ch(self, name):
        return self.channel_names.index(slug(name)) if slug(name) in self.channel_names else None


# ----------------------------------------------------------- hand features --

def hand_features(cube, c):
    """Features for every user of the cube at cutoff day index c (history = days < c)."""
    cnt, act = cube.counts, cube.active
    n_users, n_pages = len(cube.users), len(cube.pages)
    f = {}
    win = {}
    for w in (3, 7, 14):
        s = cnt[:, c - w:c, :].sum(1)
        win[w] = s
        for j, name in enumerate(cube.channel_names):
            f[f"{name}_{w}d"] = s[:, j]
        f[f"active_days_{w}d"] = act[:, c - w:c].sum(1)
        f[f"events_{w}d"] = s[:, :n_pages].sum(1)
    prev7 = cnt[:, c - 14:c - 7, :].sum(1)

    song, sess, listen = cube.ch("NextSong"), cube.ch("sessions"), cube.ch("listen_seconds")
    expo = cube.ch("cancel_exposure")
    songs14 = win[14][:, song] if song is not None else np.zeros(n_users)
    ev14 = f["events_14d"]
    if song is not None:
        f["trend_songs_7v7"] = np.log((win[7][:, song] + 1) / (prev7[:, song] + 1))
        f["trend_songs_3v14"] = np.log((win[3][:, song] / 3 + 1) / (songs14 / 14 + 1))
        f["std_daily_songs_14d"] = cnt[:, c - 14:c, song].std(1)
    f["trend_events_7v7"] = np.log((f["events_7d"] + 1) / (prev7[:, :n_pages].sum(1) + 1))
    f["trend_active_7v7"] = act[:, c - 7:c].sum(1) - act[:, c - 14:c - 7].sum(1)
    f["trend_exposure_7v7"] = np.log((win[7][:, expo] + 0.01) / (prev7[:, expo] + 0.01))
    for page in RATIO_PAGES:
        j = cube.ch(page)
        if j is not None:
            f[f"ratio_{slug(page)}_per_song_14d"] = win[14][:, j] / (songs14 + 1)
    f["nonsong_share_14d"] = (ev14 - songs14) / (ev14 + 1)
    f["events_per_session_14d"] = ev14 / (win[14][:, sess] + 1)
    f["listen_hours_per_active_day_14d"] = win[14][:, listen] / 3600 / np.maximum(f["active_days_14d"], 1)
    f["exposure_per_event_14d"] = win[14][:, expo] / (ev14 + 1)

    # Long-run daily rates over each user's whole observed history (registration or
    # data start, whichever is later). Rates, not sums, so train and test share a scale.
    start = np.clip(cube.reg_day, 0, c - 1)
    obs = (c - start).astype(np.float32)
    in_hist = np.arange(c)[None, :] >= start[:, None]
    sums = (cnt[:, :c, :] * in_hist[:, :, None]).sum(1)
    for name in RATE_CHANNELS:
        j = cube.ch(name)
        if j is not None:
            f[f"rate_all_{slug(name)}"] = sums[:, j] / obs
    f["rate_all_events"] = sums[:, :n_pages].sum(1) / obs
    f["active_share_all"] = (act[:, :c] & in_hist).sum(1) / obs
    f["exposure_per_event_all"] = sums[:, expo] / (sums[:, :n_pages].sum(1) + 1)

    # Naive churn probability if the exposure rate stays the same for 10 days.
    f["p_naive_all"] = 1 - np.exp(-HORIZON * f["rate_all_cancel_exposure"])
    f["p_naive_14d"] = 1 - np.exp(-HORIZON * win[14][:, expo] / 14)
    f["p_naive_7d"] = 1 - np.exp(-HORIZON * win[7][:, expo] / 7)

    # Recency, capped so train and test share the same scale.
    lo = max(0, c - DSL_CAP)
    recent = act[:, lo:c]
    has = recent.any(1)
    last_j = c - 1 - np.argmax(recent[:, ::-1], axis=1)
    tod = cube.last_tod[np.arange(n_users), last_j]
    dsl = np.where(has, (c - last_j) - np.nan_to_num(tod) / 86400, DSL_CAP)
    f["days_since_last_event"] = np.minimum(dsl, DSL_CAP)

    cutoff = DATA_START + pd.Timedelta(days=c)
    f["account_age_days"] = (cutoff - pd.Series(cube.registration)).dt.total_seconds().to_numpy() / 86400
    f["paid_now"] = np.nan_to_num(cube.paid[:, c - 1], nan=0.0)
    change_cols = [j for j in (cube.ch("Submit Upgrade"), cube.ch("Submit Downgrade")) if j is not None]
    f["level_changes_14d"] = win[14][:, change_cols].sum(1) if change_cols else 0
    f["male"] = cube.male
    return pd.DataFrame({k: np.broadcast_to(v, n_users) for k, v in f.items()},
                        index=cube.users).astype(np.float32)


# ------------------------------------------------------ timestral features --

def to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    return np.asarray(x, dtype=np.float32)


class TimestralFeaturizer:
    def __init__(self, args):
        with step(f"loading {args.model} on {args.device} (weights download on first run)", 1,
                  key="timestral: load model"):
            from timestral import TimestralForecaster
            self.fc = TimestralForecaster.from_pretrained(args.model, device=args.device)
        self.levels = tuple(self.fc.quantile_levels)
        # Weights that turn the 21 quantiles into a mean (integral of the quantile function).
        u = np.asarray(self.levels)
        edges = np.concatenate([[0.0], (u[1:] + u[:-1]) / 2, [1.0]])
        self.mean_w = np.diff(edges).astype(np.float32)
        self.args = args
        use_cov = not args.no_covariates
        self.use_known = use_cov and bool(getattr(self.fc, "supports_known_covariates", False))
        self.use_past = use_cov and bool(getattr(self.fc, "supports_covariates", False))
        log(f"covariates: weekend (known-future)={self.use_known}, "
            f"paid level (past)={self.use_past}", 2)
        self.names = []
        for v in TM_VARIATES:
            self.names += [f"tm_{v}_fc_mean", f"tm_{v}_fc_ratio", f"tm_{v}_fc_q90",
                           f"tm_{v}_fc_spread", f"tm_{v}_pit", f"tm_{v}_bt_ratio"]
        self.names += ["tm_exposure_fc_mean_raw", "tm_p_churn",
                       "tm_songs_p_silent", "tm_songs_silent_days"]
        self.cache_tag = (f"v2_{args.model.split('/')[-1]}_ctx{args.context_days}"
                          f"_cov{int(self.use_known or self.use_past)}")
        if args.fast_timestral:              # mirrored pass off: different features, own cache
            self.cache_tag += "_fast"
        self.forecast_kw = {"symmetric_averaging": False} if args.fast_timestral else {}

    # -- inputs
    def series(self, cube, rows, start, end):
        """(rows, variates, end-start) daily values; NaN before data start / registration."""
        out = np.full((len(rows), len(TM_VARIATES), end - start), np.nan, dtype=np.float32)
        lo = max(start, 0)
        block = cube.counts[rows][:, lo:end, :]
        for v, names in enumerate(TM_VARIATES.values()):
            cols = [cube.ch(p) for p in names if cube.ch(p) is not None]
            out[:, v, lo - start:] = block[:, :, cols].sum(-1) if cols else 0.0
        days = np.arange(start, end)
        before_reg = days[None, :] < cube.reg_day[rows][:, None]
        out[np.repeat(before_reg[:, None, :], len(TM_VARIATES), axis=1)] = np.nan
        return out

    def covariates(self, cube, rows, start, end, horizon):
        kw = {}
        if self.use_known:
            days = DATA_START + pd.to_timedelta(np.arange(start, end + horizon), unit="D")
            weekend = (days.day_of_week >= 5).astype(np.float32)
            kw["known_covariates"] = np.broadcast_to(weekend, (len(rows), 1, len(weekend))).copy()
        if self.use_past:
            paid = np.zeros((len(rows), 1, end - start), dtype=np.float32)
            lo = max(start, 0)
            paid[:, 0, lo - start:] = np.nan_to_num(cube.paid[rows][:, lo:end], nan=0.0)
            kw["past_covariates"] = paid
        return kw

    def forecast(self, cube, rows, ctx, start, end, horizon):
        """(rows, V, horizon, Q) quantiles; rows with no activity in the context get zeros."""
        q = np.zeros((len(rows), ctx.shape[1], horizon, len(self.levels)), dtype=np.float32)
        valid = np.nansum(ctx, axis=(1, 2)) > 0
        if valid.any():
            kw = self.covariates(cube, rows[valid], start, end, horizon)
            t0 = time.perf_counter()
            out = self.fc.forecast(ctx[valid], prediction_length=horizon, **kw, **self.forecast_kw)
            q[valid] = to_numpy(out.quantiles)
            self.t_model += time.perf_counter() - t0
            self.n_forecast += int(valid.sum())
        return q

    # -- features
    def compute(self, cube, rows, c):
        L, H, B = self.args.context_days, HORIZON, BACKTEST_DAYS
        i10, i50, i90 = (self.levels.index(x) for x in (0.1, 0.5, 0.9))
        v_expo = list(TM_VARIATES).index("exposure")
        feats = {n: np.zeros(len(rows), dtype=np.float32) for n in self.names}
        bs = self.args.batch_size
        n_batches = max(1, -(-len(rows) // bs))
        report_every = max(1, n_batches // 5)          # ~5 progress lines per slow cutoff
        self.t_model, self.n_forecast = 0.0, 0
        t0 = time.perf_counter()
        for i, b0 in enumerate(range(0, len(rows), bs), start=1):
            spent = time.perf_counter() - t0
            if i > 1 and (i - 1) % report_every == 0 and spent > 15:
                eta = spent / (i - 1) * (n_batches - i + 1)
                log(f"batch {i - 1}/{n_batches} ({fmt_seconds(spent)} so far, "
                    f"~{fmt_seconds(eta)} left for this cutoff)", 3)
            r = rows[b0:b0 + bs]
            sl = slice(b0, b0 + len(r))
            ctx = self.series(cube, r, c - L, c)
            q = self.forecast(cube, r, ctx, c - L, c, H)                       # next 10 days
            qb = self.forecast(cube, r, ctx[:, :, :L - B], c - L, c - B, B)    # backtest
            actual = ctx[:, :, L - B:]

            with np.errstate(all="ignore"):
                hist = np.nan_to_num(np.nanmean(ctx, axis=-1))                 # (b, V) per day
                mean_sum = (q * self.mean_w).sum(-1).sum(-1)                   # (b, V) over 10 days
                bt_mean = (qb * self.mean_w).sum(-1).sum(-1)
                pit = ((qb < actual[..., None]).mean(-1)
                       + 0.5 * (qb == actual[..., None]).mean(-1))
                pit = np.where(np.isnan(actual), np.nan, pit)
                pit = np.nan_to_num(np.nanmean(pit, axis=-1), nan=0.5)
                actual_sum = np.nansum(actual, -1)
            for v, name in enumerate(TM_VARIATES):
                eps = TM_EPS.get(name, 0.1)
                feats[f"tm_{name}_fc_mean"][sl] = np.log1p(mean_sum[:, v] / eps)
                feats[f"tm_{name}_fc_ratio"][sl] = np.log((mean_sum[:, v] / H + eps) / (hist[:, v] + eps))
                feats[f"tm_{name}_fc_q90"][sl] = np.log1p(q[:, v, :, i90].sum(-1) / eps)
                feats[f"tm_{name}_fc_spread"][sl] = (np.log1p(q[:, v, :, i90].sum(-1) / eps)
                                                    - np.log1p(q[:, v, :, i10].sum(-1) / eps))
                feats[f"tm_{name}_pit"][sl] = pit[:, v]
                feats[f"tm_{name}_bt_ratio"][sl] = np.log((actual_sum[:, v] + eps * B)
                                                          / (bt_mean[:, v] + eps * B))
            expo_fc = np.maximum(mean_sum[:, v_expo], 0)
            feats["tm_exposure_fc_mean_raw"][sl] = expo_fc
            feats["tm_p_churn"][sl] = 1 - np.exp(-expo_fc)
            feats["tm_songs_p_silent"][sl] = (q[:, 0] <= 0.5).mean(axis=(-1, -2))
            feats["tm_songs_silent_days"][sl] = (q[:, 0, :, i50] < 0.5).sum(-1)
        total = time.perf_counter() - t0
        TIMINGS["timestral: model forecasts"] += self.t_model
        TIMINGS["timestral: inputs + feature maths"] += total - self.t_model
        log(f"model calls {fmt_seconds(self.t_model)} for {self.n_forecast:,} forecasts "
            f"(forecast + backtest; inactive users skipped), "
            f"inputs/feature maths {fmt_seconds(total - self.t_model)}", 3)
        return pd.DataFrame(feats, index=cube.users[rows])

    def features(self, cube, rows, c, split, cutoff):
        os.makedirs("data/timestral_cache", exist_ok=True)
        path = f"data/timestral_cache/{split}_{cutoff:%Y%m%d}_{self.cache_tag}.parquet"
        ids = cube.users[rows]
        if os.path.exists(path):
            cached = pd.read_parquet(path)
            if set(ids) <= set(cached.index) and set(self.names) <= set(cached.columns):
                log(f"timestral features loaded from cache ({path})", 2)
                return cached.loc[ids, self.names]
            log("cache found but incomplete, recomputing", 2)
        with step(f"timestral forecasts for {len(rows):,} users", 2, record=False):
            df = self.compute(cube, rows, c)
            df.to_parquet(path)
        return df


# ------------------------------------------------------------------ dataset --

def daily_exposure(events, users, pages, table, end):
    """(users, days) exposure per user and day from DATA_START to `end` (used for targets)."""
    n_days = (end - DATA_START).days
    ev = events[events["page"].isin(pages) & (events["time"] >= DATA_START) & (events["time"] < end)]
    u = users.get_indexer(ev["userId"])
    keep = u >= 0
    d = ((ev["time"] - DATA_START) // pd.Timedelta(days=1)).to_numpy()
    w = event_exposure(ev, pages, table)
    out = np.bincount(u[keep] * n_days + d[keep], weights=w[keep], minlength=len(users) * n_days)
    return out.reshape(len(users), n_days)


def build_visit_table(events, feature_pages):
    """One row per visit to a risky page, with the user's history just before it and the
    label 'next click in the session is Cancel'. History counts start at DATA_START, like
    the cutoff-level history features, so both sides use the same definitions."""
    ev = events.sort_values(["userId", "sessionId", "itemInSession" if "itemInSession" in events
                             else "time"], kind="stable")
    nxt = ev.groupby(["userId", "sessionId"], sort=False)["page"].shift(-1).to_numpy()
    m_all = ev["page"].isin(RISK_PAGES).to_numpy()
    # History in time order within user, over the pages that exist in train and test.
    order = np.lexsort((ev["time"].to_numpy(), ev["userId"].to_numpy()))
    users_o = pd.Series(ev["userId"].to_numpy()[order])
    pages_o = ev["page"].to_numpy()[order]
    in_feat = pd.Series(np.isin(pages_o, list(feature_pages)).astype(np.int32))

    def to_visits(values_in_order):
        out = np.empty(len(ev), dtype=np.float32)
        out[order] = values_in_order
        return out[m_all]

    def before(flag_in_order):
        flag = pd.Series(flag_in_order)
        return to_visits((flag.groupby(users_o).cumsum() - flag).to_numpy())

    # Sessions started before the current one, and calendar days since the last visit to a page.
    day_o = ((pd.Series(ev["time"].to_numpy()[order]) - DATA_START) // pd.Timedelta(days=1)).to_numpy()
    first_of_session = ~pd.DataFrame({"u": users_o.to_numpy(),
                                      "s": ev["sessionId"].to_numpy()[order]}).duplicated().to_numpy()
    sessions_before = pd.Series(first_of_session.astype(np.int32)).groupby(users_o).cumsum().to_numpy() - 1

    def days_since(page):
        last = pd.Series(np.where(pages_o == page, day_o, np.nan)).groupby(users_o).shift(1)
        last = last.groupby(users_o).ffill().to_numpy()
        return to_visits(np.where(np.isnan(last), NO_HISTORY_DAYS, day_o - last))

    v = pd.DataFrame({
        "userId": ev["userId"].to_numpy()[m_all],
        "time": ev["time"].to_numpy()[m_all],
        "page": ev["page"].to_numpy()[m_all],
        "paid": paid_code(ev)[m_all],
        "account_age_days": ((ev["time"] - ev["registration"]).dt.total_seconds() / 86400).to_numpy()[m_all],
        "y": (nxt[m_all] == CANCEL_PAGE).astype(int),
    })
    eb = before(in_feat.to_numpy())
    v["log_events_before"] = np.log1p(eb)
    for page in HISTORY_PAGES:
        n = before((pages_o == page).astype(np.int32))
        v[f"n_{slug(page)}_before"] = n
        v[f"share_{slug(page)}_before"] = n / (eb + 1)
    sb = to_visits(sessions_before)
    v["log_sessions_before"] = np.log1p(sb)
    v["ads_per_session"] = v["n_roll_advert_before"] / (sb + 1)
    v["days_since_roll_advert"] = days_since("Roll Advert")
    v["days_since_downgrade"] = days_since("Downgrade")
    v["page_code"] = pd.Categorical(v["page"], categories=RISK_PAGES).codes
    return v


def make_click_model(seed=SEED):
    return HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=300, max_leaf_nodes=31, min_samples_leaf=200,
        l2_regularization=1.0, categorical_features=[c == "page_code" for c in CLICK_FEATURES],
        early_stopping=True, n_iter_no_change=30, random_state=seed)


def fit_click_models(visits, cutoffs):
    """One click model per cutoff, trained only on visits strictly before that cutoff."""
    models = {}
    for cutoff in cutoffs:
        train = visits[visits["time"] < cutoff]
        models[cutoff] = make_click_model().fit(train[CLICK_FEATURES], train["y"])
        log(f"click model for {cutoff.date()}: {len(train):,} visits, {int(train['y'].sum()):,} cancels", 2)
    return models


def cutoff_history(cube, c):
    """The click model's user-history features, as of cutoff day index c (every cube user)."""
    cnt = cube.counts[:, :c, :]
    eb = cnt[:, :, :len(cube.pages)].sum((1, 2))
    cutoff = DATA_START + pd.Timedelta(days=c)
    h = {"paid": np.nan_to_num(cube.paid[:, c - 1], nan=0.0),
         "log_events_before": np.log1p(eb),
         "account_age_days": (cutoff - pd.Series(cube.registration)).dt.total_seconds().to_numpy() / 86400}
    for page in HISTORY_PAGES:
        j = cube.ch(page)
        n = cnt[:, :, j].sum(1) if j is not None else np.zeros(len(cube.users))
        h[f"n_{slug(page)}_before"] = n
        h[f"share_{slug(page)}_before"] = n / (eb + 1)
    sb = cnt[:, :, cube.ch("sessions")].sum(1)
    h["log_sessions_before"] = np.log1p(sb)
    h["ads_per_session"] = h["n_roll_advert_before"] / (sb + 1)
    for page in ("Roll Advert", "Downgrade"):
        j = cube.ch(page)
        seen = cnt[:, :, j] > 0 if j is not None else np.zeros(cnt.shape[:2], dtype=bool)
        last = c - 1 - np.argmax(seen[:, ::-1], axis=1)
        h[f"days_since_{slug(page)}"] = np.where(seen.any(1), c - last, NO_HISTORY_DAYS)
    return pd.DataFrame(h, index=cube.users)


def risk_features(cube, c, click_model, hand):
    """Personal risk per click for each risky page, and the expected number of cancels in the
    next 10 days from recent visit rates (14 days, whole history)."""
    hist = cutoff_history(cube, c)
    out = pd.DataFrame(index=cube.users)
    # Share of the last 14 days on the paid plan (end-of-day level, forward filled).
    window = cube.paid[:, max(0, c - 14):c]
    known = (~np.isnan(window)).sum(1)
    q_paid = np.where(known > 0, np.nansum(window, axis=1) / np.maximum(known, 1), hist["paid"].to_numpy())
    for k, page in enumerate(RISK_PAGES):
        X = hist.assign(page_code=k)[CLICK_FEATURES]
        out[f"risk_{slug(page)}"] = click_model.predict_proba(X)[:, 1]
        r_free = click_model.predict_proba(X.assign(paid=0))[:, 1]
        r_paid = click_model.predict_proba(X.assign(paid=1))[:, 1]
        out[f"risk_mix_{slug(page)}"] = q_paid * r_paid + (1 - q_paid) * r_free
    i14 = np.zeros(len(out))
    iall = np.zeros(len(out))
    for page in RISK_PAGES:
        r = out[f"risk_{slug(page)}"].to_numpy()
        i14 += hand[f"{slug(page)}_14d"].to_numpy() / 14 * HORIZON * r
        iall += hand[f"rate_all_{slug(page)}"].to_numpy() * HORIZON * r
    out["intensity_rate14"] = i14
    out["intensity_rate_all"] = iall
    out["intensity_rate_mix"] = (i14 + iall) / 2
    out["p_gen_rate"] = 1 - np.exp(-out["intensity_rate_mix"])

    # Markov view: risk per click = sum over risky pages of
    #   (user's share of clicks on that page, shrunk towards their free/paid group) x (risk per visit).
    n_events = np.expm1(hist["log_events_before"].to_numpy())
    paid = hist["paid"].to_numpy().astype(int)
    counts = {pg: hist[f"n_{slug(pg)}_before"].to_numpy() for pg in RISK_PAGES}
    mu = {}
    for lvl in (0, 1):
        sel = (paid == lvl) & (n_events > 0)
        tot = max(n_events[sel].sum(), 1.0)
        for pg in RISK_PAGES:
            mu[(lvl, pg)] = counts[pg][sel].sum() / tot
    shares_all = {}
    for a in MARKOV_ALPHAS:
        rpe = np.zeros(len(out))
        for pg in RISK_PAGES:
            prior = np.where(paid == 1, mu[(1, pg)], mu[(0, pg)])
            share = (counts[pg] + a * prior) / (n_events + a)
            rpe += share * out[f"risk_{slug(pg)}"].to_numpy()
            if a == MARKOV_ALPHAS[0]:
                shares_all[pg] = share
        out[f"markov_rpe_a{a}"] = rpe
    # Recent shares (last 14 days), pulled towards the whole-history shares above; with the
    # risk at the current plan (r) or mixed between plans (mr).
    n14 = hand["events_14d"].to_numpy()
    for b in MARKOV_BETAS:
        rpe_r, rpe_mr = np.zeros(len(out)), np.zeros(len(out))
        for pg in RISK_PAGES:
            share = (hand[f"{slug(pg)}_14d"].to_numpy() + b * shares_all[pg]) / (n14 + b)
            rpe_r += share * out[f"risk_{slug(pg)}"].to_numpy()
            rpe_mr += share * out[f"risk_mix_{slug(pg)}"].to_numpy()
        out[f"markov_rpe_r{b}"] = rpe_r
        out[f"markov_rpe_mr{b}"] = rpe_mr
    return out.astype(np.float32)


def choose_markov_alpha(data):
    """Pick the risk-per-click variant on EARLY training cutoffs only (targets ending before the
    first validation cutoff), with a no-training proxy: recent volume x risk per click.
    Returns (best risk-per-click column, risk column prefix for the per-page model)."""
    early = data[data["cutoff"] + pd.Timedelta(days=HORIZON) <= VALIDATION_CUTOFFS[0]]
    volume = (early["events_14d"] / 14 + early["rate_all_events"]) / 2
    cols = [c for c in data.columns if c.startswith("markov_rpe_")]
    aucs = {c: roc_auc_score(early["target"], volume * early[c]) for c in cols}
    best = max(aucs, key=aucs.get)
    print("\nMarkov risk-per-click variants (AUC of volume x risk per click on early cutoffs):")
    print("  a = whole history (shrinkage strength), r = recent 14 days (pull to history),"
          " mr = recent + plan switching")
    print("  " + ", ".join(f"{c.replace('markov_rpe_', '')}: {v:.4f}" for c, v in aucs.items()) + f" -> {best}")
    mixed = max(v for c, v in aucs.items() if "_mr" in c) > max(v for c, v in aucs.items() if "_mr" not in c)
    return best, ("risk_mix_" if mixed else "risk_")


def add_tm_intensity(df):
    """Expected cancels from Timestral's 10-day mean forecasts of the 4 risky pages."""
    inten = np.zeros(len(df))
    for page, var in TM_PAGE_VARIATES.items():
        visits = TM_EPS.get(var, 0.1) * np.expm1(df[f"tm_{var}_fc_mean"].to_numpy())   # undo log1p(x/eps)
        inten += visits * df[f"risk_{slug(page)}"].to_numpy()
    df["tm_intensity"] = inten.astype(np.float32)
    df["tm_p_gen"] = (1 - np.exp(-inten)).astype(np.float32)
    return df


def print_click_importance(model, visits, n=100_000):
    sample = visits.sample(min(n, len(visits)), random_state=SEED)
    with step("permutation importance of the click model (sample of visits)", 1, key="click importance"):
        imp = permutation_importance(model, sample[CLICK_FEATURES], sample["y"], scoring="roc_auc",
                                     n_repeats=3, random_state=SEED)
    s = pd.Series(imp.importances_mean, index=CLICK_FEATURES).sort_values(ascending=False)
    print("\nClick model: what makes a risky click end in Cancel (drop in click-level AUC when shuffled):")
    print(s.head(10).round(4).to_string())


def daily_activity(events, users, end):
    """(users, days) number of events of ANY page (Cancel pages included) per user and day,
    from DATA_START to `end`. Used only to pick which users "return" after a cutoff."""
    n_days = (end - DATA_START).days
    ev = events[(events["time"] >= DATA_START) & (events["time"] < end)]
    u = users.get_indexer(ev["userId"])
    keep = u >= 0
    d = ((ev["time"] - DATA_START) // pd.Timedelta(days=1)).to_numpy()
    out = np.bincount(u[keep] * n_days + d[keep], minlength=len(users) * n_days)
    return out.reshape(len(users), n_days)


def daily_page_counts(events, users, end):
    """(users, days, 4) visits to each risky page per user and day (per-page regression targets)."""
    n_days = (end - DATA_START).days
    ev = events[events["page"].isin(RISK_PAGES) & (events["time"] >= DATA_START) & (events["time"] < end)]
    u = users.get_indexer(ev["userId"])
    keep = u >= 0
    d = ((ev["time"] - DATA_START) // pd.Timedelta(days=1)).to_numpy()
    k = pd.Index(RISK_PAGES).get_indexer(ev["page"])
    out = np.bincount((u[keep] * n_days + d[keep]) * len(RISK_PAGES) + k[keep],
                      minlength=len(users) * n_days * len(RISK_PAGES))
    return out.reshape(len(users), n_days, len(RISK_PAGES))


def build_rows(cube, cutoffs, split, featurizer=None, cancel_time=None, future_daily=None,
               future_any=None, click_models=None, min_return_events=1, future_pages=None):
    frames = []
    for k, cutoff in enumerate(cutoffs, start=1):
        log(f"{split} cutoff {cutoff.date()} ({k}/{len(cutoffs)})", 1)
        c = (cutoff - DATA_START).days
        eligible = cube.first_day < c
        if cancel_time is not None:
            eligible &= ~(cancel_time < np.datetime64(cutoff))      # NaT compares False
        n_before = int(eligible.sum())
        if future_any is not None and min_return_events > 0:
            # Same rule as the test set: keep users seen again in the 10 days after the cutoff.
            eligible &= future_any[:, c:c + HORIZON].sum(1) >= min_return_events
            log(f"returning users: {int(eligible.sum()):,} of {n_before:,} not-cancelled users "
                f"({eligible.sum() / max(n_before, 1):.1%})", 2)
        rows = np.flatnonzero(eligible)
        t0 = time.perf_counter()
        hand = hand_features(cube, c)
        TIMINGS["hand features"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        df = hand.join(risk_features(cube, c, click_models[cutoff], hand)).iloc[rows]
        TIMINGS["click-risk features"] += time.perf_counter() - t0
        if featurizer is not None:
            df = add_tm_intensity(df.join(featurizer.features(cube, rows, c, split, cutoff)))
        df = df.reset_index()
        df["cutoff"] = cutoff
        df["active_recent"] = cube.active[rows, max(0, c - BASELINE_ACTIVE_DAYS):c].any(1)
        if cancel_time is not None:
            ct = cancel_time[rows]
            end = np.datetime64(cutoff + pd.Timedelta(days=HORIZON))
            churn = (ct >= np.datetime64(cutoff)) & (ct < end)
            df["target"] = churn.astype(int)
            # Regression target: exposure per day over the next 10 days, stopping at the
            # cancellation for churners (there are no events after it).
            stop = np.where(churn, (ct - np.datetime64(cutoff)) / np.timedelta64(1, "D"), HORIZON)
            df["expo_days"] = np.maximum(stop, 0.25)
            df["expo_rate"] = future_daily[rows, c:c + HORIZON].sum(1) / df["expo_days"].to_numpy()
            df["vol_rate"] = future_any[rows, c:c + HORIZON].sum(1) / df["expo_days"].to_numpy()
            for k, pg in enumerate(RISK_PAGES):
                df[f"fut_{slug(pg)}_rate"] = (future_pages[rows, c:c + HORIZON, k].sum(1)
                                              / df["expo_days"].to_numpy())
        frames.append(df)
        log(f"{len(df):,} users"
            + (f", churn rate {df['target'].mean():.2%}" if cancel_time is not None else ""), 2)
    return pd.concat(frames, ignore_index=True)


def print_shift(data, test):
    """Median of key features: last training cutoff vs test (same population definition)."""
    cols = ["events_14d", "active_days_14d", "days_since_last_event", "rate_all_events",
            "rate_all_cancel_exposure", "cancel_exposure_14d", "paid_now", "account_age_days"]
    last = data[data["cutoff"] == data["cutoff"].max()]
    t = pd.DataFrame({"train (last cutoff)": last[cols].median(), "test": test[cols].median(),
                      "train mean": last[cols].mean(), "test mean": test[cols].mean()})
    print("\nTrain vs test, key features (big gaps = distribution shift):")
    print(t.round(4).to_string())


def print_ceiling(data):
    print("\nApproximate ceiling: ROC AUC if each user's exposure rate over the next 10 days were")
    print("known exactly (a rough upper bound for any model built on page-visit habits):")
    for vc in VALIDATION_CUTOFFS:
        rows = data[data["cutoff"] == vc]
        if rows["target"].nunique() == 2:
            print(f"  {vc.date()}: {roc_auc_score(rows['target'], rows['expo_rate']):.3f}")


# ------------------------------------------------------------------- models --

def make_lr(seed=SEED):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def _log1p_nonneg(x):
    return np.log1p(np.clip(x, 0, None))


def make_lr_log(seed=SEED):
    """Logistic regression on log1p of non-negative exposure / activity features."""
    return make_pipeline(FunctionTransformer(_log1p_nonneg), StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


HGB_PARAMS = dict(learning_rate=0.04, max_iter=800, max_leaf_nodes=15, min_samples_leaf=100,
                  l2_regularization=2.0, max_features=0.7, early_stopping=True,
                  validation_fraction=0.1, n_iter_no_change=50)


def make_hgb(seed=SEED, monotone=None):
    return HistGradientBoostingClassifier(class_weight="balanced", monotonic_cst=monotone or None,
                                          random_state=seed, **HGB_PARAMS)


def make_hgb_reg(seed=SEED, monotone=None):
    return HistGradientBoostingRegressor(loss="poisson", monotonic_cst=monotone or None,
                                         random_state=seed, **HGB_PARAMS)


def monotone_for(cols):
    """+1 monotonic constraints on the exposure features (more exposure = more risk)."""
    return {c: 1 for c in cols if c.startswith(MONOTONE_PREFIXES)}


def recency_weights(train, halflife):
    """Weight halves every `halflife` days back from the latest cutoff of this training set."""
    if not halflife:
        return np.ones(len(train))
    age = (train["cutoff"].max() - train["cutoff"]).dt.days.to_numpy()
    return 0.5 ** (age / halflife)


class Spec:
    """A model: its columns, a factory taking a seed, and its kind:
    clf = churn classifier, reg = future-exposure regression, markov = future-click regression
    combined with the Markov risk per click, fixed = a precomputed generative score."""

    def __init__(self, cols, maker, kind="clf", weighted=True, rpe_col=None, risk_prefix="risk_"):
        self.cols, self.maker, self.kind = cols, maker, kind
        self.weighted, self.rpe_col, self.risk_prefix = weighted, rpe_col, risk_prefix

    def fit_predict(self, train, test, seeds=(SEED,), halflife=0):
        if self.kind == "fixed":              # generative score: no fitting, just the column
            return test[self.cols[0]].to_numpy(dtype=float)
        w = recency_weights(train, halflife if self.weighted else 0)
        preds = []
        for s in seeds:
            m = self.maker(s)
            if self.kind == "reg":
                m.fit(train[self.cols], train["expo_rate"], sample_weight=train["expo_days"] * w)
                rate = np.clip(m.predict(test[self.cols]), 0, None)
                preds.append(1 - np.exp(-HORIZON * rate))
            elif self.kind == "markov_pp":
                # One Poisson model per risky page: expected visits x risk per visit.
                inten = np.zeros(len(test))
                for pg in RISK_PAGES:
                    mp = self.maker(s)
                    mp.fit(train[self.cols], train[f"fut_{slug(pg)}_rate"], sample_weight=train["expo_days"] * w)
                    visits = HORIZON * np.clip(mp.predict(test[self.cols]), 0, None)
                    inten += visits * test[f"{self.risk_prefix}{slug(pg)}"].to_numpy()
                preds.append(1 - np.exp(-inten))
            elif self.kind == "markov":
                m.fit(train[self.cols], train["vol_rate"], sample_weight=train["expo_days"] * w)
                clicks = HORIZON * np.clip(m.predict(test[self.cols]), 0, None)
                preds.append(1 - np.exp(-clicks * test[self.rpe_col].to_numpy()))
            else:
                if isinstance(m, Pipeline):
                    m.fit(train[self.cols], train["target"], **{f"{m.steps[-1][0]}__sample_weight": w})
                else:
                    m.fit(train[self.cols], train["target"], sample_weight=w)
                preds.append(m.predict_proba(test[self.cols])[:, 1])
        return np.mean(preds, axis=0)


class RankBlend:
    """Average of models after mapping each score through the distribution of that model's
    own validation scores (a fixed reference, so test scores are mapped the same way)."""

    def __init__(self, members, reference):
        self.members = members
        self.ref = {m: np.sort(np.asarray(reference[m])) for m in members}

    def __call__(self, scores):
        return np.mean([np.searchsorted(self.ref[m], np.asarray(scores[m]), side="right")
                        / len(self.ref[m]) for m in self.members], axis=0)


class Stack:
    """Non-negative weighted sum of members, each mapped through its validation-score CDF."""

    def __init__(self, members, reference, fit_scores, y):
        self.blend = RankBlend(members, reference)      # CDF mapping (label-free reference)
        self.members = members
        X = np.column_stack([self._cdf(m, fit_scores[m]) for m in members])
        reg = LinearRegression(positive=True).fit(X, y)
        self.coef = dict(zip(members, reg.coef_))
        self.intercept = reg.intercept_

    def _cdf(self, m, values):
        ref = self.blend.ref[m]
        return np.searchsorted(ref, np.asarray(values), side="right") / len(ref)

    def __call__(self, scores):
        return self.intercept + sum(self.coef[m] * self._cdf(m, scores[m]) for m in self.members)


def mean_auc_by_cutoff(y, p, cutoffs):
    vals = [roc_auc_score(y[cutoffs == c], p[cutoffs == c]) for c in np.unique(cutoffs)
            if len(np.unique(y[cutoffs == c])) == 2]
    return float(np.mean(vals)) if vals else np.nan


def greedy_members(wide, y, cutoffs, candidates, reference, max_members=5, min_gain=0.0005):
    """Add members one at a time while the (rank-averaged) blend's mean AUC improves."""
    chosen, best = [], -np.inf
    while len(chosen) < max_members:
        trials = {}
        for m in candidates:
            if m not in chosen:
                members = chosen + [m]
                p = RankBlend(members, reference)({k: wide[k] for k in members})
                trials[m] = mean_auc_by_cutoff(y, p, cutoffs)
        if not trials:
            break
        m, auc = max(trials.items(), key=lambda kv: kv[1])
        if auc < best + min_gain:
            break
        chosen.append(m)
        best = auc
    return chosen


def scores(y, p, thr):
    yhat = (p >= thr).astype(int)
    one_class = len(np.unique(y)) < 2
    return {
        "roc_auc": np.nan if one_class else roc_auc_score(y, p),
        "avg_precision": np.nan if one_class else average_precision_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "churn_recall": recall_score(y, yhat, zero_division=0),
        "churn_precision": precision_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
    }


def metric_fn(metric):
    if metric == "balanced_accuracy":
        return balanced_accuracy_score
    return lambda a, b: f1_score(a, b, zero_division=0)


def tune_threshold(y, p, metric):
    candidates = np.unique(np.quantile(p, np.linspace(0.30, 0.995, 300)))
    fn = metric_fn(metric)
    vals = [fn(y, (p >= t).astype(int)) for t in candidates]
    best = int(np.argmax(vals))
    return float(candidates[best]), float(vals[best])


def bootstrap_auc_gain(oof, reference="lr_baseline"):
    """Paired bootstrap over users (both validation cutoffs pooled): AUC gain vs reference."""
    wide = oof.pivot_table(index=["userId", "cutoff"], columns="model", values="proba")
    y = oof.drop_duplicates(["userId", "cutoff"]).set_index(["userId", "cutoff"])["target"]
    y = y.reindex(wide.index).to_numpy()
    codes, uniques = pd.factorize(wide.index.get_level_values("userId"))
    rng = np.random.default_rng(SEED)
    gains = defaultdict(list)
    for _ in range(N_BOOTSTRAP):
        weight = np.bincount(rng.integers(0, len(uniques), len(uniques)),
                             minlength=len(uniques))[codes]
        if y[weight > 0].min() == y[weight > 0].max():
            continue
        ref = roc_auc_score(y, wide[reference].to_numpy(), sample_weight=weight)
        for m in wide.columns:
            if m != reference:
                gains[m].append(roc_auc_score(y, wide[m].to_numpy(), sample_weight=weight) - ref)
    out = {m: {"auc_gain": np.mean(g), "ci_low": np.percentile(g, 2.5), "ci_high": np.percentile(g, 97.5)}
           for m, g in gains.items()}
    return pd.DataFrame(out).T.sort_values("auc_gain", ascending=False)


def validate(data, models, blends, args):
    """Unseen users at a later window (same protocol as the baseline notebook)."""
    rng = np.random.default_rng(SEED)
    users = data["userId"].unique()
    data["fold"] = data["userId"].map(pd.Series(rng.integers(0, N_FOLDS, len(users)), index=users))
    parts = []
    fit_time = defaultdict(float)
    for vc in VALIDATION_CUTOFFS:
        log(f"validation cutoff {vc.date()}", 1)
        for fold in range(N_FOLDS):
            # Training rows must have their whole 10-day target window before vc.
            train = data[(data["cutoff"] + pd.Timedelta(days=HORIZON) <= vc) & (data["fold"] != fold)]
            valid = data[(data["cutoff"] == vc) & (data["fold"] == fold)]
            if train["target"].nunique() < 2 or valid.empty:
                log(f"fold {fold + 1}/{N_FOLDS}: skipped (not enough data)", 2)
                continue
            line = []
            for name, spec in models.items():
                t0 = time.perf_counter()
                part = valid[["userId", "cutoff", "target", "active_recent"]].copy()
                part["model"] = name
                part["proba"] = spec.fit_predict(train, valid, halflife=args.recency_halflife)
                parts.append(part)
                dt = time.perf_counter() - t0
                fit_time[name] += dt
                TIMINGS[f"validation: fit {name}"] += dt
                line.append(f"{name} {fmt_seconds(dt)}")
            log(f"fold {fold + 1}/{N_FOLDS}: train {len(train):,} rows, valid {len(valid):,} "
                f"| " + ", ".join(line), 2)
    log("total fit time per model: "
        + ", ".join(f"{n} {fmt_seconds(s)}" for n, s in fit_time.items()), 1)
    oof = pd.concat(parts, ignore_index=True)

    # Blends on a common scale (reference = each model's pooled validation scores).
    keys = ["userId", "cutoff"]
    wide = oof.pivot_table(index=keys, columns="model", values="proba")
    meta = oof.drop_duplicates(keys).set_index(keys)[["target", "active_recent"]].reindex(wide.index)
    blenders = {}
    for name, members in blends.items():
        blenders[name] = RankBlend(members, {m: wide[m] for m in members})
        b = meta.copy()
        b["model"] = name
        b["proba"] = blenders[name]({m: wide[m] for m in members})
        oof = pd.concat([oof, b.reset_index()], ignore_index=True)

    # Learned blends, evaluated honestly: chosen/fitted on one validation cutoff, scored on
    # the other one (and vice versa). The final version is then fitted on both cutoffs.
    candidates = [m for m in models if m != "lr_baseline"]
    reference = {m: wide[m].to_numpy() for m in candidates}
    y_all = meta["target"].to_numpy()
    cut_all = wide.index.get_level_values("cutoff").to_numpy()
    honest = {"blend_greedy": np.full(len(wide), np.nan), "stack": np.full(len(wide), np.nan)}
    print("\nLearned blends, chosen on the other validation cutoffs and scored on the held-out one:")
    for b in VALIDATION_CUTOFFS:
        ia, ib = cut_all != b, cut_all == b
        a = f"all but {b.date()}"
        wa, wb = wide[ia], wide[ib]
        members = greedy_members(wa, y_all[ia], cut_all[ia], candidates, reference)
        honest["blend_greedy"][ib] = RankBlend(members, reference)({m: wb[m] for m in members})
        st = Stack(candidates, reference, {m: wa[m] for m in candidates}, y_all[ia])
        honest["stack"][ib] = st({m: wb[m] for m in candidates})
        print(f"  greedy on {a}: {' + '.join(members)}")
        print(f"  stack weights on {a}: "
              + ", ".join(f"{m} {w:.2f}" for m, w in st.coef.items() if w > 1e-6))
    for name, values in honest.items():
        b = meta.copy()
        b["model"] = name
        b["proba"] = values
        oof = pd.concat([oof, b.reset_index()], ignore_index=True)
    final_members = greedy_members(wide, y_all, cut_all, candidates, reference)
    blenders["blend_greedy"] = RankBlend(final_members, reference)
    blends["blend_greedy"] = final_members
    final_stack = Stack(candidates, reference, {m: wide[m] for m in candidates}, y_all)
    blenders["stack"] = final_stack
    blends["stack"] = [m for m, w in final_stack.coef.items() if w > 1e-6] or candidates[:1]
    final_stack.members = blends["stack"]
    print(f"  final greedy (all cutoffs): {' + '.join(final_members)}")
    print("  final stack weights (all cutoffs): "
          + ", ".join(f"{m} {w:.2f}" for m, w in final_stack.coef.items() if w > 1e-6))

    thresholds = {m: tune_threshold(g["target"].to_numpy(), g["proba"].to_numpy(), args.threshold_metric)[0]
                  for m, g in oof.groupby("model")}
    print("\nValidation on the full population (every not-yet-cancelled user, like the test file).")
    print("bal_acc_tuned uses each model's own threshold tuned on both cutoffs (slightly optimistic):")
    rows = {}
    for (name, cutoff), g in oof.groupby(["model", "cutoff"]):
        st = scores(g["target"], g["proba"], thresholds[name])
        rows[(name, cutoff.date())] = {"roc_auc": st["roc_auc"], "avg_precision": st["avg_precision"],
                                       "bal_acc_tuned": st["balanced_accuracy"],
                                       "flagged": (g["proba"] >= thresholds[name]).mean()}
    table = pd.DataFrame(rows).T
    print(table.round(3).to_string())

    recent = {(n, c.date()): roc_auc_score(g["target"], g["proba"])
              for (n, c), g in oof[oof["active_recent"]].groupby(["model", "cutoff"])}
    print("\nMean ROC AUC on the baseline's population (active in the last 20 days, "
          "comparable with 03_baseline_model.ipynb):")
    print(pd.Series(recent).groupby(level=0).mean().sort_values(ascending=False).round(4).to_string())

    with step("bootstrap confidence intervals", 1, key="validation: bootstrap"):
        gains = bootstrap_auc_gain(oof)
    print(f"\nROC AUC gain over lr_baseline, 95% bootstrap interval over users ({N_BOOTSTRAP} resamples).")
    print("If the interval contains 0, the gain could be noise:")
    print(gains.round(4).to_string())

    mean_auc = table["roc_auc"].groupby(level=0).mean().sort_values(ascending=False)
    keep = [c.date() for c in COMPARE_CUTOFFS]
    cmp_auc = table[table.index.get_level_values(1).isin(keep)]["roc_auc"].groupby(level=0).mean()
    print("\nMean ROC AUC on 31 Oct + 10 Nov only (comparable with v6's 0.717):")
    print(cmp_auc.sort_values(ascending=False).round(4).to_string())
    print("\nMean ROC AUC (full population), used to pick the submitted model:")
    print(mean_auc.round(4).to_string())
    return oof, mean_auc, blenders



# --------------------------------------------------------------------- main --

def main():
    args = parse_args()
    log(f"Settings: model={'none' if args.no_timestral else args.model}, device={args.device}, "
        f"context={args.context_days}d, cutoff step={args.cutoff_step}d, "
        f"fast timestral={args.fast_timestral}, population={args.population} (>= {args.min_return_events} events), "
        f"sample users={args.sample_users or 'all'}")

    log("STEP 1/7 Loading data")
    with step("loading data", 1, record=False):
        train_ev, test_ev, example = load_data(args.data_dir)
    train_pages = set(train_ev["page"].unique())
    feature_pages = sorted(train_pages & set(test_ev["page"].unique()))
    assert CHURN_PAGE not in feature_pages and CANCEL_PAGE not in feature_pages
    logged_out = find_logged_out_users(test_ev, train_pages)
    log(f"{len(feature_pages)} pages shared by train and test; logged-out test users: {len(logged_out)}", 1)

    cancel = train_ev.loc[train_ev["page"] == CHURN_PAGE].groupby("userId")["time"].min()
    if args.sample_users:
        rng = np.random.default_rng(SEED)
        all_users = train_ev["userId"].unique()
        keep = set(rng.choice(all_users, min(args.sample_users, len(all_users)), replace=False))
        train_ev = train_ev[train_ev["userId"].isin(keep)]
        log(f"sample mode: kept {len(keep):,} training users ({len(train_ev):,} events)", 1)
    test_ev = test_ev[~test_ev["userId"].isin(logged_out)]

    log(f"STEP 2/7 Cancel transition table (training events before {WEIGHTS_UNTIL.date()})")
    with step("estimating P(next click is Cancel | page, level)", 1, key="transition table"):
        table = cancel_transition_table(train_ev, feature_pages, WEIGHTS_UNTIL)
    print_transition_table(table, feature_pages)

    log("STEP 3/7 Building daily activity cubes")
    last_train_cutoff = TEST_CUTOFF - pd.Timedelta(days=HORIZON)
    with step("train cube", 1, record=False):
        train_cube = Cube(train_ev, feature_pages, last_train_cutoff, table, "train")  # no peeking past 10 Nov
    with step("future exposure per user and day (regression targets)", 1, key="exposure targets"):
        future_daily = daily_exposure(train_ev, train_cube.users, feature_pages, table, TEST_CUTOFF)
    with step("future activity per user and day (population filter + click-volume targets)", 1,
              key="future activity"):
        future_any = daily_activity(train_ev, train_cube.users, TEST_CUTOFF)
        future_pages = daily_page_counts(train_ev, train_cube.users, TEST_CUTOFF)
    with step("test cube", 1, record=False):
        test_cube = Cube(test_ev, feature_pages, TEST_CUTOFF, table, "test")
    log("STEP 3b/7 Click-level risk model (one per cutoff, trained on earlier visits only)")
    with step("visit table (risky-page visits + user history)", 1, key="click: visit table"):
        visits = build_visit_table(train_ev, feature_pages)
    log(f"{len(visits):,} risky visits, {int(visits['y'].sum()):,} followed by Cancel", 2)
    del train_ev, test_ev
    cancel_time = cancel.reindex(train_cube.users).to_numpy(dtype="datetime64[ns]")

    first_cutoff = DATA_START + pd.Timedelta(days=HAND_WINDOW)
    cutoffs = pd.date_range(first_cutoff, last_train_cutoff, freq=f"{args.cutoff_step}D")
    cutoffs = cutoffs.union(VALIDATION_CUTOFFS[VALIDATION_CUTOFFS >= first_cutoff])

    log("STEP 4/7 Features (hand-crafted + exposure" + ("" if args.no_timestral else " + Timestral") + ")")
    featurizer = None if args.no_timestral else TimestralFeaturizer(args)
    with step(f"click models for {len(cutoffs) + 1} cutoffs", 1, key="click: fit models"):
        click_models = fit_click_models(visits, list(cutoffs) + [TEST_CUTOFF])
    print_click_importance(click_models[TEST_CUTOFF], visits)
    min_ev = args.min_return_events if args.population == "returning" else 0
    with step(f"training rows for {len(cutoffs)} cutoffs "
              f"({cutoffs[0].date()} to {cutoffs[-1].date()})", 1, record=False):
        data = build_rows(train_cube, cutoffs, "train", featurizer, cancel_time, future_daily, future_any,
                          click_models, min_ev, future_pages)
    with step("test rows", 1, record=False):
        test = build_rows(test_cube, [TEST_CUTOFF], "test", featurizer, click_models=click_models)
    print_shift(data, test)
    print_ceiling(data)
    markov_col, risk_prefix = choose_markov_alpha(data)

    tm_cols = featurizer.names + ["tm_intensity", "tm_p_gen"] if featurizer else []
    hand_cols = [c for c in data.columns if c not in META_COLUMNS and c not in tm_cols]
    all_cols = hand_cols + tm_cols
    lr_expo_cols = (EXPOSURE_LR_FEATURES + ["intensity_rate14", "intensity_rate_all", markov_col]
                    + (["tm_exposure_fc_mean_raw", "tm_intensity"] if featurizer else []))
    vol_cols = [c for c in VOLUME_FEATURES if c in data.columns]
    models = {
        "lr_baseline": Spec(BASELINE_FEATURES, make_lr, weighted=False),   # fixed reference
        "lr_exposure": Spec(lr_expo_cols, make_lr_log),
        "hgb_hand": Spec(hand_cols, functools.partial(make_hgb, monotone=monotone_for(hand_cols))),
    }
    if featurizer:
        models["hgb_timestral"] = Spec(all_cols, functools.partial(make_hgb, monotone=monotone_for(all_cols)))
    best_hgb = "hgb_timestral" if featurizer else "hgb_hand"
    models["exposure_reg"] = Spec(all_cols, functools.partial(make_hgb_reg, monotone=monotone_for(all_cols)),
                                  kind="reg")
    models["gen_markov"] = Spec(vol_cols, functools.partial(make_hgb_reg, monotone=None), kind="markov",
                                rpe_col=markov_col)
    pp_cols = vol_cols + [c for c in data.columns
                          if any(c.startswith(f"{slug(pg)}_") or c == f"rate_all_{slug(pg)}"
                                 or c == f"ratio_{slug(pg)}_per_song_14d" for pg in RISK_PAGES)]
    models["gen_markov_pp"] = Spec(sorted(set(pp_cols)), functools.partial(make_hgb_reg, monotone=None),
                                   kind="markov_pp", risk_prefix=risk_prefix)
    models["gen_rate"] = Spec(["p_gen_rate"], None, kind="fixed")
    if featurizer:
        models["gen_tm"] = Spec(["tm_p_gen"], None, kind="fixed")
    blends = {"blend3": [best_hgb, "lr_exposure", "exposure_reg"],
              "blend4fix": [best_hgb, "lr_exposure", "exposure_reg", "gen_rate"]}
    log(f"{len(data):,} training rows, {len(test):,} test rows, {len(hand_cols)} hand features, "
        f"{len(tm_cols)} Timestral features", 1)

    log(f"STEP 5/7 Validation ({len(models)} models + {len(blends) + 2} blends x "
        f"{len(VALIDATION_CUTOFFS)} cutoffs x {N_FOLDS} folds)")
    with step("validation", 1, record=False):
        oof, mean_auc, blenders = validate(data, models, blends, args)
    chosen = args.force_model or mean_auc.index[0]
    if chosen not in mean_auc.index:
        raise ValueError(f"{chosen} is not available (did you pass --no-timestral?)")
    members = blends.get(chosen, [chosen])
    print(f"\nModel used for the submission: {chosen}"
          + (f" (= {' + '.join(members)})" if chosen in blends else ""))
    sel = oof[oof["model"] == chosen]
    thr_y, thr_p = sel["target"].to_numpy(), sel["proba"].to_numpy()
    if chosen in ("blend_greedy", "stack"):
        # The final learned blend is refitted on both cutoffs: tune the threshold on its own scale.
        base = oof[oof["model"].isin(list(models))]
        wide = base.pivot_table(index=["userId", "cutoff"], columns="model", values="proba")
        thr_y = base.drop_duplicates(["userId", "cutoff"]).set_index(["userId", "cutoff"])["target"] \
            .reindex(wide.index).to_numpy()
        thr_p = np.asarray(blenders[chosen]({m: wide[m] for m in members}))
    t_score, best_val = tune_threshold(thr_y, thr_p, args.threshold_metric)
    val_share = float((thr_p >= t_score).mean())
    print(f"Threshold tuned on all validation cutoffs: score {t_score:.4f} -> {args.threshold_metric} "
          f"{best_val:.4f}, flags {val_share:.1%} of validation users")

    seeds = tuple(SEED + i for i in range(args.final_seeds))
    log(f"STEP 6/7 Final model: {chosen} on all {len(data):,} rows, {len(seeds)} seed(s) for boosting")
    with step("final fit + test prediction", 1, key="final model: fit + predict"):
        test_scores = {}
        for name in members:
            spec = models[name]
            boosting = isinstance(spec.maker, functools.partial)   # LR models are deterministic
            test_scores[name] = spec.fit_predict(data, test, seeds if boosting else (SEED,),
                                                 halflife=args.recency_halflife)
            log(f"{name} done", 2)
        score = blenders[chosen](test_scores) if chosen in blenders else test_scores[chosen]
    flag_plain = score >= t_score
    flag_share = score >= np.quantile(score, 1 - val_share)
    log(f"test users flagged: {flag_plain.mean():.1%} with the validated threshold, "
        f"{flag_share.mean():.1%} with the validation flag share", 2)

    log("STEP 7/7 Writing the submissions")
    with step("writing files", 1, key="write submission"):
        test_idx = test.set_index("userId").index
        os.makedirs("submission", exist_ok=True)
        for suffix, flags in [("", flag_plain), ("_flagshare", flag_share)]:
            target = example["id"].map(pd.Series(flags.astype(int), index=test_idx)).fillna(0).astype(int)
            pd.DataFrame({"id": example["id"], "target": target}).to_csv(
                f"submission/hybrid_v7_submission{suffix}.csv", index=False)
            log(f"submission/hybrid_v7_submission{suffix}.csv: {target.sum()} predicted churners "
                f"of {len(target)}", 2)
        missing = example["id"].map(pd.Series(score, index=test_idx)).isna().sum()
        log(f"{missing} submission ids without a prediction (logged-out / no events) -> 0", 2)
        pd.DataFrame({"id": example["id"],
                      "score": example["id"].map(pd.Series(score, index=test_idx)).fillna(0.0)}).to_csv(
            "submission/hybrid_v7_scores.csv", index=False)
    print("\nhybrid_v7_submission.csv: validated threshold. hybrid_v7_submission_flagshare.csv: same model,")
    print("flags the share of users that was best in validation. Use them as your 2 final picks.")
    print_timing_summary()


if __name__ == "__main__":
    main()
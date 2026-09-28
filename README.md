# Reddit's June 2020 ban wave as a natural experiment

**Question.** On 29 June 2020 Reddit updated its content policy and banned about 2,000
subreddits, including r/The_Donald, r/ChapoTrapHouse, r/GenderCritical and
r/ConsumeProduct. Did the hate speech in those communities **migrate** to the rest of the
platform, or did it **decline** overall?

**Approach.** Difference-in-differences, following the template of Chandrasekharan et
al. (2017), *"You Can't Stay Here"* (CSCW), which studied Reddit's 2015 bans of
r/fatpeoplehate and r/CoonTown. It is extended with a subreddit-level spillover design,
migration accounting, and a simulation harness that checks the estimators against a
known truth.

> **Status:** The pipeline is complete and validated on simulated data. **It has not yet
> been run on real Reddit data.** The build environment could not reach Pushshift, Arctic
> Shift or Reddit, so no numbers here describe the actual ban. See [Running on real
> data](#running-on-real-data).

## Design

### 1. User level: what happened to the people whose communities were banned?

* **Treated:** users with at least 3 comments in a banned subreddit during the 16 weeks before
  the ban. A hashed 20% holdout of them is used only to build the lexicon (see below)
  and is excluded from the analysis.
* **Controls:** users who never commented in a banned subreddit, matched 1:1 (greedy
  Mahalanobis, without replacement, with a caliper) on the following, all measured
  outside banned subreddits:
  * activity
  * active weeks
  * hate-lexicon rate
  * share of hateful comments
  * an SVD embedding of their subreddit mix
* **Outcomes:** all measured outside banned subreddits:

  | Outcome | What it captures |
  |---|---|
  | `hate_tokens` | Lexicon hits per week, in levels. Zero when inactive, so it captures both margins. |
  | `log_hate` | log(1 + lexicon hits) |
  | `hate_per_1k` | Lexicon hits per 1,000 tokens, active weeks only |
  | `hate_share` | Share of comments with a lexicon hit, active weeks only |
  | `active` | Commented that week (the extensive margin, i.e. exit) |
  | `log_comments` | log(1 + comments) |

* **Model:** `y_it = α_i + λ_t + β·Treated_i·Post_t + ε_it`, with standard errors
  clustered by matched pair (Abadie & Spiess 2022). There is one treatment date, so
  TWFE has none of the staggered-adoption problems.
* **Event study:** one coefficient per week (reference week −1), plus a joint Wald
  test that all leads are zero.

### 2. Subreddit level: did receiving communities get more hateful?

`exposure_s` is the share of subreddit *s*'s pre-ban comments written by banned-community
users. A continuous DiD on exposure × post, using **bystanders'** (non-cohort
authors') hate rate, tests for contagion. The rate for all authors tests for net
change. Log rates are the primary outcome (see [what the simulations taught
us](#what-the-simulations-taught-us)).

### 3. Migration accounting: migrated or reduced?

`displacement ratio = β(hate_tokens) / pre-ban in-community hate per user-week`

This is the share of the hate that disappeared with the banned subreddits that
resurfaced elsewhere on Reddit:

| Displacement ratio | Meaning |
|---|---|
| 0 | None of it moved |
| 1 | All of it moved |
| < 0 | Users also became less hateful elsewhere |

The net change in the cohort's platform-wide hate is reported alongside it. It is
computed under two assumptions for the counterfactual in-community level: held flat, or
following the control group's trend. See `src/banshock/decomposition.py`.

### Robustness checks (`src/banshock/robustness.py`)

| Check | Purpose |
|---|---|
| Joint pre-trend test, event-study plots | Parallel trends |
| Placebo ban dates inside the pre-period | Should find nothing |
| Treated-specific linear trend | Sensitivity to diverging trends |
| Donut (drop weeks −2 to 1) | Announcement effects, anticipation, immediate chaos |
| 8-week window | Sensitivity to window length |
| Unmatched controls | Shows what matching buys |
| Clustering by user instead of by pair | Inference choice |
| Randomisation inference (flip labels within pairs) | Design-based p-value |
| Users active both before and after | Intensive margin among survivors |
| Leave one community out / one community only | Heterogeneity. Especially r/The_Donald (quarantined 2019, restricted Feb 2020, users had already left) and r/ChapoTrapHouse (banned for harassment rather than identity hate). `--exclude` drops them from the treatment definition. |

## What the simulations taught us

`banshock.simulate` generates comments in the real data's schema, with deliberate
traps:

* a platform-wide hate shock at the same moment as the ban
* treated users who are more hateful than typical controls
* exit that depends on how heavily users used the banned subreddits
* partial migration combined with deterrence
* no contagion at all

The true effects are computed in closed form. Running the full pipeline on it
(`scripts/monte_carlo.py`, 20 replications) led to three design changes:

1. **Match on an early window and estimate on a later one.** Matching on the whole
   pre-period attenuated the effect by about 20%. Controls picked for looking hateful by
   chance regress toward their mean after the ban (Daw & Hatfield 2018). Matching on
   weeks −16 to −9 and estimating from week −8 removed it:

   | | Bias | CI coverage |
   |---|---|---|
   | Matching on whole pre-period | +0.05 (true effect about −0.23) | 95% |
   | Split windows | −0.009 | 20/20 |
   | Unmatched controls | +0.12 | |

   The pre-trend test rejects at its nominal 5%.
2. **Subreddit outcomes in logs, not levels.** A proportional platform-wide shock raises
   levels most where hate was already high, and those places are the high-exposure
   subreddits. The levels specification "found" contagion in 20 of 20 runs, although the
   simulation has none. The log specification covers the true null in 95% of runs. Adding
   a baseline × post control did not fix levels, because a small subreddit's pre-ban
   rate is a noisy proxy for its baseline. The levels row is kept in the report only as a
   diagnostic.
3. **All banned-subreddit users are the cohort in the subreddit design**, not only those
   above the treatment threshold. Otherwise light users of banned subreddits count as
   bystanders.

Also expect exit (`active` falls) to make the rate outcomes, which condition on
activity, compare different people. Read them together with the level and `active`
outcomes.

## Running

```bash
pip install -e ".[dumps,api,dev]"
pytest                      # 21 tests, about 30 s
banshock demo               # full pipeline on simulated data -> outputs/demo/report.md
python scripts/monte_carlo.py 20
```

## Running on real data

Pushshift's API is closed to non-moderators, but its **dumps** are on Academic Torrents:

* per-subreddit files, which include the banned communities
* monthly `RC_YYYY-MM.zst` comment files, March to October 2020

[Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) is an API alternative
for small pulls (`banshock.ingest.arctic_shift`). Reddit's official API cannot serve banned
subreddits, so it can't be used.

```bash
# 1. comments in banned subs (per-subreddit dumps are enough)
banshock extract-banned dumps/subreddits/{GenderCritical,The_Donald,...}_comments.zst
# 2. full history of the treated cohort + a 2% hashed control pool (one pass over monthly dumps)
banshock extract-cohort dumps/RC_2020-0{3..9}.zst dumps/RC_2020-10.zst
# 3. rank lexicon candidates, then CURATE BY HAND: set keep=false for topic words,
#    names and community jargon that are not hate speech
banshock lexicon --out data/lexicon_candidates.csv
# 4. (optional, recommended) exact subreddit-week totals over all authors
banshock aggregate-subs dumps/RC_2020-*.zst --lexicon data/lexicon_curated.csv
# 5. analysis + report
banshock analyze --lexicon data/lexicon_curated.csv --sub-weeks data/sub_weeks.parquet
banshock --exclude The_Donald ChapoTrapHouse analyze ...   # robustness
```

The design parameters (dates, windows, banned list, thresholds) are in
`config/study.toml`. The banned list is a seed of the large, widely reported communities.
Check it against the archived announcement before a final run.

## Known limitations

* **Lexicon validity.** Terms over-represented in banned communities include topic words.
  Manual curation is required, and a classifier (e.g. Perspective or a HateXplain-style
  model) is the natural cross-check. Anything with `score(body) -> (n_tokens,
  n_hate_tokens, is_hate)` plugs in.
* **Off-platform migration is invisible.** Much of r/The_Donald had already moved to its
  own site. The `active` outcome measures leaving Reddit, not where users went.
* **Lurkers.** Users who read or voted in banned subreddits but never commented can't be
  identified, and end up among the controls or bystanders. That biases the estimates
  toward zero.
* **Deleted content.** Comments removed before archiving are missing. If removals were
  more common in banned subreddits, pre-ban hate is understated there.
* **Few-cluster inference** in the subreddit design. With exposure concentrated in a few
  subreddits, CR1 standard errors ran about 10% too small in simulation (coverage about
  90%). Real data has thousands of subreddits, but a wild cluster bootstrap is a
  worthwhile addition.
* **Parallel-trends sensitivity.** Rambachan & Roth (2023) "honest DiD" bounds would
  quantify how large a violation would overturn the result. Not yet implemented.

## Layout

```
config/study.toml         design parameters
src/banshock/
  ingest/                 .zst dump readers (3 streaming stages) and Arctic Shift client
  text.py, lexicon.py     tokenisation, log-odds lexicon derivation, scoring
  cohorts.py              treated identification, features, matching, balance
  panel.py                user-week and subreddit-week panels
  did.py                  FE absorption, clustered TWFE DiD, event study, Wald tests
  robustness.py           placebo dates, randomisation inference, alternative specs
  decomposition.py        migration accounting
  simulate.py             synthetic data with known truth
  pipeline.py, cli.py     end-to-end run and report
scripts/monte_carlo.py    bias and coverage check
tests/                    estimator vs statsmodels, lexicon, panels, ingestion, end-to-end
```

## References

* Chandrasekharan, E., Pavalanathan, U., Srinivasan, A., Glynn, A., Eisenstein, J., &
  Gilbert, E. (2017). You Can't Stay Here: The Efficacy of Reddit's 2015 Ban Examined
  Through Hate Speech. *PACM HCI (CSCW)*.
* Horta Ribeiro, M., et al. (2021). Do Platform Migrations Compromise Content
  Moderation? Evidence from r/The_Donald and r/Incels. *PACM HCI (CSCW)*.
* Monroe, B., Colaresi, M., & Quinn, K. (2008). Fightin' Words. *Political Analysis*.
* Daw, J. R., & Hatfield, L. A. (2018). Matching and Regression to the Mean in
  Difference-in-Differences Analysis. *Health Services Research*.
* Abadie, A., & Spiess, J. (2022). Robust Post-Matching Inference. *JASA*.
* Rambachan, A., & Roth, J. (2023). A More Credible Approach to Parallel Trends.
  *Review of Economic Studies*.

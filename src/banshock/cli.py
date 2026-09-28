"""Command-line entry point: ``banshock <command>``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from banshock.config import DEFAULT_CONFIG, load_config


def _cfg(args):
    cfg = load_config(args.config)
    if getattr(args, "exclude", None):
        cfg = cfg.without(*args.exclude)
    return cfg


def cmd_demo(args) -> None:
    from banshock.lexicon import Lexicon
    from banshock.pipeline import run
    from banshock.simulate import SimParams, simulate

    cfg = _cfg(args)
    sim = simulate(cfg, SimParams(seed=args.seed))
    c = sim.comments
    banned = c[c.subreddit.isin(cfg.all_banned)]
    # Stand-in for manual curation: keep only the simulator's true hate terms.
    lexicon = None if args.uncurated else Lexicon(frozenset(sim.hate_terms))
    res = run(banned, c, cfg, args.out, lexicon=lexicon, n_perm=args.n_perm, truth=sim.users)
    print(res["main"][["outcome", "coef", "se", "p"]].to_string(index=False))
    if res["truth"] is not None:
        print(res["truth"].to_string(index=False))
    print(f"report: {Path(args.out) / 'report.md'}")


def cmd_extract_banned(args) -> None:
    from banshock.ingest.pushshift_dumps import extract_banned_sub_comments

    n = extract_banned_sub_comments(args.dumps, _cfg(args), Path(args.out))
    print(f"wrote {n} comments to {args.out}")


def cmd_extract_cohort(args) -> None:
    from banshock.cohorts import identify_treated
    from banshock.ingest.pushshift_dumps import extract_cohort_comments

    cfg = _cfg(args)
    banned = pd.read_parquet(args.banned)
    treated = set(identify_treated(banned, cfg).author)
    n = extract_cohort_comments(args.dumps, cfg, treated, set(banned.author), Path(args.out))
    print(f"wrote {n} comments to {args.out}")


def cmd_lexicon(args) -> None:
    from banshock.cohorts import identify_treated
    from banshock.pipeline import lexicon_candidates

    cfg = _cfg(args)
    banned, cohort = pd.read_parquet(args.banned), pd.read_parquet(args.cohort)
    cands = lexicon_candidates(banned, cohort, identify_treated(banned, cfg), set(banned.author), cfg)
    cands.to_csv(args.out, index=False)
    print(f"wrote {len(cands)} candidate terms to {args.out}; curate the 'keep' column before analysis")


def cmd_aggregate_subs(args) -> None:
    from banshock.ingest.pushshift_dumps import aggregate_subreddit_weeks
    from banshock.lexicon import Lexicon

    cfg = _cfg(args)
    banned = pd.read_parquet(args.banned)
    # Every banned-sub author counts as cohort, not only those above the treatment
    # threshold, so light users of banned subs are not mistaken for bystanders.
    cohort = set(banned.author)
    agg = aggregate_subreddit_weeks(args.dumps, cfg, Lexicon.from_csv(args.lexicon).score, cohort)
    agg.to_parquet(args.out, index=False)
    print(f"wrote {len(agg)} subreddit-week-group rows to {args.out}")


def cmd_analyze(args) -> None:
    from banshock.lexicon import Lexicon
    from banshock.pipeline import run

    cfg = _cfg(args)
    lexicon = Lexicon.from_csv(args.lexicon) if args.lexicon else None
    sub_agg = pd.read_parquet(args.sub_weeks) if args.sub_weeks else None
    res = run(pd.read_parquet(args.banned), pd.read_parquet(args.cohort), cfg, args.out,
              lexicon=lexicon, sub_agg=sub_agg, n_perm=args.n_perm)
    print(res["main"][["outcome", "coef", "se", "p"]].to_string(index=False))
    print(f"report: {Path(args.out) / 'report.md'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="banshock", description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--exclude", nargs="*", help="banned subs to drop from the treatment definition (e.g. The_Donald)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="run the full pipeline on simulated data with a known effect")
    p.add_argument("--out", default="outputs/demo")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--uncurated", action="store_true", help="use the raw derived lexicon instead of the true terms")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("extract-banned", help="stage 1: comments in banned subs from .zst dumps")
    p.add_argument("dumps", nargs="+")
    p.add_argument("--out", default="data/banned.parquet")
    p.set_defaults(func=cmd_extract_banned)

    p = sub.add_parser("extract-cohort", help="stage 2: treated users' + sampled pool's comments from monthly dumps")
    p.add_argument("dumps", nargs="+")
    p.add_argument("--banned", default="data/banned.parquet")
    p.add_argument("--out", default="data/cohort.parquet")
    p.set_defaults(func=cmd_extract_cohort)

    p = sub.add_parser("lexicon", help="rank candidate lexicon terms for manual curation")
    p.add_argument("--banned", default="data/banned.parquet")
    p.add_argument("--cohort", default="data/cohort.parquet")
    p.add_argument("--out", default="data/lexicon_candidates.csv")
    p.set_defaults(func=cmd_lexicon)

    p = sub.add_parser("aggregate-subs", help="stage 3: subreddit-week totals over all authors from monthly dumps")
    p.add_argument("dumps", nargs="+")
    p.add_argument("--banned", default="data/banned.parquet")
    p.add_argument("--lexicon", required=True)
    p.add_argument("--out", default="data/sub_weeks.parquet")
    p.set_defaults(func=cmd_aggregate_subs)

    p = sub.add_parser("analyze", help="run matching, DiD, robustness and write the report")
    p.add_argument("--banned", default="data/banned.parquet")
    p.add_argument("--cohort", default="data/cohort.parquet")
    p.add_argument("--lexicon", help="curated lexicon CSV (token, keep)")
    p.add_argument("--sub-weeks", help="output of aggregate-subs")
    p.add_argument("--out", default="outputs/real")
    p.add_argument("--n-perm", type=int, default=500)
    p.set_defaults(func=cmd_analyze)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()

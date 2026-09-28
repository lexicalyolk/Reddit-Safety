"""Monte Carlo check of the full pipeline: bias and CI coverage against the simulator truth.

Usage: python scripts/monte_carlo.py [n_reps]
"""
import dataclasses, sys, tempfile
import pandas as pd
from banshock.config import load_config
from banshock.simulate import simulate, SimParams
from banshock.lexicon import Lexicon
from banshock import pipeline
pipeline.plots.event_study_plot = lambda *a, **k: None
pipeline.plots.raw_trends_plot = lambda *a, **k: None
cfg = dataclasses.replace(load_config(), pre_weeks=16, post_weeks=10)
rows=[]
for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 20):
    sim = simulate(cfg, SimParams(n_treated=500, n_pool=3000, seed=100+seed))
    c=sim.comments
    r = pipeline.run(c[c.subreddit.isin(cfg.all_banned)], c, cfg, tempfile.mkdtemp(), lexicon=Lexicon(frozenset(sim.hate_terms)), n_perm=5, truth=sim.users)
    t=r["truth"].iloc[0]; sub=r["subreddit"].query("outcome=='log_hate_rate_other' and not weighted").iloc[0]
    lvl=r["subreddit"].query("outcome=='hate_per_1k_other' and not weighted").iloc[0]
    rows.append({"seed":seed,"truth":t.truth,"est":t.estimate,"covered":t.covered,"unmatched":t.unmatched_estimate,
                 "pt_p":r["pretrend"].set_index("outcome").p["hate_tokens"],
                 "sub_log_covers0": sub.ci_low<0<sub.ci_high, "sub_level_covers0": lvl.ci_low<0<lvl.ci_high})
d=pd.DataFrame(rows); print(d.round(3).to_string())
print("coverage",d.covered.mean(),"mean bias",(d.est-d.truth).mean(),"unmatched bias",(d.unmatched-d.truth).mean(),
      "pretrend rejections@5%",(d.pt_p<.05).mean(),"sub log null coverage",d.sub_log_covers0.mean(),"sub level null coverage",d.sub_level_covers0.mean())


import csv
import numpy as np
import problems as prb


SEEDS = range(10)
IND_STEPS = 200

BASE = {"gb_switch": False, "gb_flip": 0}

GROUP_PARAMS = {"mut_sd": None, "eval_steps": None, "gens": None}

FIELDS = ["comp", "arm" "alloc", "seed", "steps," "start_mean", "final_mean",
          "mean_diff", "final_prey", "collapsed", "extinct"]

def build_selection_alloc():
    """Returns list of (arm, overrides) for selection x allocation."""
    configs = []
    for arm in ("individual", "group"): 
        for alloc in ("tiered", "proportional"):
            configs.append((arm, {"alloc": alloc}))
    return configs

def run_single_config(name, arm, overrides, seed):
    """Single config and seed to one row dict labeled by FIELDS."""
    p = {**prb.TOTAL_PARAMS, **BASE, **overrides}
    if arm == "individual":
        steps = IND_STEPS
        cell_h, global_h, gene_h = prb.run_env(p, seed, steps, record=True)
        s = prb.summarize_run(global_h, cell_h, gene_h, p)
    else:
        p.update(GROUP_PARAMS); steps = p["gens"] * p["eval_steps"]
        cell_h, global_h, col_h, gene_h = prb.run_group_env(p, seed, record=True)
        s = prb.summarize_group_run(global_h, col_h, gene_h, p)

    return {"comparison": name, "arm": arm, "alloc": p["alloc"], "seed": seed,
            "steps": steps, "start_mean": s["start_mean"], "final_mean": s["final_mean"],
            "mean_diff": s["mean_diff"], "final_prey": s["final_prey"],
            "collapsed": s["first_collapse"] is not None,
            "extinct": s["extinct"] if arm == "individual" else ""}


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

import csv
import numpy as np
import problems as prb


SEEDS = range(10)
IND_STEPS = 200

BASE = {"gb_switch": False, "gb_flip": 0}

GROUP_PARAMS = {"mut_sd": 0.1, "eval_steps": 5, "gens": 40}

FIELDS = ["comparison", "arm", "alloc", "seed", "steps", "start_mean", "final_mean",
          "mean_diff", "final_prey", "collapsed", "extinct", "gb_switch", "gb_strt",
          "gb_shr", "gb_scope", "final_beard", "final_beard_effort", "final_nonbeard_effort",
          "cells_extinct", "n_clusters", "top_share", "first_collapse"]

def build_scope():
    """Individual tiered: gb_scope global vs local at gb_shr 1.0."""
    base = {"alloc": "tiered", "gb_switch": True, "gb_shr": 1.0}
    configs = []
    for scope in ("global", "local"):
        for strt in (0.7, 0.3):
            configs.append(("individual", {**base, "gb_scope": scope, "gb_strt": strt}))
    return configs

def build_sharing():
    """Individual tiered: gb sharing off vs on, gb_shr = 0 control."""
    base = {"alloc": "tiered", "gb_scope": "global"}
    configs = []
    configs.append(("individual", {**base, "gb_switch": False}))
    for shr in (0.0, 0.5, 1.0):
        configs.append(("individual", {**base, "gb_switch": True, "gb_strt": 0.7, "gb_shr": shr}))
        configs.append(("individual", {**base, "gb_switch": True, "gb_strt": 0.3, "gb_shr": shr}))
    return configs

def build_selection_alloc():
    """Returns list of (arm, overrides) for selection x allocation."""
    configs = []
    for arm in ("individual", "group"): 
        for alloc in ("tiered", "proportional"):
            configs.append((arm, {"alloc": alloc}))
    return configs

COMPARISONS = {
    "selection_alloc": build_selection_alloc,
    "sharing": build_sharing,
    "scope": build_scope,
}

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
    n_clusters, top_share = global_h["clusters"]

    return {"comparison": name, "arm": arm, "alloc": p["alloc"], "seed": seed,
            "steps": steps, "start_mean": s["start_mean"], "final_mean": s["final_mean"],
            "mean_diff": s["mean_diff"], "final_prey": s["final_prey"],
            "collapsed": s["first_collapse"] is not None,
            "extinct": s["extinct"] if arm == "individual" else "",
            "gb_switch": p["gb_switch"], "gb_strt": p["gb_strt"], "gb_shr": p["gb_shr"],
            "gb_scope": p["gb_scope"], "final_beard": s["final_beard"], "final_beard_effort": s["final_beard_effort"],
            "final_nonbeard_effort": s["final_nonbeard_effort"], "cells_extinct": s.get("cells_extinct", ""),
            "n_clusters": n_clusters, "top_share": top_share, "first_collapse": s["first_collapse"]}

def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

def main(names, seeds):
    for name in names:
        rows = []

        for arm, overrides in COMPARISONS[name]():
            for seed in seeds:
                rows.append(run_single_config(name, arm, overrides, seed))
            print(f"{name} | {arm} | {overrides} | {len(seeds)} seeds done")

        write_csv(rows, f"results_{name}.csv")
        print(f"wrote results_{name}.csv ({len(rows)} rows)")

if __name__ == "__main__":
    main([list(COMPARISONS)], SEEDS)
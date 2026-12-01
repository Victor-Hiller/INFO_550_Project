
import csv
import numpy as np
import problems as prb

comps = [1,2,3,4]
SEEDS = range(10)
FIELDS = ["arm", "alloc", "seed", "strt_mean", "final_mean", "mean_diff",
          "final_prey", "collapsed", "extinct"]

def run_individual(alloc):
    p = dict(prb.TOTAL_PARAMS)
    p["gb_switch"] = False
    p["alloc"] = alloc
    rows = []
    for seed in SEEDS:
        prey_h, pop_h, mean_h, extra = prb.run_env(p, seed, 200, record=True)
        s = prb.summarize_run(prey_h, pop_h, mean_h, p)
        strt_mean = float(np.mean(extra["genomes"][0][:,0]))
        rows.append({
            "arm": "individual",
            "alloc": alloc,
            "seed": seed,
            "strt_mean": strt_mean,
            "final_mean": s["final_mean"],
            "mean_diff": s["final_mean"] - strt_mean,
            "final_prey": s["final_prey"],
            "collapsed": s["first_collapse"] is not None,
            "extinct": s["extinct"]
        })
    return rows

def run_group(alloc):
    gp = dict(prb.TOTAL_PARAMS)
    gp["gb_switch"] = False
    gp["alloc"] = alloc
    gp["mut_sd"] = 0.1
    gp["gens"] = 100
    rows = []
    for seed in SEEDS:
        prey_h, score_h, mean_h, gene_h = prb.run_group_selection(gp, seed, record=True)
        s = prb.summarize_group_run(prey_h, score_h, mean_h, gene_h, gp)
        rows.append({
            "arm": "group",
            "alloc": alloc,
            "seed": seed,
            "strt_mean": s["strt_mean"],
            "final_mean": s["final_mean"],
            "mean_diff": s["mean_diff"],
            "final_prey": s["final_prey"],
            "collapsed": s["first_collapse"] is not None,
            "extinct": ""
        })
    return rows

def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

all_rows = []
if 1 in comps: all_rows += run_individual("tiered")
if 2 in comps: all_rows += run_individual("proportional")
if 3 in comps: all_rows += run_group("tiered")
if 4 in comps: all_rows += run_group("proportional")

write_csv(all_rows, "results.csv")

cells = [("individual", "tiered"), ("individual", "proportional"),
         ("group", "tiered"), ("group", "proportional")]

for arm, alloc, in cells:
    cell = [r for r in all_rows if r["arm"] == arm and r["alloc"] == alloc]
    if len(cell) == 0:
        continue
    n_collapsed = sum(r["collapsed"] for r in cell)
    n_extinct = sum(r["extinct"] for r in cell) if arm == "individual" else "n/a"
    finals = [r["final_mean"] for r in cell]
    print(arm, alloc, "| collapsed", n_collapsed, "| extinct", n_extinct,
          "| final mean", round(min(finals), 3), "to", round(max(finals), 3))

for seed in SEEDS:
    vals = [r["strt_mean"] for r in all_rows if r["seed"] == seed]
    ok = np.ptp(vals) < 1e-12
    print("seed", seed, "same start", "PASS" if ok else "FAIL")
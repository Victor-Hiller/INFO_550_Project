
import csv
import numpy as np
import problems as prb


SEEDS = range(10)
BASE = {"gb_switch": False, "gb_flip": 0}

GROUP_PARAMS = {"mut_sd": None, "eval_steps": None, "gens": None}

FIELDS = ["comp", "arm" "alloc", "seed", "steps," "start_mean", "final_mean",
          "mean_diff", "final_prey", "collapsed", "extinct"]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
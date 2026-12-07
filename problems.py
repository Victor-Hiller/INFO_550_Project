'''
Scavenger environment, logistic prey population that is attacked
by predation. Scavengers expend effort either gathering waste for
food or defending prey, defense is shared while food is private.
Toggle for green-beard allows beard population to share food with
each other.
'''

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from algorithms import GA_PARAMS, SELECTION_PARAMS, create_population, mutate_group, next_gen

# Column positions in each cell's genome array
EFFORT, BEARD, X, Y  = 0, 1, 2, 3

# Key for statistics recorded during run
STAT_KEYS = ["pop", "mean_eff", "beard", "beard_eff", "nonbeard_eff", "prey"]

# Environmental parameters:
ENV_PARAMS = {
    #Prey and predation:
   "prey_strt": 50.0,     # starting population of prey
   "base_pred": 15,       # number of prey eaten per step
   "def_str": 0.5,        # unit of defense that cancels amount of predation
   "grw_rate": 0.5,       # rate of logisitic growth of prey population
   "carry_cap": 100,      # growth slows as prey approaches this number
   # Food allocation:
   "wste_per_prey": 1,     # amount of waste made by a single prey
   "gthr_min": 0.4,        # minimum effort threshold for gathering
   "gthr_max": 0.75,       # maximum effort threshold for gathering
   "top_food_min": 2,      # minimum amount of food for top demand
   "top_food_max": 5,      # maximum amount of food for top demand
   # Green beard:
   "gb_shr": 0.5,          # fraction of each beard's food put into share pool
   "gb_scope": "global",   # determines if green-beard sharing is global or local
}

# Grid parameters:
GRID_PARAMS = {
   "grid_w": 3,            # grid width boxes
   "grid_h": 3,            # grid height boxes
   "cell_size": 20.0,      # same units as move_size and radius
   "move_size": 0.5,       # size a single movement is for a scavenger
   "n_moves": 3,           # number of moves that can be taken in a step
   "neutral_eff": 0.5,     # fixed cutoff between attract and repel
   "gb_attract": 0.5,      # weight for green beards to be attracted to other green beards
   "spawn_sd": 1,          # standard deviation of how far offspring spawns from parent
}

TOTAL_PARAMS = {**ENV_PARAMS, **GA_PARAMS, **GRID_PARAMS, **SELECTION_PARAMS}          

def create_positions(n, cell_size):
   """Return n (x, y) positions inside one cell, shape (n, 2)"""
   return np.random.uniform(0, cell_size, size=(n, 2))

def create_cell_genomes(n, params):
   """
   Build one cell's genome array, shape (n, 4):
   columns are effort, beard, x, y.
   """
   traits = create_population(params, n)
   pos = create_positions(n, params["cell_size"])

   return np.column_stack([traits, pos])

def create_world(params):
   """
   Build the starting state for the grid.
   Returns:
      prey: array of shape (grid_h, grid_w), one prey value per cell
      cells: list of lists, cell[r][c] is that cell's genome array
   """
   counts = np.full([params["grid_h"], params["grid_w"]], params["scav_strt"])
   
   prey = np.full([params["grid_h"], params["grid_w"]], params["prey_strt"], dtype=float)

   cells = [[create_cell_genomes(counts[r, c], params) for c in range(params["grid_w"])] for r in range(params["grid_h"])]

   return prey, cells

def get_directions(pos, efforts, beards, params):
   """
   For every scavenger in one cell, work out which way it wants to move.
   Direction is determined by effort-based weighting where neighbors with low
   effort attracts and high effort repels. For green beards, bearder-bearder 
   pairs within radius get a fixed attraction gb_attract in addtion to the
   effort-based weighting for direction.
   Returns: dir_array and has_nb.
   """
   vecs = pos[None, :, :] - pos[:, None, :]
   dis = np.linalg.norm(vecs, axis=2)
   safe_dis = np.where(dis > 0, dis, 1)
   unit_vecs = vecs / safe_dis[:, :, None]

   neighbors = (dis < params["radius"]) & (dis > 0)
   eff_weights = params["neutral_eff"] - efforts
   pair_weights = eff_weights[None, :] * neighbors

   if params["gb_switch"]:
      bearders = beards > 0.5
      both = bearders[:, None] & bearders[None, :]
      gb_neighbors = both & neighbors
      pair_weights = np.where(gb_neighbors, params["gb_attract"], pair_weights)

   weighted_vecs = unit_vecs * pair_weights[:, :, None]
   total = np.sum(weighted_vecs, axis=1)
   length = np.linalg.norm(total, axis=1)
   safe_length = np.where(length > 0, length, 1)

   dir_array = total / safe_length[:, None]
   has_nb = neighbors.any(axis=1)

   return dir_array, has_nb

def move_scavengers(genomes, params):
   """
   Move every scavenger in a cell n_moves times, each of length move_size.
   Direction comes from get_directions (effort-based attract/repulsion vector).
   When a scavenger has no neighbors it moves in a random direction, while 
   if they have no net force from neighbors they remain still.
   Returns copy of genomes with modified position.
   """
   new = genomes.copy()
   pos = new[:, [X, Y]]

   for _ in range(params["n_moves"]):
      dirs, has_nb = get_directions(pos, new[:, EFFORT], new[:, BEARD], params)
      lonely = ~has_nb
      lone_ang = np.random.uniform(0, 2*np.pi, size=lonely.sum())
      dirs[lonely] = np.column_stack((np.cos(lone_ang), np.sin(lone_ang)))
      pos = pos + params["move_size"] * dirs
      pos = np.clip(pos, 0, params["cell_size"])

   new[:, [X, Y]] = pos
   return new

def move_world(cells, params):
   """
   Apply move_scavengers to every cell and return a new grid of genome arrays.
   Scavengers stay in their own cell, input is not modified.
   """
   new_cells = []
   for r in range(params["grid_h"]):
      row = []
      for c in range(params["grid_w"]):
         row.append(move_scavengers(cells[r][c], params))
      new_cells.append(row)
   return new_cells

def step_prey(prey, efforts, params):
   """
   Prey step where the prey population either grows (when prey growth beats 
   predation) or shrinks (when predation exceeds prey growth). Returns the max 
   between 0 and new_prey.
   """
   total_def = np.sum(1 - efforts)
   real_pred = max(0, params["base_pred"] - total_def * params["def_str"])
   grw_prey = params["grw_rate"] * prey * (1 - prey / params["carry_cap"])
   new_prey = prey + grw_prey - real_pred
   return max(0, new_prey)

def scav_effort_to_food_tiered(prey, efforts, params):
   """
   Turns the scavengers' efforts into food based on the total amount of prey
   (food_pool = wste_per_prey * prey). Assigns food based off the level of effort 
   a scavenger puts towards gathering food. There are three tiers of demands that 
   the scavengers can fall into.
      - bot_tier: where no food is demanded by the scavenger (effort < gthr_min)
        * implicit, not represented as a variable
      - mid_tier: where only one food is demanded (gthr_min <= effort < gthr_max)
      - top_tier: where more food is demanded to reproduce in the range top_food_min 
        to top_food_max, this amount grows geometrically with effort (effort >= gthr_max)

   Once demands for food have been assigned it is then distributed, with highest 
   effort first until pool runs out. The function then returns an array of food 
   amounts received by each scavenger.
   """
   mid_tier = (efforts >= params["gthr_min"]) & (efforts < params["gthr_max"])
   top_tier = efforts >= params["gthr_max"]

   demands = np.zeros(len(efforts))
   demands[mid_tier] = 1

   top_eff = (efforts[top_tier] - params["gthr_max"]) / (1 - params["gthr_max"])
   base = params["top_food_max"] / params["top_food_min"]
   demands[top_tier] = params["top_food_min"] * base ** top_eff

   food_pool = prey * params["wste_per_prey"]
   order = np.argsort(efforts)[::-1]
   food = np.zeros(len(efforts))

   for i in order:
      give = min(demands[i], food_pool)
      food[i] = give
      food_pool = food_pool - food[i]

   return food

def scav_effort_to_food_prop(prey, efforts, params):
   """
   Individual selection allocation: entire food pool is split in proportion to each 
   scavenger's effort with the total effort of the population. When no gathering 
   occurs for the population, no food is awarded to any of them.
   Returns an array of food amounts, shape (n,).
   """
   food_pool = prey * params["wste_per_prey"]
   food = np.zeros(len(efforts))
   tot_effs = efforts.sum()

   if tot_effs == 0:
      return food

   food = food_pool * efforts / tot_effs
   return food

def label_cluster(adj):
   """
   Labels scavengers in same cluster, based off symmetric boolean 
   adjacency matrix (n, n). Scavenger with no neighbors keeps its own
   index.
   Returns int array (n,).
   """
   n = len(adj)
   labels = np.arange(n)

   for _ in range(n):
      neighbor_min = np.where(adj, labels[None, :], n).min(axis=1)
      new_labels = np.minimum(labels, neighbor_min)

      if np.array_equal(new_labels, labels):
         return labels
      labels = new_labels

   return labels

def share_food_local(food, genomes, params):
   """
   For green-beard population, sharing is only done locally. Each bearder give gb_shr
   portion of food to a pool, this pool is split equally among bearders within the
   same cluster neighborhood. Where a cluster is connected through chains of bearders.
   A bearder with no neighbors keeps all of their food.
   Returns new food array, same shape as food. 
   """
   bearders = genomes[:, BEARD] > 0.5
   both = bearders[:, None] & bearders[None, :]
   n_food = len(food)

   pos = genomes[:, [X, Y]]
   vecs = pos[None, :, :] - pos[:, None, :]
   dis = np.linalg.norm(vecs, axis=2)
   near = (dis < params["radius"]) & (dis > 0)

   gb_neighbor = both & near
   n_neighbor = gb_neighbor.sum(axis=1)
   gb_nbhood = label_cluster(gb_neighbor)

   given = np.where(n_neighbor >= 1, params["gb_shr"] * food, 0)
   pool_total = np.bincount(gb_nbhood, weights=given, minlength=n_food)
   pool_size = np.bincount(gb_nbhood, weights=bearders.astype(float), minlength=n_food)
   total_gb_clust = pool_total[gb_nbhood]
   size_gb_clust = pool_size[gb_nbhood]

   share = total_gb_clust / np.maximum(size_gb_clust, 1)
   share = np.where(bearders, share, 0)
   new_food = food - given + share
   
   return new_food

def share_food_global(food, genomes, params):
   """
   Only when green-beard population (bearders) is present, this function is used to 
   distributedcfood amongst them. Portion of each bearder's food is taken equal to
   gb_shr, this amount is added to a pool. This total pool is then shared among
   all the bearders equally. Returns whole food pool after sharing.
   """
   bearders = genomes[:,1] > 0.5
   n_bearders = np.sum(bearders)

   if n_bearders == 0:
      return food

   new_food = food.copy()
   given = params["gb_shr"] * new_food[bearders]
   shr_pool = np.sum(given)
   new_food[bearders] = new_food[bearders] - given + shr_pool / n_bearders

   return new_food

def world_positions(cells, params):
   """Pooled genomes with positions shifted to grid coordinates."""
   shifted = []
   for r in range(params["grid_h"]):
      for c in range(params["grid_w"]):
         copy = cells[r][c].copy()
         copy[:, X] = (c * params["cell_size"]) + copy[:, X]
         copy[:, Y] = (r * params["cell_size"]) + copy[:, Y]
         shifted.append(copy)
   return np.concatenate(shifted)

def genome_stats(genome_array):
   """
   Summary statistics for a genome array, either a single cell or pooled grid.
   Returns (pop, mean_eff, beard_frac, beard_eff, nonbeard_eff).
   Empty arrary give pop 0 and nan for rest, groups with no members gives nan.
   """
   pop = len(genome_array)
   if pop == 0:
      return 0, np.nan, np.nan, np.nan, np.nan

   bearders = genome_array[:, BEARD] > 0.5

   mean_eff = np.mean(genome_array[:, EFFORT])
   beard_frac = float(bearders.sum() / pop)
   beard_eff = np.mean(genome_array[bearders, EFFORT]) if bearders.any() else np.nan
   nonbeard_eff = np.mean(genome_array[~bearders, EFFORT]) if (~bearders).any() else np.nan
   
   return pop, mean_eff, beard_frac, beard_eff, nonbeard_eff

def new_stat_history():
   """Returns dict with fresh empty list for each stat in STAT_KEYS."""
   return {key: [] for key in STAT_KEYS}

def record_stats(hist, genome_array, prey_val):
   """Appends a step's stats for genome_array and prey_val onto hist."""
   pop, mean_eff, beard_frac, beard_eff, nonbeard_eff = genome_stats(genome_array)
   vals = (pop, mean_eff, beard_frac, beard_eff, nonbeard_eff, prey_val)
   for key, val in zip(STAT_KEYS, vals):
      hist[key].append(val)

def run_env(params, seed, steps, record=True):
   """
   Runs the environment with a random seed and selected amount of steps, note params
   must be dictionary {TOTAL_PARAMS}, and toggle for recording genome. 
   Start of function generates the scavenger population with either fixed or randomized
   effort (toggled with rand_eff). Option for how food is awarded to the scavengers,
   either tiered or proportional food allocation. If record=True, the genomes each step
   for the population will be recorded and returned at the end. When green beards are 
   active food sharing among them can either be global (sharing across cell despite
   distance) or local (food sharing only within neighborhood cluster of green beards).
   After runs through steps in the following order:
      - Prey population calculation
      - Food pool distribution (sharing only if gb_switch=True)
      - Next generation of scavengers
      - Population statistics
   
   After each step statistics in STAT_KEYS are produced for each cell and global.
   Returns two stat dicts (cell_h and global_h), a stat list (gene_h), and stats 
   for clusters.
   """
   np.random.seed(seed)

   prey, cells = create_world(params)
   global_h = new_stat_history()
   cell_h = {(r, c): new_stat_history()
            for r in range(params["grid_h"]) for c in range(params["grid_w"])}
   gene_h = []

   if record:
      gene_h.append(world_positions(cells, params))

   for t in range(steps):
      cells = move_world(cells, params)

      for r in range(params["grid_h"]):
         for c in range(params["grid_w"]):
            genomes = cells[r][c]
            if len(genomes) == 0:
               continue

            efforts = genomes[:, EFFORT]
            prey[r, c] = step_prey(prey[r, c], efforts, params)

            if params["alloc"] == "tiered":
               food = scav_effort_to_food_tiered(prey[r, c], efforts, params)
            elif params["alloc"] == "proportional":
               food = scav_effort_to_food_prop(prey[r, c], efforts, params)
            else:
               raise ValueError(f"Unknown allocation: {params['alloc']}")

            if params["gb_switch"]:
               if params["gb_scope"] == "global":
                  food = share_food_global(food, genomes, params)
               elif params["gb_scope"] == "local":
                  food = share_food_local(food, genomes, params)
               else:
                  raise ValueError(f"Unknown green beard scope: {params['gb_scope']}")

            cells[r][c] = next_gen(genomes, food, params)

      alive = np.array([[len(g) > 0 for g in row] for row in cells])
      all_gen = np.concatenate([g for row in cells for g in row])
      mean_prey = prey[alive].mean() if alive.any() else 0.0

      for r in range(params["grid_h"]):
         for c in range(params["grid_w"]):
            cell_prey_val = prey[r, c] if alive[r, c] else np.nan
            record_stats(cell_h[r, c], cells[r][c], cell_prey_val)

      record_stats(global_h, all_gen, mean_prey)

      if record:
         gene_h.append(world_positions(cells, params))

      if len(all_gen) == 0:
         break

   global_h["clusters"] = cluster_stats(cells, params)

   return cell_h, global_h, gene_h

def run_group_env(params, seed, record=True):
   """
   Runs environment as group selection on the grid. Each column is its own 
   competition, cells in column are competing groups. Each generation every
   cell is evaluated using evaluate_group, winner cell's genomes and prey are
   copied across column's cells and genomes of each copy are mutated. 
   Returns cell_h, global_h, col_h (per column winner row and score), gene_h,
   and stats for clusters.
   """
   np.random.seed(seed)

   prey, cells = create_world(params)

   global_h = new_stat_history()
   cell_h = {(r, c): new_stat_history()
             for r in range(params["grid_h"]) for c in range(params["grid_w"])}
   col_h = {c: {"parent": [], "score": []} for c in range(params["grid_w"])}
   gene_h = []

   if record:
      gene_h.append(world_positions(cells, params))

   for gen in range(params["gens"]):
      scores = np.zeros((params["grid_h"], params["grid_w"]))

      for r in range(params["grid_h"]):
         for c in range(params["grid_w"]):
            scores[r, c], prey[r, c], cells[r][c] = evaluate_group(cells[r][c], prey[r, c], params)

      all_gen = np.concatenate([g for row in cells for g in row])
      mean_prey = prey.mean()

      record_stats(global_h, all_gen, mean_prey)
      if record:
         gene_h.append(world_positions(cells, params))

      for r in range(params["grid_h"]):
         for c in range(params["grid_w"]):
            cell_prey_val = prey[r, c]
            record_stats(cell_h[r, c], cells[r][c], cell_prey_val)

      for c in range(params["grid_w"]):
         par = int(np.argmax(scores[:, c]))
         par_genomes, par_prey = cells[par][c], prey[par, c]
         col_h[c]["parent"].append(par); col_h[c]["score"].append(scores[par, c])
         for r in range(params["grid_h"]):
            cells[r][c] = mutate_group(par_genomes, params)
            prey[r, c] = par_prey

      if not prey.any():
         break

   global_h["clusters"] = cluster_stats(cells, params)

   return cell_h, global_h, col_h, gene_h

def evaluate_group(genomes, prey_strt, params):
   """
   Runs one fixed-size group for eval_steps steps, with movement, step prey,
   food allocation, sharing (if gb_switch). No births or deaths occur for group
   selection environment. Score is mean food per scavenger over the steps.
   Returns score, prey_end, and genomes_end, winner keeps its moved positions.
   """
   prey = prey_strt
   total = 0.0

   for t in range(params["eval_steps"]):
      genomes = move_scavengers(genomes, params)
      efforts = genomes[:, EFFORT]
      prey = step_prey(prey, efforts, params)
      
      if params["alloc"] == "tiered":
         food = scav_effort_to_food_tiered(prey, efforts, params)
      elif params["alloc"] == "proportional":
         food = scav_effort_to_food_prop(prey, efforts, params)
      else:
         raise ValueError(f"Unknown allocation: {params['alloc']}")

      if params["gb_switch"]:
         if params["gb_scope"] == "global":
            food = share_food_global(food, genomes, params)
         elif params["gb_scope"] == "local":
            food = share_food_local(food, genomes, params)
         else:
            raise ValueError(f"Unknown green beard scope: {params['gb_scope']}")
         
      total += food.mean()

   score = total / params["eval_steps"]
   return score, prey, genomes

def last_valid(vals):
   """Returns last non-nan value in list, nan if none."""
   arr = np.array(vals, dtype=float)
   valid = ~np.isnan(arr)
   idx = np.where(valid)[0]
   if len(idx) == 0:
      return np.nan
   return float(arr[idx[-1]])

def summarize_run(global_h, cell_h, gene_h, params):
   """
   Produces summary statistics for an individual selection run. The 
   variable first_collapse is a step index (entry in global_h per step) 
   showing when prey population collapses (when prey is 10% of carry
   capacity) and freeze_step when scavenger population freezes (step 
   after last diff index i + 1).
   Returns dictionary of:
   extinct, ext_step, start_mean, final_mean, mean_diff, final_prey, final_pop,
   final_beard, final_beard_effort, final_nonbeard_effort, cells_alive,
   cells_extinct, first_collapse, first_zero, peak_pop, frozen, freeze_step.
   """
   pop_h, prey_h = global_h["pop"], global_h["prey"]
   n = len(pop_h) 
   extinct = pop_h[-1] == 0
   ext_step = n - 1 if extinct else None
   strt_mean = float(np.mean(gene_h[0][:, EFFORT]))

   final_prey = float(prey_h[-1])
   final_pop = int(pop_h[-1])
   final_mean = last_valid(global_h["mean_eff"])
   final_beard = last_valid(global_h["beard"])
   final_beard_eff = last_valid(global_h["beard_eff"])
   final_nonbeard_eff = last_valid(global_h["nonbeard_eff"])

   cells_alive = int(sum(cell_h[r, c]["pop"][-1] > 0 for r, c in cell_h))
   cells_extinct = len(cell_h) - cells_alive

   prey_zero = np.where(np.array(prey_h) == 0)[0]
   threshold = 0.1 * params["carry_cap"]
   collapse_arr = np.where(np.array(prey_h) < threshold)[0]

   first_collapse = int(collapse_arr[0]) if len(collapse_arr) > 0 else None
   first_zero = int(prey_zero[0]) if len(prey_zero) > 0 else None

   frozen = n >= 5 and not extinct and len(set(pop_h[-5:])) == 1
   changes = np.where(np.diff(pop_h) != 0)[0]
   freeze_step = (int(changes[-1]) + 1 if len(changes) > 0 else 0) if frozen else None
   
   return {"extinct": extinct, "ext_step": ext_step, "start_mean": strt_mean,
           "final_mean": final_mean, "mean_diff": (final_mean - strt_mean), 
           "final_prey": final_prey, "final_pop": final_pop, "final_beard": final_beard,
           "final_beard_effort": final_beard_eff, "final_nonbeard_effort": final_nonbeard_eff,
           "cells_alive": cells_alive, "cells_extinct": cells_extinct, "first_collapse": first_collapse,
           "first_zero": first_zero, "peak_pop": max(pop_h), "frozen": frozen,
           "freeze_step": freeze_step}

def summarize_group_run(global_h, col_h, gene_h, params):
   """
   Produces summary statistics for an group selection run. Contains
   first_collpase as a generation index (entry in global_h per gen) 
   that tells when prey collapses.
   Returns dictionary of: 
   n_gens, start_mean, final_mean, mean_diff, final_score, final_prey, 
   final_beard, final_beard_effort, final_nonbeard_effort,
   first_collapse, stopped_early.
   """
   score_h = np.mean([col_h[c]["score"] for c in col_h], axis=0)
   _, prey_h = global_h["pop"], global_h["prey"]
   final_prey = float(prey_h[-1])
   n_gens = int(len(prey_h))

   strt_mean = float(np.mean(gene_h[0][:, EFFORT]))
   final_mean = last_valid(global_h["mean_eff"])
   final_score = float(score_h[-1])
   final_beard = last_valid(global_h["beard"])
   final_beard_eff = last_valid(global_h["beard_eff"])
   final_nonbeard_eff = last_valid(global_h["nonbeard_eff"])

   threshold = 0.1 * params["carry_cap"]
   collapse_arr = np.where(np.array(prey_h) < threshold)[0]
   first_collapse = int(collapse_arr[0]) if len(collapse_arr) > 0 else None
   stopped_early = n_gens < params["gens"]

   return {"n_gens": n_gens, "start_mean": strt_mean, "final_mean": final_mean,
           "mean_diff": final_mean - strt_mean, "final_score": final_score,
           "final_prey": final_prey, "final_beard": final_beard,
           "final_beard_effort": final_beard_eff, "final_nonbeard_effort": final_nonbeard_eff,
           "first_collapse": first_collapse, "stopped_early": stopped_early}

def cluster_stats(cells, params):
   """Returns number of green beard clusters and largest cluster's share of bearders."""
   sizes = []
   for row in cells:
      for genomes in row:
         bearders = genomes[genomes[:, BEARD] > 0.5]
         if len(bearders) == 0:
            continue
         pos = bearders[:, [X, Y]]
         vecs = pos[None, :, :] - pos[:, None, :]
         dis = np.linalg.norm(vecs, axis=2)
         adj = (dis < params["radius"]) & (dis > 0)
         labels = label_cluster(adj)
         sizes.extend(np.unique(labels, return_counts=True)[1])
   
   if not sizes:
      return 0, np.nan

   return len(sizes), max(sizes) / sum(sizes)

def plot_populations(prey_h, pop_h):
   """
   Plot population for both prey and scavengers for a run.
   """
   fig, ax1 = plt.subplots()
   ax1.plot(prey_h, color='blue', label='Prey population')
   ax1.set_xlabel('Steps')
   ax1.set_ylabel('Prey population')
   ax1.set_ylim(bottom=0)

   ax2 = ax1.twinx()
   ax2.plot(pop_h, color='red', label='Scavenger population')
   ax2.set_ylabel('Scavenger population')
   ax2.set_ylim(bottom=0)

   lines1, labels1 = ax1.get_legend_handles_labels()
   lines2, labels2 = ax2.get_legend_handles_labels()
   ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

   plt.title('Prey and Scavenger Population For Run.')
   plt.show()
   return fig

def animate_efforts(genomes, params, prey_h):
   """
   Generates a live display of histogram depicting effort of gathering for both
   green beards and non-green breard populations. Shows the total population count
   for both scavengers and prey population within the title. Also shows threshold
   lines for gathering effort maximum and minimum.
   """
   fig, ax = plt.subplots()
   bins = np.linspace(0, 1, 21)
   ylim = max(len(g) for g in genomes)

   def update(frame):
      ax.clear()
      ax.set_ylim(0, ylim)
      ax.set_xlim(0, 1)
      g = genomes[frame]
      if len(g) == 0:
         ax.text(0.5, 0.5, 'Population Extinct', transform=ax.transAxes, ha='center')
         ax.set_title(f'Step {frame}: Population now extinct')
         return
      
      beards = g[:,1] > 0.5
      b_eff = g[beards, 0]
      nb_eff = g[~beards, 0]

      if frame > 0:
         prey_text = f'prey population: {prey_h[frame - 1]:.1f}'
      else:
         prey_text = f'prey population: {params["prey_strt"]:.1f}'

      ax.hist(b_eff, bins=bins, alpha=0.6, label='bearders effort')
      ax.hist(nb_eff, bins=bins, alpha=0.6, label='non-bearder effort')
      ax.axvline(params["gthr_min"], linestyle='--', label='Minimum effort for gathering')
      ax.axvline(params["gthr_max"], linestyle='--', label='Maximum effort for gathering')
      ax.legend()
      ax.set_xlabel("Effort (fraction spent gathering)")
      ax.set_ylabel("Scavenger count")
      ax.set_title(f'Step {frame} | scavenger population: {len(g)}, {prey_text}')


   animation = FuncAnimation(fig, update, frames=len(genomes), interval=400, repeat=False)
   return animation 

def animate_grid(gene_h, cell_h, params):
   fig, ax = plt.subplots()
   size = params["cell_size"]

   def update(frame):
      ax.clear()
      ax.set_xlim(0, params["grid_w"] * size)
      ax.set_ylim(0, params["grid_h"] * size)
      ax.set_aspect("equal")
      ax.invert_yaxis()

      for r in range(params["grid_h"]):
         for c in range(params["grid_w"]):
            ax.add_patch(plt.Rectangle((c * size, r * size), size, size, fill=False, edgecolor='k', lw=2))
            dead = frame > 0 and cell_h[(r, c)]["pop"][frame - 1] == 0
            if dead:
               x0, y0 = c * size, r * size
               x1, y1 = x0 + size, y0 + size
               ax.plot([x0, x1], [y0, y1], color="red", lw=4)
               ax.plot([x0, x1], [y1, y0], color="red", lw=4)

      gene_f = gene_h[frame]
      bearders = gene_f[:, BEARD] > 0.5
      edge = np.where(bearders, "green", "none")
      ax.scatter(gene_f[:, X], gene_f[:, Y], c=gene_f[:, EFFORT], cmap="coolwarm", vmin=0, vmax=1,
                 marker="s", s=10, edgecolors=edge, linewidths=1.5)
      ax.set_title(f"Step {frame}")

   return FuncAnimation(fig, update, frames=len(gene_h), interval=400, repeat=False)

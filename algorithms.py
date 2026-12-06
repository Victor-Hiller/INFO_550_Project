'''
Contains genetic algorithm code for the scavenger agent.

Population:
Scavenger agents make up a population that collects waste from prey to survive
and reproduce and defends the prey from predators. Prey follows a logistic growth,
that is subtracted by predation which defense is able to reduce.

Effort:
Scavengers can either all start with a fixed effort or a randomized starting 
effort. Effort determines the fraction of their energy spent towards gathering
while the remainder goes towards defense (1 - effort = defense).

Genome:
Each scavenger has two genes, one for effort (continuous number between 0 and 1)
and one for having green-beard (0 no beard 1 has beard).

Genetic operators:
  - Selection: Agent selection is done through both survival and breeding. Surviving
    occurs when a scavenger has at least one (rounded) food at the end of a step. 
    Breeding occurs when a scavenger is deemed a parent by having two or more (rounded)
    food by the end of the step. Each food beyond the first food adds more to the number
    offspring for the entire population.
  - Crossover: Uses intermediate crossover, where information from each parent is
    combined into an offspring by being average.
  - Mutation: Mutation is done by adding Gaussian noise that is added to the offspring's 
    effort and clipped to [0,1].


Green-beard:
A subpopulation of the scavengers that has the green-beard gene. In this population
green-beards have a trait of sharing with each other. This means that once they have 
gathered, a fraction of it is split into a communal pool that is equally shared across
all green-beards. This genetic trait is inherited from a single parent and has the 
probability to be flipped.
'''
import numpy as np

# Column positions in each cell's genome array
EFFORT, BEARD, X, Y = 0, 1, 2, 3

GA_PARAMS = {
  # Scavenger parameters
  "scav_strt": 20,      # starting population of scavengers
  "scav_eff": 0.75,     # effort amount for population when fixed
  "mut_sd": 0.03,       # gaussian noise added to offspring's effort
  "rand_eff": True,     # switch for randomizing effort at start, random is uniform in [0,1]
  "radius": 2.0,        # radius a scavenger can "sense" around itself within the grid
  "repro": "sexual",    # changes how reproduction functions, either sexual or asexual
  # Green-beard
  "gb_switch": False,   # switch for toggling on and off green-beard population
  "gb_strt": 0.2,       # fraction of starting population that has green-beard
  "gb_flip": 0.01,      # probability of flipping beard gene in both directions
}

SELECTION_PARAMS = {
  "alloc": "proportional",    # "tiered" (tiers of food allocation) or "proportional" (individual proportional selection)
  "n_groups": 3,              # number of competing populations in group selection
  "grp_mut_frac": 0.2,        # fraction of each group's scavengers that are mutated
  "eval_steps": 10,           # steps each group runs before evaluation for next generation
  "gens": 50,                 # rounds of group selection
  "survival": "food",         # changes how death is survival within generations, food or cull
  "cull_frac": 0.0,           # fraction of population removed each step    
  "local_mating": False,      # toggle for only mating within cell
}

def create_fixed_effort(n, effort):
  """Returns array of n effort values."""
  return np.full(n, effort)
 
def create_random_efforts(n):
  """Returns array of n uniform random effort values."""
  return np.random.uniform(0, 1, size=n)

def create_population(params, n=None):
  """
  Generates scavenger population for start of run. 
  When rand_eff=True, scavengers have a uniform random effort at start,
  however, when rand_eff=False all scavengers start with a fixed effort.
  When gb_switch=True, this allows for the start to contain a subpopulation
  of green-beard scavengers, when gb_switch=False, there are no green-beards
  at the start.
  This returns an array with the shape of (n, 2), column 0 contains 
  effort (float in [0,1]) and column 1 contains beard (0.0 or 1.0).
  """
  if n is None:
    n = params["scav_strt"]

  if params["rand_eff"]:
    efforts = create_random_efforts(n)
  else:
    efforts = create_fixed_effort(n, params["scav_eff"])

  if params["gb_switch"]:
    beards = (np.random.random(n) < params["gb_strt"]).astype(float)
  else:
    beards = np.zeros(n)

  genomes = np.column_stack([efforts, beards])
  return genomes

def mutate_group(genomes, params):
  """
  Returns a single mutated copy of parent group, parent is unchanged.
  Takes n_mut scavengers (where n_mut = round(population * grp_mut_frac)) of
  the parent group and adds a random Gaussian draw with a standard deviation
  equal to mut_sd for noise. For selection, takes a random choice from the
  population n_mut times without replacement. If gb_switch=True, column 1 has
  a chance to flip either 0 or 1 for beard equal to gb_flip only for mutated
  scavengers. Returns a final copy of parent group with mutated scavengers.
  """
  new = genomes.copy()
  n = len(new)
  n_mut = int(np.round(params["grp_mut_frac"] * n))

  idx = np.random.choice(n, size=n_mut, replace=False)
  noise = np.random.normal(0, params["mut_sd"], size=n_mut)
  new[idx, 0] = np.clip((new[idx,0] + noise), 0, 1)

  if params["gb_switch"] and params["gb_flip"] > 0:
    flips = np.random.random(n_mut) < params["gb_flip"]
    new[idx, 1] = np.where(flips, 1 - new[idx,1], new[idx,1])

  return new

def pair_parents_global(genomes, offsprings):
  """
  Runs random choice selection globally for parent pairing in sexual
  reproduction. Each scavenger with earned offspring appear as parent A 
  once per child; parent B is random from other scavengers that are eligible
  anywhere in the population.
  Returns idx_a and idx_b same length (empty if no pairs).
  """
  parent_ids = np.where(offsprings > 0)[0]
  n_parents = len(parent_ids)
  n_offspring = offsprings.sum()

  if n_parents < 2:
    return np.array([], dtype=int), np.array([], dtype=int)

  idx_a = np.repeat(np.arange(len(genomes)), offsprings)
  place_a = np.searchsorted(parent_ids, idx_a)
  offsets = np.random.randint(1, n_parents, size=n_offspring)
  idx_b = parent_ids[(place_a + offsets) % n_parents]
  return idx_a, idx_b

def pair_parents_local(genomes, offsprings, params):
  """
  Every scavenger is put into parent index A once child is earned;
  parent index B is a random eligible neighbor of parent A (never A itself). 
  Children whose parent A has no neighbor are dropped.
  Returns int arrays idx_a, idx_b same length (empty if no pairs).
  """
  parent_ids = np.where(offsprings > 0)[0]
  n_parents = len(parent_ids)
  n_offspring = offsprings.sum()

  if n_parents < 2:
    return np.array([], dtype=int), np.array([], dtype=int)

  pos = genomes[parent_ids][:, [X, Y]]
  vecs = pos[None, :, :] - pos[:, None, :]
  dis = np.linalg.norm(vecs, axis=2)
  near = (dis < params["radius"]) & (dis > 0)

  parent_idx = np.repeat(np.arange(len(genomes)), offsprings)
  place_a = np.searchsorted(parent_ids, parent_idx)

  neighbors = near[place_a]
  scores = np.random.random((n_offspring, n_parents))
  allowed = np.where(neighbors, scores, -1)
  chosen = np.argmax(allowed, axis=1)
  has_nb = neighbors.any(axis=1)
  idx_a, chosen = parent_idx[has_nb], chosen[has_nb]

  idx_b = parent_ids[chosen]
  return idx_a, idx_b

def create_children_sexual(genomes, offsprings, params):
  """
  Determines parent pairs by either pair_parents_local, if local_mating = True,
  or pair_parents_global. Both can result in fewer than offsprings.sum() or none.
  Using the average of the parent's efforts to make the child's effort with added 
  Gaussian noise as mutation, clipping too. Beard gene is received from parent A 
  with the possibility of the beard flipping.
  Returns (n, width) array of new children genomes.
  """
  width = genomes.shape[1]

  if params["local_mating"]:
    idx_a, idx_b = pair_parents_local(genomes, offsprings, params)
  else:
    idx_a, idx_b = pair_parents_global(genomes, offsprings)

  n_offspring = len(idx_a)

  child_effort = (genomes[idx_a, EFFORT] + genomes[idx_b, EFFORT]) / 2
  child_effort = child_effort + np.random.normal(0, params["mut_sd"], n_offspring)
  child_effort = np.clip(child_effort, 0, 1)
  child_gb = genomes[idx_a, BEARD]

  if params["gb_switch"] and params["gb_flip"] > 0:
    flips = np.random.random(n_offspring) < params["gb_flip"]
    child_gb = np.where(flips, 1 - child_gb, child_gb)

  cols = [child_effort, child_gb]

  if width > 2:
    pos_noise = np.random.normal(0, params["spawn_sd"], size=(n_offspring, 2))
    child_pos = genomes[idx_a][:, [X, Y]] + pos_noise
    child_pos = np.clip(child_pos, 0, params["cell_size"])
    cols.append(child_pos[:, 0])
    cols.append(child_pos[:, 1])

  return np.column_stack(cols)

def create_children_asexual(genomes, offsprings, params):
  """
  Makes each child a mutated copy of a single parent; parents with n offspring
  generate n children.
  Returns an array shape (n_offspring, width).
  """
  width = genomes.shape[1]
  par_idx = np.repeat(np.arange(len(genomes)), offsprings)
  n_offspring = offsprings.sum()

  child_effort = genomes[par_idx, EFFORT] + np.random.normal(0, params["mut_sd"], n_offspring)
  child_effort = np.clip(child_effort, 0, 1)
  child_gb = genomes[par_idx, BEARD]

  if params["gb_switch"] and params["gb_flip"] > 0:
    flips = np.random.random(n_offspring) < params["gb_flip"]
    child_gb = np.where(flips, 1 - child_gb, child_gb)

  cols = [child_effort, child_gb]

  if width > 2:
    pos_noise = np.random.normal(0, params["spawn_sd"], size=(n_offspring, 2))
    child_pos = genomes[par_idx][:, [X, Y]] + pos_noise
    child_pos = np.clip(child_pos, 0, params["cell_size"])
    cols.append(child_pos[:, 0])
    cols.append(child_pos[:, 1])

  return np.column_stack(cols)

def survive_food(genomes, food):
  """
  Scavengers are able to survive when its rounded food is greater than or equal
  to 1. If under, scavenger dies and is removed during next_gen.
  Returns array of surviving genomes shape (k, width).
  """
  whole = np.round(food)
  survivors = whole >= 1

  return genomes[survivors]

def survive_cull(genomes, params):
  """
  Survival is done at random, where a random portion of the population equal to
  cull_frac is removed during next_gen.
  Returns array of surviving genomes shape (k, width).
  """
  n_cull = int(np.round(params["cull_frac"] * len(genomes)))
  if n_cull == 0:
    return genomes

  culled = np.random.choice(len(genomes), size=n_cull, replace= False)

  return np.delete(genomes, culled, axis=0)

def next_gen(genomes, food, params):
  """
  Produces the next generation of scavengers after a step. Children are built
  first from the full population so scavengers that are about to die can still
  reproduce. Scavengers with two or more (rounded) food earn (rounded food - 1)
  children each. The parameter repro picks how children are made ("sexual": 
  averaged parent efforts, "asexual": mutated copy of one parent). Survivors are
  then chosen from the full population by parameter survival ("food": survive with
  at least one rounded food, "cull": a random cull_frac of the population dies
  regardless of food). Children are never culled.
  Returns survivors and children concatenated into one genome array.
  """
  width = genomes.shape[1]
  whole = np.round(food)
  offsprings = np.maximum(0, whole - 1).astype(int)

  if offsprings.sum() > 0:
    if params["repro"] == "sexual":
      children = create_children_sexual(genomes, offsprings, params)
    elif params["repro"] == "asexual":
      children = create_children_asexual(genomes, offsprings, params)
    else:
      raise ValueError(f"Unknown reproduction: {params['repro']}")
  else:
    children = np.empty((0, width))

  if params["survival"] == "food":
    survivors = survive_food(genomes, food)
  elif params["survival"] == "cull":
    survivors = survive_cull(genomes, params)
  else:
    raise ValueError(f"Unknown survival: {params['survival']}")

  return np.concatenate([survivors, children])

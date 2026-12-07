'''
This file will contain the code needed to run a demonstration of your project. 

For the progress report, it should contain code that shows a brief demonstration of random agents attempting to solve each problem. 

For the final report, it should contain code that shows a brief demonstration of each algorithm attempting to solve each problem. 

In both cases, to make sure we can grade these all in time, please ensure that each demonstration is just long enough to show some
meaningful behavior. If your problem is chess playing, for example, you might show 5 moves from each player, where one player uses one 
algorithm and one player uses another. If your problem is snake, you might show game long enough for the player to eat two apples or die
(whichever comes first).

Scenarios:
1) No green-beard population
2) Green-beard population but no survival
3) Green-beard population with survival
'''
import problems as prb
import algorithms as alg
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Column positions in each cell's genome array
EFFORT, BEARD, X, Y = 0, 1, 2, 3

SCENARIOS = [
    {"label": "Scene 1", "overrides": {"gb_switch": False}, "seed": 0},
    {"label": "Scene 2", "overrides": {"gb_strt": 0.5, "gb_shr": 0.75}, "seed": 5},
    {"label": "Scene 3", "overrides": {"gb_strt": 0.8, "gb_shr": 1.0}, "seed": 16}
]

# Steps taken within a run, global
STEPS = 40

def run_scenario(scenario):
    """
    Runs one of the scenarios through run_env() to produce a scavenger run. Expects
    a scenario to have entries "overrides" and "seed" to run properly.
    Returns results from the run and parameters used.
    """
    params = {**prb.TOTAL_PARAMS}
    params.update(scenario["overrides"])
    prey_h, pop_h, _, extra = prb.run_env(params, scenario["seed"], STEPS, record=True)
    
    return params, prey_h, pop_h, extra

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
                   marker="s", s=30, edgecolors=edge, linewidths=1.5)
        ax.set_title(f"Step {frame}")

    return FuncAnimation(fig, update, frames=len(gene_h), interval=400, repeat=False)
                    
def main():
    """
    Runs entire demo where it shows three scenarios of genetic algorithm populations.
        1) No green-beards, population goes extinct early on.
        2) Partial green-beard, where some of population are green-beards with some 
           sharing, survives a little longer but goes extinct.
        3) Green-beard, where most of the population are green-beards with high 
           sharing, population never extincts but plateaus. 
    Generates a histogram animation showing the effort levels for gathering and 
    population count. Then lastly, a plot of the population of prey and scavengers
    over the entire run per step.
    """
    print("Runs three separate scenarios for genetic algorithm environment."
          "\n Scenario 1) No green-beard population."
          "\n Scenario 2) Partial green-beard population."
          "\n Scenario 3) Green-beard population, survival.")

    for  scenario in SCENARIOS:
        print(scenario["label"])
        params, prey_h, pop_h, extra = run_scenario(scenario)
        anim = prb.animate_efforts(extra["genomes"], params, prey_h)
        plt.show()
        prb.plot_populations(prey_h, pop_h)

if __name__ == "__main__":
    main()
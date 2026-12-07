'''
Runs a demo environment run of the genetic algorithm, producing run visuals
and statistics. Main function loop of scenarios that modifies the parameters
of the genetic algorithm.
Scenarios:
1) No green-beard population, individual selection.
2) High functional green-beard population with individual selection.
3) High functional green-beard population with group selection.
'''
import problems as prb
import matplotlib.pyplot as plt

# Steps taken within a run, global
STEPS = 40

SCENARIOS = [
    {"label": "Scene 1", "overrides": {"gb_switch": False}, "seed": 0, "selection": "individual"},
    {"label": "Scene 2", "overrides": {"gb_switch": True, "gb_strt": 0.8, "gb_shr": 1.0},
     "seed": 16, "selection": "individual"},
    {"label": "Scene 3", "overrides": {"gb_switch": True, "gb_strt": 0.8, "gb_shr": 1.0, "gens": STEPS},
     "seed": 16, "selection": "group"}
]

def run_individual_scenario(scenario):
    """
    Runs one individual-selection scenario with run_env(). 
    Returns params used and run histories.
    """
    params = {**prb.TOTAL_PARAMS}
    params.update(scenario["overrides"])
    cell_h, global_h, gene_h = prb.run_env(params, scenario["seed"], STEPS, record=True)
    return params, cell_h, global_h, gene_h

def run_group_scenario(scenario):
    """
    Runs one group-selection scene with run_group_env().
    Returns params and run histories.
    """
    params = {**prb.TOTAL_PARAMS}
    params.update(scenario["overrides"])
    cell_h, global_h, col_h, gene_h = prb.run_group_env(params, scenario["seed"], record=True)
    return params, cell_h, global_h, col_h, gene_h

def show_run(params, cell_h, global_h, gene_h):
    """
    Produces grid animation, effort histogram animation, and population plot.
    """
    anim_grid = prb.animate_grid(gene_h, cell_h, params)
    plt.show()

    anim_eff = prb.animate_efforts(gene_h, params, global_h["prey"])
    plt.show()

    prb.plot_populations(global_h["prey"], global_h["pop"])
              
def main():
    """ 
    Runs entire demo where different scenarios can change how the genetic
    algorithm functions. Produces animations and figures along with statistic
    summaries for the scenario run.
    """ 
    for scenario in SCENARIOS:
        print(scenario["label"])

        if scenario["selection"] == "individual":
            params, cell_h, global_h, gene_h = run_individual_scenario(scenario)
        elif scenario["selection"] == "group":
            params, cell_h, global_h, _, gene_h = run_group_scenario(scenario)
        else:
            raise ValueError(f"Unknown selection method: {scenario['selection']}")
        
        show_run(params, cell_h, global_h, gene_h)

if __name__ == "__main__":
    main()
# Agent-based model of the potion task with an idealised AI agent.
#
# Base model: Moser & Smaldino (2023), public code (CC0). The three network-specific
# model files of the original thesis code (random, caveman, ring) are merged here into
# one model; the network type is selected by the `network_type` argument.
#
# Differences from the thesis version:
#   * The AI recommendation is always correct (accuracy = 100%). The "fixed trajectory"
#     and the three accuracy tiers were removed.
#   * For random graphs, a graph is redrawn until it is connected.
#   * The model records the first step at which each potion appeared, and the potions
#     held by every agent at the end of the run.
#   * The network is static and items always diffuse to all neighbours, so the
#     `change_link` and `prob_diff` parameters of the original code were removed.
#   * Inventories are dictionaries instead of numpy string arrays (same behaviour,
#     faster). Mesa's DataCollector and NetworkGrid are not used.
#
# Run the model through scripts/BatchRunner.py.

import random

import networkx as nx
import numpy as np
from mesa import Agent, Model
from mesa.time import RandomActivation

# Ingredients needed for each potion. Names such as 'a1' are basic ingredients;
# names such as '1a' are potions (level 1-4, trajectory a or b).
RECIPES = {
    '1a': ['a1', 'a2', 'a3'],
    '1b': ['b1', 'b2', 'b3'],
    '2a': ['1a', 'a1', 'b2'],
    '2b': ['1b', 'a2', 'a3'],
    '3a': ['2a', 'b2', 'a3'],
    '3b': ['2b', 'b1', 'a2'],
    '4a': ['3a', '3b', '2a'],
    '4b': ['3b', '3a', '2b'],
}
# Every recipe uses a different set of three ingredients, so a set identifies a recipe.
RECIPE_BY_SET = {frozenset(ingredients): potion for potion, ingredients in RECIPES.items()}

LEVEL_OF = {'1a': 1, '1b': 1, '2a': 2, '2b': 2, '3a': 3, '3b': 3, '4a': 4, '4b': 4}
TRACK_OF = {'1a': 'a', '1b': 'b', '2a': 'a', '2b': 'b', '3a': 'a', '3b': 'b', '4a': 'a', '4b': 'b'}
POTIONS = list(RECIPES.keys())
POTIONS_OF_TRACK = {'a': ['1a', '2a', '3a', '4a'], 'b': ['1b', '2b', '3b', '4b']}

# Trading weights: an item with a larger weight is more likely to be put into a trade.
BASE_WEIGHTS = {'a1': 6, 'a2': 8, 'a3': 10, 'b1': 6, 'b2': 8, 'b3': 10}
POTION_WEIGHT = {1: 48, 2: 109, 3: 188, 4: 358}

# Bit order of the per-agent holdings code written at the end of a run.
# Bit i is 1 if the agent holds HOLDING_ORDER[i]. Each agent is written as two hex digits.
HOLDING_ORDER = ['1a', '2a', '3a', '4a', '1b', '2b', '3b', '4b']

MAX_GRAPH_ATTEMPTS = 100000


def build_graph(network_type, num_agents, prob_edge, cliques, clique_size, rng):
    """Return (graph, number of rejected graphs). Only random graphs can be rejected."""
    if network_type == 'ring':
        return nx.cycle_graph(num_agents), 0
    if network_type == 'caveman':
        return nx.connected_caveman_graph(cliques, clique_size), 0
    if network_type == 'random':
        # Draw Erdos-Renyi graphs until a connected one is obtained.
        for rejected in range(MAX_GRAPH_ATTEMPTS):
            graph = nx.gnp_random_graph(num_agents, prob_edge, seed=rng.randrange(2 ** 31))
            if nx.is_connected(graph):
                return graph, rejected
        raise RuntimeError(f'No connected graph found for p={prob_edge}')
    raise ValueError(f'Unknown network type: {network_type}')


def weighted_pick(inventory, size):
    """Pick `size` distinct items from an inventory, with probability proportional to weight."""
    names = list(inventory.keys())
    weights = np.array(list(inventory.values()), dtype=float)
    return np.random.choice(names, size=size, replace=False, p=weights / weights.sum()).tolist()


class NetworkModel(Model):
    def __init__(self, network_type='random', num_agents=25, prob_edge=1.0,
                 cliques=5, clique_size=5, q=0.0, policy='A', max_steps=1000, seed=None):
        super().__init__()
        # Seed every random number generator used in the model, so that a run can be repeated.
        # The four generators (Python's global one, NumPy's global one, the graph generator
        # and Mesa's scheduler) must get different seeds. Identical seeds would make their
        # random streams correlated. SeedSequence derives four independent seeds from `seed`
        # (from operating-system entropy if `seed` is None).
        streams = np.random.SeedSequence(seed).generate_state(4)
        random.seed(int(streams[0]))
        np.random.seed(int(streams[1]))
        graph_rng = random.Random(int(streams[2]))
        self.reset_randomizer(int(streams[3]))

        self.network_type = network_type
        self.q = q                  # probability that an agent consults the AI in one action
        self.policy = policy        # 'A' (individual-based) or 'B' (population-based)
        self.max_steps = max_steps
        self.seed = seed
        self.prob_edge = prob_edge if network_type == 'random' else None
        self.cliques = cliques if network_type == 'caveman' else None
        self.clique_size = clique_size if network_type == 'caveman' else None

        self.graph, self.graph_rejections = build_graph(
            network_type, num_agents, prob_edge, cliques, clique_size, graph_rng)
        self.num_agents = self.graph.number_of_nodes()

        self.crossover = 0
        self.stage = 0
        # Step at which each potion was first made by any agent (None if never made).
        self.first_step = {potion: None for potion in POTIONS}

        self.schedule = RandomActivation(self)
        for node in sorted(self.graph.nodes()):
            self.schedule.add(Traders(node, self))
        agents = {agent.unique_id: agent for agent in self.schedule.agents}
        for node in self.graph.nodes():
            agents[node].neighbors = [agents[other] for other in self.graph.neighbors(node)]

        self.running = True

    def step(self):
        self.stage += 1
        self.schedule.step()
        # The step in which crossover appears is completed, then the run ends.
        if self.crossover == 1 or self.stage >= self.max_steps:
            self.running = False

    def holdings_code(self):
        """Potions held by each agent at the end of the run, as one hex string.

        Agents are ordered by id. Each agent is two hex digits (one byte); bit i of the
        byte is 1 if the agent holds HOLDING_ORDER[i].
        """
        code = ''
        for agent in sorted(self.schedule.agents, key=lambda a: a.unique_id):
            byte = sum(1 << i for i, potion in enumerate(HOLDING_ORDER) if potion in agent.inventory)
            code += f'{byte:02x}'
        return code

    def results(self):
        """Run-level outcomes to be written to the output file."""
        out = {
            'Step': self.stage,
            'Crossover': self.crossover,
            'GraphRejections': self.graph_rejections,
            'Holdings': self.holdings_code(),
        }
        for level in (1, 2, 3, 4):
            steps = [self.first_step[p] for p in POTIONS if LEVEL_OF[p] == level
                     and self.first_step[p] is not None]
            out[f'StepLevel{level}'] = min(steps) if steps else None
        for potion in POTIONS:
            out[f'First_{potion}'] = self.first_step[potion]
        return out


class Traders(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        # item -> trading weight. Items are never lost.
        self.inventory = dict(BASE_WEIGHTS)
        self.neighbors = []
        self.partner = None

    # ----- Making and sharing potions -----

    def craft(self, potion):
        """Add a newly made potion to this agent and record when it first appeared."""
        if potion not in self.inventory:
            self.inventory[potion] = POTION_WEIGHT[LEVEL_OF[potion]]
        if self.model.first_step[potion] is None:
            self.model.first_step[potion] = self.model.stage
        if LEVEL_OF[potion] == 4:
            self.model.crossover = 1

    @staticmethod
    def give(potion, receivers):
        for agent in receivers:
            if potion not in agent.inventory:
                agent.inventory[potion] = POTION_WEIGHT[LEVEL_OF[potion]]

    # ----- Social learning (original model) -----

    def pick_partner(self):
        self.partner = random.choice(self.neighbors)

    def trade(self):
        """Put 1 or 2 own items and the partner's remaining items on the table (3 in total)."""
        n_own = random.randint(1, 2)
        own_items = weighted_pick(self.inventory, n_own)
        partner_items = weighted_pick(self.partner.inventory, 3 - n_own)
        return own_items + partner_items

    def combine(self, items):
        """Try to make a potion from three items.

        A new potion is given to the partner and to the neighbours of both agents.
        A potion the agent already holds is shared in the same way when it is made again.
        """
        potion = RECIPE_BY_SET.get(frozenset(items))
        if potion is None:
            return
        self.craft(potion)
        self.give(potion, [self.partner])
        self.give(potion, self.neighbors)
        self.give(potion, self.partner.neighbors)

    # ----- AI (new in this study) -----

    def own_max_level(self, track):
        levels = [LEVEL_OF[p] for p in self.inventory if p in LEVEL_OF and TRACK_OF[p] == track]
        return max(levels) if levels else 0

    def recommend_individual(self):
        """Policy A: next level of the trajectory in which this agent is more advanced."""
        level_a = self.own_max_level('a')
        level_b = self.own_max_level('b')
        if level_a == level_b:
            track, level = random.choice(['a', 'b']), level_a
        elif level_a > level_b:
            track, level = 'a', level_a
        else:
            track, level = 'b', level_b
        return f'{min(level + 1, 4)}{track}'

    def recommend_population(self):
        """Policy B: next level of the trajectory held by more agents in the population.

        An agent holds a trajectory if it has at least one potion of it (any level).
        The level recommended is one above this agent's own level in that trajectory.
        """
        holders = {
            track: sum(any(p in agent.inventory for p in POTIONS_OF_TRACK[track])
                       for agent in self.model.schedule.agents)
            for track in ('a', 'b')
        }
        if holders['a'] == holders['b']:
            track = random.choice(['a', 'b'])
        else:
            track = 'a' if holders['a'] > holders['b'] else 'b'
        return f'{min(self.own_max_level(track) + 1, 4)}{track}'

    def use_ai(self):
        """Follow the AI's recommendation (always correct) using only the agent's own items.

        The agent makes the recommended potion if it already holds all three ingredients.
        Otherwise the action is wasted. The new potion is given only to the agent's
        neighbours; no trading partner is involved.
        """
        if self.model.policy == 'B':
            potion = self.recommend_population()
        else:
            potion = self.recommend_individual()
        if potion in self.inventory:
            return
        if not all(item in self.inventory for item in RECIPES[potion]):
            return
        self.craft(potion)
        self.give(potion, self.neighbors)

    def step(self):
        if not self.neighbors:
            return
        # With probability q the agent consults the AI instead of trading with a neighbour.
        if random.random() < self.model.q:
            self.use_ai()
        else:
            self.pick_partner()
            self.combine(self.trade())

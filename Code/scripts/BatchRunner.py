# Run the potion-task simulations for every condition in a YAML file and save one row per run.
#
# Based on the batch runner of the thesis code (itself adapted from Moser & Smaldino, 2023),
# rewritten for the merged model in Code/Model.py.
#
# Usage (from Code/scripts):
#   python BatchRunner.py --config ../configs/config_main.yaml
# The CSV is saved in the directory given in the config (default: Code/Results/).

import argparse
import itertools
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from fractions import Fraction

import pandas as pd
import yaml

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

CHUNK_SIZE = 2000   # runs written to the CSV at a time, so partial results survive a crash


def to_float(value):
    """Accept numbers or fraction strings such as '1/6' (exact until converted)."""
    return float(Fraction(str(value)))


def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def expand_networks(config):
    """List the network settings (one dict per network condition) from the config."""
    num_agents = config['num_agents']
    networks = []
    for entry in config['networks']:
        kind = entry['type']
        if kind == 'ring':
            networks.append(dict(network_type='ring', num_agents=num_agents))
        elif kind == 'caveman':
            cliques, size = entry['cliques'], entry['clique_size']
            if cliques * size != num_agents:
                raise ValueError(f'caveman {cliques} x {size} != num_agents {num_agents}')
            networks.append(dict(network_type='caveman', num_agents=num_agents,
                                 cliques=cliques, clique_size=size))
        elif kind == 'random':
            for p in entry['prob_edge']:
                networks.append(dict(network_type='random', num_agents=num_agents,
                                     prob_edge=to_float(p)))
        else:
            raise ValueError(f'Unknown network type: {kind}')
    return networks


def generate_tasks(config):
    """One task per run. Each run gets its own seed (base_seed + task index)."""
    exp = config['experiment']
    tasks = []
    index = 0
    for network, policy, q in itertools.product(
            expand_networks(config), config['policy'], config['q']):
        for run in range(exp['iterations']):
            params = dict(network, policy=policy, q=to_float(q),
                          max_steps=exp['max_steps'], seed=exp['base_seed'] + index)
            tasks.append((params, run))
            index += 1
    return tasks


def run_single(task):
    """Run one simulation and return one result row."""
    from Model import NetworkModel
    params, run = task
    model = NetworkModel(**params)
    model.run_model()
    row = {
        'Run': run,
        'network_type': params['network_type'],
        'NumAgents': model.num_agents,
        'ProbEdge': model.prob_edge,
        'CliqueNum': model.cliques,
        'CliqueSize': model.clique_size,
        'Q': params['q'],
        'Policy': params['policy'],
        'Seed': params['seed'],
    }
    row.update(model.results())
    return row


def output_path(config):
    out = config.get('output', {})
    directory = out.get('directory', '../Results')
    filename = out.get('filename')
    if filename is None:
        name = config['experiment'].get('name', 'simulation')
        filename = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return os.path.join(directory, filename)


def main():
    parser = argparse.ArgumentParser(description='Run potion-task batch simulations')
    parser.add_argument('--config', required=True, help='Path to the YAML config file')
    parser.add_argument('--workers', type=int, default=None, help='Number of worker processes')
    args = parser.parse_args()

    config = load_config(args.config)
    exp = config['experiment']
    tasks = generate_tasks(config)
    print(f'Config: {args.config}')
    print(f'Network conditions: {len(expand_networks(config))}, '
          f'policies: {config["policy"]}, q: {config["q"]}, iterations: {exp["iterations"]}')
    print(f'Total runs: {len(tasks)}')

    path = output_path(config)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    parallel = exp.get('parallel', True)
    workers = args.workers or exp.get('num_workers') or max(1, multiprocessing.cpu_count() - 1)
    start = time.time()
    first_chunk = True
    progress = tqdm(total=len(tasks), desc='Runs') if tqdm else None

    executor = ProcessPoolExecutor(max_workers=workers) if parallel else None
    try:
        for i in range(0, len(tasks), CHUNK_SIZE):
            chunk = tasks[i:i + CHUNK_SIZE]
            if executor is not None:
                rows = list(executor.map(run_single, chunk, chunksize=20))
            else:
                rows = [run_single(t) for t in chunk]
            pd.DataFrame(rows).to_csv(path, mode='w' if first_chunk else 'a',
                                      header=first_chunk, index=False)
            first_chunk = False
            if progress:
                progress.update(len(chunk))
            else:
                print(f'{min(i + CHUNK_SIZE, len(tasks))}/{len(tasks)} runs done')
    finally:
        if executor is not None:
            executor.shutdown()
        if progress:
            progress.close()

    print(f'Finished in {time.time() - start:.1f} s')
    print(f'Results saved to: {path}')


if __name__ == '__main__':
    main()

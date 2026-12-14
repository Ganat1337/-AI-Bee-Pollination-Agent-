"""Compare search, learning, and optimization strategies on identical gardens.

The pairwise route matrices are prepared once per map. Strategy execution time
excludes this shared preprocessing; the additional total-time metric includes
it, making both measurements explicit and reproducible.
"""

import os
import time

import pandas as pd

from environment.garden import BeeGarden
from search.astar import build_distance_matrix
from search.ucs import build_distance_matrix_ucs
from optimization import hill_climbing_strategy, genetic_algorithm_strategy
from learning.q_learning import q_learning_strategy
from evaluation.search_based import search_based_strategy
from evaluation.metrics import compute_metrics, check_result


def compare_strategies(seeds=(0, 1, 2), size=15, n_flowers=10, save_csv=True):
    rows = []
    results = {}

    for seed in seeds:
        env = BeeGarden(size, size, n_flowers=n_flowers, seed=seed)

        started = time.perf_counter()
        astar_matrix = build_distance_matrix(env)
        astar_preprocessing = time.perf_counter() - started

        started = time.perf_counter()
        ucs_matrix = build_distance_matrix_ucs(env)
        ucs_preprocessing = time.perf_counter() - started

        # Each search algorithm is evaluated using paths produced by that algorithm.
        strategies = [
            ("Search-Based", "A* + Nearest Flower", search_based_strategy,
             astar_matrix, astar_preprocessing),
            ("Search-Based", "UCS + Nearest Flower", search_based_strategy,
             ucs_matrix, ucs_preprocessing),
            ("Optimized", "Hill Climbing", hill_climbing_strategy,
             astar_matrix, astar_preprocessing),
            ("Optimized", "Genetic Algorithm", genetic_algorithm_strategy,
             astar_matrix, astar_preprocessing),
            ("Learning-Based", "Q-Learning", q_learning_strategy,
             astar_matrix, astar_preprocessing),
        ]

        for kind, name, strategy, matrix, preprocessing_seconds in strategies:
            result = strategy(env, matrix=matrix)
            result["preprocessing_seconds"] = preprocessing_seconds

            problems = check_result(env, result)
            if problems:
                print(f"WARNING (seed {seed}, {name}):", "; ".join(problems))

            row = {"Seed": seed, "Type": kind, "Strategy": name}
            row.update(compute_metrics(result))
            rows.append(row)
            results[(seed, name)] = result

    per_map = pd.DataFrame(rows)

    summary = per_map.groupby(["Type", "Strategy"], sort=False).agg({
        "Total Nectar Collected": "mean",
        "Travel Distance": "mean",
        "Energy Consumption": "mean",
        "Successful Hive Returns": "sum",
        "Execution Time (s)": "mean",
        "Preprocessing Time (s)": "mean",
        "Total Execution Time (s)": "mean",
        "Seed": "count",
    }).rename(columns={"Seed": "Runs"}).round(4).reset_index()

    if save_csv:
        os.makedirs("results", exist_ok=True)
        per_map.to_csv("results/comparison_per_map.csv", index=False)
        summary.to_csv("results/comparison_summary.csv", index=False)

    return per_map, summary, results

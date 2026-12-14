"""Uniform Cost Search and UCS-based distance-matrix construction."""

import heapq


def uniform_cost_search(env, start, goal):
    """Return the least-cost path from start to goal using UCS.

    Garden moves currently all cost 1. Keeping the accumulated path cost in
    the priority queue also makes this implementation ready for weighted moves.
    """
    frontier = [(0, start, [start])]
    best_cost = {start: 0}

    while frontier:
        cost, current, path = heapq.heappop(frontier)
        if cost != best_cost.get(current):
            continue
        if current == goal:
            return path, cost

        for neighbor in env.get_neighbors(current):
            new_cost = cost + 1
            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                heapq.heappush(frontier, (new_cost, neighbor, path + [neighbor]))

    return None, float("inf")


def build_distance_matrix_ucs(env):
    """Build pairwise paths/costs between the hive and every flower using UCS."""
    locations = [env.hive] + list(env.flowers.keys())
    matrix = {}
    for start in locations:
        for goal in locations:
            if start == goal:
                matrix[(start, goal)] = ([start], 0)
            else:
                matrix[(start, goal)] = uniform_cost_search(env, start, goal)
    return matrix


if __name__ == "__main__":
    from environment.garden import BeeGarden

    env = BeeGarden()
    path, cost = uniform_cost_search(env, env.hive, (7, 7))
    print("UCS Path:", path)
    print("UCS Cost:", cost)

"""
Part 1: Algorithmic Solution using Greedy + Local Search.

This module implements a heuristic algorithm for the supply chain optimization problem.
The algorithm consists of two phases:

1. Greedy Construction Phase:
   - Select inventory locations greedily based on coverage and cost
   - Assign flows from ports to inventories and from inventories to stores
   
2. Local Search Improvement Phase:
   - Swap: Replace one open inventory with a closed one
   - Add/Remove: Add or remove an inventory location
   - Reallocate: Reassign flows to reduce cost

The algorithm respects all constraints:
- Minimum/maximum number of inventories
- Minimum distance between inventories
- Minimum distance from ports to inventories
- Inventory capacity limits
"""

import numpy as np
from typing import List, Tuple, Set, Dict, Optional
from dataclasses import dataclass
import random
import time

from data_structures import ProblemInstance, Solution
from graph_model import SupplyChainGraph


@dataclass
class AlgorithmConfig:
    """Configuration for the heuristic algorithm."""
    max_iterations: int = 1000
    max_no_improve: int = 100
    random_seed: Optional[int] = 42
    verbose: bool = True


class GreedyLocalSearch:
    """
    Greedy + Local Search algorithm for supply chain optimization.
    """

    def __init__(self, problem: ProblemInstance, config: AlgorithmConfig = None):
        self.problem = problem
        self.config = config or AlgorithmConfig()
        
        if self.config.random_seed is not None:
            random.seed(self.config.random_seed)
            np.random.seed(self.config.random_seed)

        # Build graph and compute distances
        self.graph = SupplyChainGraph(problem)
        self._precompute_distances()

    def _precompute_distances(self):
        """Precompute all distance matrices."""
        if self.config.verbose:
            print("Precomputing distance matrices...")
            start = time.time()

        # Weighted distances (for cost calculation)
        self.port_to_inv, self.inv_to_store, _ = self.graph.compute_distance_matrix()

        # Edge distances (for minimum distance constraint)
        self.inv_edge_distances = self.graph.compute_edge_distance_matrix()
        self.port_edge_distances = self.graph.compute_port_distances()

        # Inventory setup costs
        self.setup_costs = np.array([
            self.graph.inventory_setup_costs[loc] 
            for loc in self.graph.valid_inventory_locations
        ])

        self.n_ports = len(self.problem.ports)
        self.n_stores = len(self.problem.stores)
        self.n_inv = len(self.graph.valid_inventory_locations)

        # Supply and demand
        self.supplies = np.array([p.supply for p in self.problem.ports])
        self.demands = np.array([s.demand for s in self.problem.stores])

        if self.config.verbose:
            print(f"  Distance computation took {time.time() - start:.2f}s")
            print(f"  Inventory locations: {self.n_inv}")
            print(f"  Ports: {self.n_ports}, Stores: {self.n_stores}")

    def _is_feasible_inventory_set(self, open_inv: Set[int]) -> bool:
        """
        Check if a set of open inventories satisfies all constraints.
        
        Constraints:
        1. Number of inventories in [min_inventories, max_inventories]
        2. Minimum distance between any two inventories >= min_distance
        3. Minimum distance from any port to each inventory >= min_distance
        """
        n = len(open_inv)
        
        # Check count constraint
        if n < self.problem.min_inventories or n > self.problem.max_inventories:
            return False

        inv_list = list(open_inv)

        # Check minimum distance between inventories
        for i in range(len(inv_list)):
            for j in range(i + 1, len(inv_list)):
                if self.inv_edge_distances[inv_list[i], inv_list[j]] < self.problem.min_distance:
                    return False

        # Check minimum distance from ports
        for inv_idx in inv_list:
            for port_idx in range(self.n_ports):
                if self.port_edge_distances[port_idx, inv_idx] < self.problem.min_distance:
                    return False

        return True

    def _compute_flow_cost(self, open_inv: Set[int]) -> Tuple[float, np.ndarray, np.ndarray, float]:
        """
        Compute optimal flow and cost for a given set of open inventories.
        
        Uses a greedy flow assignment:
        1. For each port, find the cheapest reachable inventory
        2. For each store, find the cheapest serving inventory
        3. Respect capacity constraints
        
        Returns:
            total_transport_cost, port_to_inv_flow, inv_to_store_flow, shortage_cost
        """
        if not open_inv:
            # No inventories open - all demand is unmet
            shortage = np.sum(self.demands)
            return 0, np.zeros((self.n_ports, self.n_inv)), np.zeros((self.n_inv, self.n_stores)), \
                   shortage * self.problem.costs.shortage_penalty

        inv_list = sorted(open_inv)
        n_open = len(inv_list)

        # Available capacity at each inventory
        capacity = np.full(n_open, self.problem.inventory_capacity, dtype=float)

        # Flow matrices (using local indices for open inventories)
        port_flow = np.zeros((self.n_ports, n_open))
        store_flow = np.zeros((n_open, self.n_stores))

        # Remaining supply and demand
        remaining_supply = self.supplies.copy().astype(float)
        remaining_demand = self.demands.copy().astype(float)

        # Track goods at each inventory
        inventory_goods = np.zeros(n_open)

        # Phase 1: Assign ports to inventories (greedily by distance)
        # Create list of (cost, port_idx, local_inv_idx) and sort
        port_assignments = []
        for p in range(self.n_ports):
            for i, inv_idx in enumerate(inv_list):
                cost = self.port_to_inv[p, inv_idx]
                if not np.isinf(cost):
                    port_assignments.append((cost, p, i, inv_idx))
        port_assignments.sort()

        for cost, p, local_i, inv_idx in port_assignments:
            if remaining_supply[p] <= 0:
                continue
            available_cap = capacity[local_i] - inventory_goods[local_i]
            if available_cap <= 0:
                continue

            flow = min(remaining_supply[p], available_cap)
            port_flow[p, local_i] = flow
            remaining_supply[p] -= flow
            inventory_goods[local_i] += flow

        # Phase 2: Assign inventories to stores (greedily by distance)
        store_assignments = []
        for s in range(self.n_stores):
            for i, inv_idx in enumerate(inv_list):
                cost = self.inv_to_store[inv_idx, s]
                if not np.isinf(cost):
                    store_assignments.append((cost, i, s, inv_idx))
        store_assignments.sort()

        for cost, local_i, s, inv_idx in store_assignments:
            if remaining_demand[s] <= 0:
                continue
            if inventory_goods[local_i] <= 0:
                continue

            flow = min(remaining_demand[s], inventory_goods[local_i])
            store_flow[local_i, s] = flow
            remaining_demand[s] -= flow
            inventory_goods[local_i] -= flow

        # Calculate costs
        transport_cost = 0.0
        for p in range(self.n_ports):
            for i, inv_idx in enumerate(inv_list):
                if port_flow[p, i] > 0:
                    transport_cost += port_flow[p, i] * self.port_to_inv[p, inv_idx]

        for i, inv_idx in enumerate(inv_list):
            for s in range(self.n_stores):
                if store_flow[i, s] > 0:
                    transport_cost += store_flow[i, s] * self.inv_to_store[inv_idx, s]

        # Shortage cost
        shortage = np.sum(remaining_demand)
        shortage_cost = shortage * self.problem.costs.shortage_penalty

        # Convert to full flow matrices
        full_port_flow = np.zeros((self.n_ports, self.n_inv))
        full_store_flow = np.zeros((self.n_inv, self.n_stores))
        for i, inv_idx in enumerate(inv_list):
            full_port_flow[:, inv_idx] = port_flow[:, i]
            full_store_flow[inv_idx, :] = store_flow[i, :]

        return transport_cost, full_port_flow, full_store_flow, shortage_cost

    def _evaluate_solution(self, open_inv: Set[int]) -> Tuple[float, float, float, float]:
        """
        Evaluate total cost of a solution.
        
        Returns:
            total_cost, setup_cost, transport_cost, shortage_cost
        """
        if not self._is_feasible_inventory_set(open_inv):
            return float('inf'), 0, 0, 0

        # Setup cost
        setup_cost = sum(self.setup_costs[i] for i in open_inv)

        # Transport and shortage cost
        transport_cost, _, _, shortage_cost = self._compute_flow_cost(open_inv)

        total_cost = setup_cost + transport_cost + shortage_cost
        return total_cost, setup_cost, transport_cost, shortage_cost

    def _greedy_construction(self) -> Set[int]:
        """
        Greedy construction phase.
        
        Strategy: Start with empty set, add inventories one by one
        choosing the one that gives maximum cost reduction,
        until we reach a local optimum or max_inventories.
        """
        if self.config.verbose:
            print("\nGreedy Construction Phase...")

        # Find valid candidate inventories (satisfying port distance constraint)
        candidates = set()
        for i in range(self.n_inv):
            valid = True
            for p in range(self.n_ports):
                if self.port_edge_distances[p, i] < self.problem.min_distance:
                    valid = False
                    break
            if valid:
                candidates.add(i)

        if self.config.verbose:
            print(f"  Valid candidates (port distance): {len(candidates)}/{self.n_inv}")

        if len(candidates) < self.problem.min_inventories:
            print("  WARNING: Not enough valid inventory locations!")
            # Relax the constraint and try anyway
            candidates = set(range(self.n_inv))

        # Start with the inventory that has best (setup_cost + min transport cost) ratio
        open_inv = set()
        
        # Add inventories until we reach min_inventories
        while len(open_inv) < self.problem.min_inventories:
            best_cost = float('inf')
            best_inv = None

            for inv in candidates - open_inv:
                test_set = open_inv | {inv}
                if self._is_feasible_inventory_set(test_set):
                    cost, _, _, _ = self._evaluate_solution(test_set)
                    if cost < best_cost:
                        best_cost = cost
                        best_inv = inv

            if best_inv is None:
                # Can't find a valid addition, pick any valid candidate
                for inv in candidates - open_inv:
                    test_set = open_inv | {inv}
                    # Check only distance constraint with current set
                    valid = True
                    for existing in open_inv:
                        if self.inv_edge_distances[inv, existing] < self.problem.min_distance:
                            valid = False
                            break
                    if valid:
                        best_inv = inv
                        break

            if best_inv is None:
                print("  ERROR: Cannot construct a feasible solution!")
                break

            open_inv.add(best_inv)

        # Continue adding if it improves the solution
        current_cost, _, _, _ = self._evaluate_solution(open_inv)
        
        while len(open_inv) < self.problem.max_inventories:
            best_cost = current_cost
            best_inv = None

            for inv in candidates - open_inv:
                test_set = open_inv | {inv}
                if self._is_feasible_inventory_set(test_set):
                    cost, _, _, _ = self._evaluate_solution(test_set)
                    if cost < best_cost:
                        best_cost = cost
                        best_inv = inv

            if best_inv is None:
                break

            open_inv.add(best_inv)
            current_cost = best_cost

        if self.config.verbose:
            print(f"  Initial solution: {len(open_inv)} inventories, cost = {current_cost:.2f}")

        return open_inv

    def _local_search(self, open_inv: Set[int]) -> Set[int]:
        """
        Local search improvement phase.
        
        Neighborhoods:
        1. Swap: Replace one open inventory with a closed one
        2. Add: Add one inventory (if under max)
        3. Remove: Remove one inventory (if over min)
        """
        if self.config.verbose:
            print("\nLocal Search Improvement Phase...")

        current_cost, _, _, _ = self._evaluate_solution(open_inv)
        best_solution = open_inv.copy()
        best_cost = current_cost

        iterations = 0
        no_improve = 0

        while iterations < self.config.max_iterations and no_improve < self.config.max_no_improve:
            iterations += 1
            improved = False

            # Try swap moves
            for inv_out in list(open_inv):
                for inv_in in range(self.n_inv):
                    if inv_in in open_inv:
                        continue
                    
                    test_set = (open_inv - {inv_out}) | {inv_in}
                    if self._is_feasible_inventory_set(test_set):
                        cost, _, _, _ = self._evaluate_solution(test_set)
                        if cost < best_cost:
                            best_cost = cost
                            best_solution = test_set.copy()
                            improved = True

            # Try add moves
            if len(open_inv) < self.problem.max_inventories:
                for inv_in in range(self.n_inv):
                    if inv_in in open_inv:
                        continue
                    
                    test_set = open_inv | {inv_in}
                    if self._is_feasible_inventory_set(test_set):
                        cost, _, _, _ = self._evaluate_solution(test_set)
                        if cost < best_cost:
                            best_cost = cost
                            best_solution = test_set.copy()
                            improved = True

            # Try remove moves
            if len(open_inv) > self.problem.min_inventories:
                for inv_out in list(open_inv):
                    test_set = open_inv - {inv_out}
                    if self._is_feasible_inventory_set(test_set):
                        cost, _, _, _ = self._evaluate_solution(test_set)
                        if cost < best_cost:
                            best_cost = cost
                            best_solution = test_set.copy()
                            improved = True

            if improved:
                open_inv = best_solution.copy()
                current_cost = best_cost
                no_improve = 0
                if self.config.verbose and iterations % 10 == 0:
                    print(f"  Iteration {iterations}: cost = {current_cost:.2f}")
            else:
                no_improve += 1

        if self.config.verbose:
            print(f"  Final: {iterations} iterations, cost = {best_cost:.2f}")

        return best_solution

    def solve(self) -> Solution:
        """
        Run the complete algorithm.
        
        Returns:
            Solution object with open inventories and flow assignments
        """
        start_time = time.time()

        # Phase 1: Greedy construction
        open_inv = self._greedy_construction()

        # Phase 2: Local search
        open_inv = self._local_search(open_inv)

        # Compute final solution
        total_cost, setup_cost, transport_cost, shortage_cost = self._evaluate_solution(open_inv)
        _, port_flow, store_flow, _ = self._compute_flow_cost(open_inv)

        # Build solution object
        solution = Solution()
        solution.open_inventories = [
            self.graph.valid_inventory_locations[i] for i in sorted(open_inv)
        ]
        solution.inventory_setup_cost = setup_cost
        solution.transport_cost = transport_cost
        solution.shortage_cost = shortage_cost
        solution.total_cost = total_cost

        # Convert flow matrices to dictionaries
        inv_list = sorted(open_inv)
        for p in range(self.n_ports):
            for i, inv_idx in enumerate(inv_list):
                flow = port_flow[p, inv_idx]
                if flow > 0:
                    solution.port_to_inventory_flow[(p, i)] = int(flow)

        for i, inv_idx in enumerate(inv_list):
            for s in range(self.n_stores):
                flow = store_flow[inv_idx, s]
                if flow > 0:
                    solution.inventory_to_store_flow[(i, s)] = int(flow)

        elapsed = time.time() - start_time
        if self.config.verbose:
            print(f"\n{'='*50}")
            print(f"SOLUTION SUMMARY (Part 1: Greedy + Local Search)")
            print(f"{'='*50}")
            print(f"Time elapsed: {elapsed:.2f}s")
            print(f"Open inventories: {len(solution.open_inventories)}")
            for i, (r, c) in enumerate(solution.open_inventories):
                print(f"  Inventory {i}: ({r}, {c})")
            print(f"Setup cost: {setup_cost:.2f}")
            print(f"Transport cost: {transport_cost:.2f}")
            print(f"Shortage cost: {shortage_cost:.2f}")
            print(f"TOTAL COST: {total_cost:.2f}")
            print(f"{'='*50}")

        return solution


def run_algorithm(problem: ProblemInstance, config: AlgorithmConfig = None) -> Solution:
    """
    Convenience function to run the Greedy + Local Search algorithm.
    """
    solver = GreedyLocalSearch(problem, config)
    return solver.solve()

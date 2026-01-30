"""
Main runner for the Supply Chain Network Optimization project.

This script:
1. Loads a problem instance from a JSON file
2. Runs Part 1 (Greedy + Local Search algorithm)
3. Generates MiniZinc data file for Part 2
4. Optionally runs MiniZinc solver
5. Compares results

Usage:
    python main.py <input_file.json> [--run-minizinc] [--verbose]

Example:
    python main.py data/test_small.json --run-minizinc --verbose
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data_structures import load_problem_from_json, print_terrain_map, save_solution_to_json
from graph_model import SupplyChainGraph, print_graph_stats
from algorithm import run_algorithm, AlgorithmConfig


def generate_minizinc_data(problem, graph, output_path: str, is_bonus: bool = False):
    """
    Generate a MiniZinc data file (.dzn) from the problem instance.
    
    Args:
        problem: ProblemInstance object
        graph: SupplyChainGraph object
        output_path: Path to write the .dzn file
        is_bonus: If True, omit capacity-related parameters
    """
    # Compute all distance matrices
    port_to_inv, inv_to_store, _ = graph.compute_distance_matrix()
    inv_edge_distances = graph.compute_edge_distance_matrix()
    port_edge_distances = graph.compute_port_distances()

    n_ports = len(problem.ports)
    n_stores = len(problem.stores)
    n_inv = len(graph.valid_inventory_locations)

    # Setup costs
    setup_costs = [graph.inventory_setup_costs[loc] for loc in graph.valid_inventory_locations]

    # Convert numpy arrays to MiniZinc format
    def array_1d(arr):
        return "[" + ", ".join(str(int(x)) for x in arr) + "]"

    def array_2d(arr):
        rows = []
        for row in arr:
            row_str = ", ".join(str(int(x) if x < 1e6 else 1000000) for x in row)
            rows.append(f"| {row_str}")
        return "[" + "\n".join(rows) + " |]"

    lines = [
        f"% Auto-generated MiniZinc data file",
        f"% Problem: {output_path}",
        f"",
        f"% Grid dimensions",
        f"n_rows = {problem.n_rows};",
        f"n_cols = {problem.n_cols};",
        f"",
        f"% Entity counts",
        f"n_ports = {n_ports};",
        f"n_stores = {n_stores};",
        f"n_inventories = {n_inv};",
        f"",
        f"% Supply and demand",
        f"supply = {array_1d([p.supply for p in problem.ports])};",
        f"demand = {array_1d([s.demand for s in problem.stores])};",
        f"",
        f"% Cost matrices",
        f"cost_port_inv = {array_2d(port_to_inv)};",
        f"",
        f"cost_inv_store = {array_2d(inv_to_store)};",
        f"",
        f"% Inventory setup costs",
        f"setup_cost = {array_1d(setup_costs)};",
        f"",
    ]

    if not is_bonus:
        lines.extend([
            f"% Inventory capacity",
            f"inventory_capacity = {problem.inventory_capacity};",
            f"",
        ])

    lines.extend([
        f"% Facility constraints",
        f"min_inventories = {problem.min_inventories};",
        f"max_inventories = {problem.max_inventories};",
        f"",
        f"% Minimum distance constraint",
        f"min_distance = {problem.min_distance};",
        f"",
        f"% Edge distances between inventories",
        f"edge_distance_inv = {array_2d(inv_edge_distances)};",
        f"",
        f"% Edge distances from ports to inventories",
        f"edge_distance_port = {array_2d(port_edge_distances)};",
        f"",
        f"% Shortage penalty",
        f"shortage_penalty = {problem.costs.shortage_penalty};",
    ])

    with open(output_path, 'w') as f:
        f.write("\n".join(lines))

    print(f"Generated MiniZinc data file: {output_path}")


def run_minizinc(model_path: str, data_path: str, timeout: int = 300) -> dict:
    """
    Run MiniZinc solver on the model.
    
    Args:
        model_path: Path to .mzn file
        data_path: Path to .dzn file
        timeout: Timeout in seconds
    
    Returns:
        dict with solution info or error
    """
    print(f"\nRunning MiniZinc solver...")
    print(f"  Model: {model_path}")
    print(f"  Data: {data_path}")
    print(f"  Timeout: {timeout}s")

    try:
        result = subprocess.run(
            ["minizinc", "--solver", "coin-bc", "--time-limit", str(timeout * 1000), 
             model_path, data_path],
            capture_output=True,
            text=True,
            timeout=timeout + 30
        )

        print("\n" + "=" * 50)
        print("MINIZINC OUTPUT:")
        print("=" * 50)
        print(result.stdout)

        if result.returncode != 0 and result.stderr:
            print("STDERR:", result.stderr)

        return {"success": True, "output": result.stdout}

    except subprocess.TimeoutExpired:
        print("  MiniZinc solver timed out!")
        return {"success": False, "error": "timeout"}
    except FileNotFoundError:
        print("  MiniZinc not found! Make sure it's installed and in PATH.")
        return {"success": False, "error": "minizinc not found"}
    except Exception as e:
        print(f"  Error running MiniZinc: {e}")
        return {"success": False, "error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Supply Chain Network Optimization")
    parser.add_argument("input_file", help="Path to input JSON file")
    parser.add_argument("--run-minizinc", action="store_true", help="Run MiniZinc solver (Part 2)")
    parser.add_argument("--run-bonus", action="store_true", help="Run bonus MiniZinc model")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--timeout", type=int, default=300, help="MiniZinc timeout in seconds")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    # Check input file
    if not os.path.exists(args.input_file):
        print(f"Error: Input file not found: {args.input_file}")
        sys.exit(1)

    # Setup output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.input_file).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SUPPLY CHAIN NETWORK OPTIMIZATION")
    print("=" * 60)

    # Load problem
    print(f"\nLoading problem from: {args.input_file}")
    problem = load_problem_from_json(args.input_file)

    # Print problem info
    print_terrain_map(problem)
    print(f"\nProblem Configuration:")
    print(f"  Grid size: {problem.n_rows} x {problem.n_cols}")
    print(f"  Ports: {len(problem.ports)} (total supply: {sum(p.supply for p in problem.ports)})")
    print(f"  Stores: {len(problem.stores)} (total demand: {sum(s.demand for s in problem.stores)})")
    print(f"  Inventory capacity: {problem.inventory_capacity}")
    print(f"  Inventory count: [{problem.min_inventories}, {problem.max_inventories}]")
    print(f"  Min distance: {problem.min_distance}")
    print(f"  Shortage penalty: {problem.costs.shortage_penalty}")

    # Build graph
    print("\nBuilding graph model...")
    graph = SupplyChainGraph(problem)
    print_graph_stats(graph)

    # =========================================================================
    # PART 1: Algorithmic Solution
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 1: GREEDY + LOCAL SEARCH ALGORITHM")
    print("=" * 60)

    config = AlgorithmConfig(
        max_iterations=500,
        max_no_improve=50,
        verbose=args.verbose,
        random_seed=42
    )

    start_time = time.time()
    solution = run_algorithm(problem, config)
    part1_time = time.time() - start_time

    # Save solution
    solution_path = output_dir / "solution_part1.json"
    save_solution_to_json(solution, str(solution_path))
    print(f"\nSolution saved to: {solution_path}")

    # =========================================================================
    # PART 2: MiniZinc Solution
    # =========================================================================
    if args.run_minizinc:
        print("\n" + "=" * 60)
        print("PART 2: MINIZINC OPTIMAL SOLUTION")
        print("=" * 60)

        # Generate data file
        data_path = output_dir / "supply_chain.dzn"
        generate_minizinc_data(problem, graph, str(data_path))

        # Find model file
        script_dir = Path(__file__).parent
        model_path = script_dir / "minizinc" / "supply_chain.mzn"

        if not model_path.exists():
            print(f"Error: Model file not found: {model_path}")
        else:
            result = run_minizinc(str(model_path), str(data_path), args.timeout)

    # =========================================================================
    # BONUS: Modified MiniZinc Model
    # =========================================================================
    if args.run_bonus:
        print("\n" + "=" * 60)
        print("BONUS: SINGLE ASSIGNMENT MINIZINC MODEL")
        print("=" * 60)

        # Generate data file (bonus version)
        data_path = output_dir / "supply_chain_bonus.dzn"
        generate_minizinc_data(problem, graph, str(data_path), is_bonus=True)

        # Find model file
        script_dir = Path(__file__).parent
        model_path = script_dir / "minizinc" / "supply_chain_bonus.mzn"

        if not model_path.exists():
            print(f"Error: Model file not found: {model_path}")
        else:
            result = run_minizinc(str(model_path), str(data_path), args.timeout)

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Part 1 (Heuristic):")
    print(f"  Time: {part1_time:.2f}s")
    print(f"  Total Cost: {solution.total_cost:.2f}")
    print(f"  Open Inventories: {len(solution.open_inventories)}")
    print(f"\nOutput files saved to: {output_dir}")


if __name__ == "__main__":
    main()

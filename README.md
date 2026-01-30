# Supply Chain Network Optimization

A complete solution for the Operations Research project: Supply Chain Network Optimization for the country of CATAN.

## Project Structure

```
.
├── data/
│   ├── test_small.json      # Small test case (5x6 grid)
│   ├── test_medium.json     # Medium test case (8x10 grid)
│   └── output/              # Generated output files
├── src/
│   ├── main.py              # Main runner script
│   ├── data_structures.py   # Data types and I/O utilities
│   ├── graph_model.py       # Graph representation and pathfinding
│   ├── algorithm.py         # Part 1: Greedy + Local Search
│   └── minizinc/
│       ├── supply_chain.mzn       # Part 2: MiniZinc model
│       └── supply_chain_bonus.mzn # Bonus: Modified constraints
└── README.md
```

## Requirements

- Python 3.8+
- NumPy
- MiniZinc (for Part 2 and Bonus)

### Installing MiniZinc on Fedora

```bash
# Download and extract the binary bundle
wget https://github.com/MiniZinc/MiniZincIDE/releases/download/2.8.3/MiniZincIDE-2.8.3-bundle-linux-x86_64.tgz
tar -xzf MiniZincIDE-2.8.3-bundle-linux-x86_64.tgz
sudo mv MiniZincIDE-2.8.3-bundle-linux-x86_64 /opt/minizinc
sudo ln -s /opt/minizinc/bin/minizinc /usr/local/bin/minizinc
```

## Usage

### Basic Usage

```bash
cd src
python main.py ../data/test_small.json
```

### Run with MiniZinc (Part 2)

```bash
python main.py ../data/test_small.json --run-minizinc
```

### Run Bonus Model

```bash
python main.py ../data/test_small.json --run-bonus
```

### All Options

```bash
python main.py <input_file.json> [--run-minizinc] [--run-bonus] [--verbose] [--timeout SECONDS]
```

## Input Format

Input files are JSON with the following structure:

```json
{
    "n_rows": 5,
    "n_cols": 6,
    "terrain": [
        ["C", "G", "F", "M", "D", "G"],
        ["G", "M", "C", "F", "G", "C"],
        ...
    ],
    "ports": [
        {"row": 0, "supply": 100},
        {"row": 2, "supply": 150}
    ],
    "stores": [
        {"row": 1, "demand": 80},
        {"row": 3, "demand": 120}
    ],
    "costs": {
        "path_costs": [20, 60, 40, 50, 90, 110],
        "inventory_costs": [1200, 600, 1000, 700, 500, 300],
        "shortage_penalty": 10000
    },
    "inventory_capacity": 200,
    "min_inventories": 2,
    "max_inventories": 5,
    "min_distance": 3
}
```

### Terrain Codes
- `C` = City
- `M` = Mountain
- `G` = Grassland
- `F` = Forest
- `D` = Desert
- `S` = Swamp

## Solution Approach

### Part 1: Greedy + Local Search Algorithm

The algorithm consists of two phases:

1. **Greedy Construction**: Start with an empty set of inventories and iteratively add the inventory location that gives the maximum cost reduction, respecting all constraints.

2. **Local Search Improvement**: Apply neighborhood moves (swap, add, remove) to improve the solution until no improvement is found.

**Time Complexity**: O(n_inv² × n_ports × n_stores) per iteration

### Part 2: MiniZinc Optimal Solution

A Mixed Integer Programming (MIP) model with:
- Binary variables for inventory opening decisions
- Integer variables for flow assignments
- Constraints for flow conservation, capacity, distance requirements

### Bonus: Single Assignment Model

Modified constraints where:
- Each port sends all goods to exactly one inventory
- Each store receives from exactly one inventory
- No capacity limits on inventories

## Output

The program generates:
1. `solution_part1.json` - Heuristic solution
2. `supply_chain.dzn` - MiniZinc data file
3. Console output with solution details

## Example Output

```
SOLUTION SUMMARY (Part 1: Greedy + Local Search)
==================================================
Time elapsed: 0.08s
Open inventories: 3
  Inventory 0: (1, 2)
  Inventory 1: (2, 4)
  Inventory 2: (4, 3)
Setup cost: 9100.00
Transport cost: 218800.00
Shortage cost: 0.00
TOTAL COST: 227900.00
```

## Authors

Operations Research - Fall 2025

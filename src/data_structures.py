"""
Data structures and utilities for the Supply Chain Network Optimization problem.

This module defines:
- Terrain types and their associated costs
- Input/Output data formats
- Core data classes for the network model
"""

import json
from enum import IntEnum
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np


class Terrain(IntEnum):
    """
    Terrain types for the grid cells.
    Values correspond to indices for easy array access.
    """
    CITY = 0
    MOUNTAIN = 1
    GRASSLAND = 2
    FOREST = 3
    DESERT = 4
    SWAMP = 5

    @classmethod
    def from_string(cls, s: str) -> 'Terrain':
        """Convert string to Terrain enum."""
        mapping = {
            'city': cls.CITY, 'c': cls.CITY,
            'mountain': cls.MOUNTAIN, 'm': cls.MOUNTAIN,
            'grassland': cls.GRASSLAND, 'g': cls.GRASSLAND,
            'forest': cls.FOREST, 'f': cls.FOREST,
            'desert': cls.DESERT, 'd': cls.DESERT,
            'swamp': cls.SWAMP, 's': cls.SWAMP,
        }
        return mapping[s.lower()]

    def to_char(self) -> str:
        """Convert Terrain to single character representation."""
        return ['C', 'M', 'G', 'F', 'D', 'S'][self.value]


@dataclass
class CostConfig:
    """
    Cost configuration for the problem.
    
    Attributes:
        path_costs: Cost added to path for each terrain type [City, Mountain, Grassland, Forest, Desert, Swamp]
        inventory_costs: Cost added to inventory setup for each adjacent terrain type
        shortage_penalty: Penalty for unmet demand
    """
    path_costs: List[int] = field(default_factory=lambda: [20, 60, 40, 50, 90, 110])
    inventory_costs: List[int] = field(default_factory=lambda: [1200, 600, 1000, 700, 500, 300])
    shortage_penalty: int = 10000

    def get_path_cost(self, terrain1: Terrain, terrain2: Terrain) -> Optional[int]:
        """
        Get the cost of traversing a path between two terrain types.
        Returns None if movement is prohibited (same terrain types).
        """
        if terrain1 == terrain2:
            return None  # Movement between same terrain types is prohibited
        return self.path_costs[terrain1] + self.path_costs[terrain2]

    def get_inventory_cost(self, adjacent_terrains: List[Terrain]) -> int:
        """
        Get the cost of establishing an inventory at an intersection.
        The intersection can have 2, 3, or 4 adjacent terrains depending on position.
        """
        return sum(self.inventory_costs[t] for t in adjacent_terrains)


@dataclass
class Port:
    """
    A port on the left boundary of the map.
    
    Attributes:
        row: Row position (0-indexed, from top)
        supply: Amount of goods supplied by this port
    """
    row: int
    supply: int


@dataclass
class Store:
    """
    A store on the right boundary of the map.
    
    Attributes:
        row: Row position (0-indexed, from top)
        demand: Amount of goods demanded by this store
    """
    row: int
    demand: int


@dataclass
class InventoryLocation:
    """
    A potential inventory location at a grid intersection.
    
    Attributes:
        row: Row position of intersection (0 to N, where N is grid height)
        col: Column position of intersection (0 to M, where M is grid width)
        setup_cost: Cost to establish inventory at this location
        capacity: Maximum goods that can pass through this inventory
    """
    row: int
    col: int
    setup_cost: int = 0
    capacity: int = 0


@dataclass
class ProblemInstance:
    """
    Complete problem instance for the supply chain optimization.
    
    Attributes:
        n_rows: Number of rows in the grid (N)
        n_cols: Number of columns in the grid (M)
        terrain: 2D array of terrain types (n_rows x n_cols)
        ports: List of ports on the left boundary
        stores: List of stores on the right boundary
        costs: Cost configuration
        inventory_capacity: Default capacity for inventory facilities
        min_inventories: Minimum number of inventory facilities required
        max_inventories: Maximum number of inventory facilities allowed
        min_distance: Minimum distance (in edges) between inventories and from ports
    """
    n_rows: int
    n_cols: int
    terrain: np.ndarray
    ports: List[Port]
    stores: List[Store]
    costs: CostConfig
    inventory_capacity: int = 1000
    min_inventories: int = 1
    max_inventories: int = 10
    min_distance: int = 3

    def get_terrain(self, row: int, col: int) -> Terrain:
        """Get terrain type at given grid cell."""
        return Terrain(self.terrain[row, col])

    def get_adjacent_terrains(self, int_row: int, int_col: int) -> List[Terrain]:
        """
        Get terrain types adjacent to an intersection.
        An intersection at (int_row, int_col) is adjacent to cells:
        - (int_row-1, int_col-1), (int_row-1, int_col)
        - (int_row, int_col-1), (int_row, int_col)
        """
        terrains = []
        for dr in [-1, 0]:
            for dc in [-1, 0]:
                r, c = int_row + dr, int_col + dc
                if 0 <= r < self.n_rows and 0 <= c < self.n_cols:
                    terrains.append(self.get_terrain(r, c))
        return terrains

    def is_valid_inventory_location(self, int_row: int, int_col: int) -> bool:
        """
        Check if an intersection is a valid inventory location.
        Inventories can only be at interior intersections (not on boundaries).
        """
        return (0 < int_row < self.n_rows and 0 < int_col < self.n_cols)

    def get_inventory_setup_cost(self, int_row: int, int_col: int) -> int:
        """Get the setup cost for an inventory at given intersection."""
        adjacent = self.get_adjacent_terrains(int_row, int_col)
        return self.costs.get_inventory_cost(adjacent)


@dataclass
class Solution:
    """
    Solution to the supply chain optimization problem.
    
    Attributes:
        open_inventories: List of (row, col) tuples for open inventory locations
        port_to_inventory_flow: Dict mapping (port_idx, inv_idx) to flow amount
        inventory_to_store_flow: Dict mapping (inv_idx, store_idx) to flow amount
        total_cost: Total cost of the solution
        inventory_setup_cost: Total cost of opening inventories
        transport_cost: Total transportation cost
        shortage_cost: Total shortage penalty
    """
    open_inventories: List[Tuple[int, int]] = field(default_factory=list)
    port_to_inventory_flow: Dict[Tuple[int, int], int] = field(default_factory=dict)
    inventory_to_store_flow: Dict[Tuple[int, int], int] = field(default_factory=dict)
    total_cost: float = 0.0
    inventory_setup_cost: float = 0.0
    transport_cost: float = 0.0
    shortage_cost: float = 0.0

    def to_dict(self) -> dict:
        """Convert solution to dictionary for JSON serialization."""
        return {
            'open_inventories': self.open_inventories,
            'port_to_inventory_flow': {f"{k[0]},{k[1]}": int(v) for k, v in self.port_to_inventory_flow.items()},
            'inventory_to_store_flow': {f"{k[0]},{k[1]}": int(v) for k, v in self.inventory_to_store_flow.items()},
            'total_cost': float(self.total_cost),
            'inventory_setup_cost': float(self.inventory_setup_cost),
            'transport_cost': float(self.transport_cost),
            'shortage_cost': float(self.shortage_cost),
        }


def load_problem_from_json(filepath: str) -> ProblemInstance:
    """
    Load a problem instance from a JSON file.
    
    Expected JSON format:
    {
        "n_rows": 5,
        "n_cols": 6,
        "terrain": [
            ["C", "G", "F", "M", "D", "S"],
            ["G", "M", "C", "F", "G", "D"],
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
        "inventory_capacity": 1000,
        "min_inventories": 1,
        "max_inventories": 5,
        "min_distance": 3
    }
    """
    with open(filepath, 'r') as f:
        data = json.load(f)

    n_rows = data['n_rows']
    n_cols = data['n_cols']

    # Parse terrain
    terrain = np.zeros((n_rows, n_cols), dtype=int)
    for i, row in enumerate(data['terrain']):
        for j, cell in enumerate(row):
            terrain[i, j] = Terrain.from_string(cell)

    # Parse ports
    ports = [Port(row=p['row'], supply=p['supply']) for p in data['ports']]

    # Parse stores
    stores = [Store(row=s['row'], demand=s['demand']) for s in data['stores']]

    # Parse costs
    costs_data = data.get('costs', {})
    costs = CostConfig(
        path_costs=costs_data.get('path_costs', [20, 60, 40, 50, 90, 110]),
        inventory_costs=costs_data.get('inventory_costs', [1200, 600, 1000, 700, 500, 300]),
        shortage_penalty=costs_data.get('shortage_penalty', 10000),
    )

    return ProblemInstance(
        n_rows=n_rows,
        n_cols=n_cols,
        terrain=terrain,
        ports=ports,
        stores=stores,
        costs=costs,
        inventory_capacity=data.get('inventory_capacity', 1000),
        min_inventories=data.get('min_inventories', 1),
        max_inventories=data.get('max_inventories', 10),
        min_distance=data.get('min_distance', 3),
    )


def save_solution_to_json(solution: Solution, filepath: str):
    """Save a solution to a JSON file."""
    with open(filepath, 'w') as f:
        json.dump(solution.to_dict(), f, indent=2)


def print_terrain_map(problem: ProblemInstance):
    """Print the terrain map with ports and stores."""
    print(f"\nTerrain Map ({problem.n_rows}x{problem.n_cols}):")
    print("=" * (problem.n_cols * 2 + 10))
    
    # Create port and store lookup
    port_rows = {p.row: p.supply for p in problem.ports}
    store_rows = {s.row: s.demand for s in problem.stores}
    
    for i in range(problem.n_rows):
        # Port indicator
        if i in port_rows:
            line = f"P{port_rows[i]:3d} |"
        else:
            line = "     |"
        
        # Terrain cells
        for j in range(problem.n_cols):
            line += f" {Terrain(problem.terrain[i, j]).to_char()}"
        
        # Store indicator
        if i in store_rows:
            line += f" | S{store_rows[i]:3d}"
        else:
            line += " |"
        
        print(line)
    
    print("=" * (problem.n_cols * 2 + 10))
    print("Legend: C=City, M=Mountain, G=Grassland, F=Forest, D=Desert, S=Swamp")
    print(f"Ports (left): {len(problem.ports)}, Stores (right): {len(problem.stores)}")

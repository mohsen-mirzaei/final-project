"""
Graph model for the Supply Chain Network.

This module builds a graph representation of the terrain grid where:
- Nodes are intersections (corners of grid cells)
- Edges are paths between adjacent intersections
- Edge weights are determined by adjacent terrain costs

The graph also includes special nodes for:
- Ports (connected to left boundary intersections)
- Stores (connected to right boundary intersections)
- Inventory locations (at interior intersections)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from collections import defaultdict
import heapq

from data_structures import ProblemInstance, Terrain, Port, Store, InventoryLocation


@dataclass
class Node:
    """
    A node in the supply chain graph.
    
    Node types:
    - 'intersection': Grid intersection at (row, col)
    - 'port': Port node at row position
    - 'store': Store node at row position
    """
    node_type: str
    row: int
    col: int = -1  # Only used for intersections
    index: int = -1  # Port/store index

    def __hash__(self):
        return hash((self.node_type, self.row, self.col, self.index))

    def __eq__(self, other):
        return (self.node_type == other.node_type and 
                self.row == other.row and 
                self.col == other.col and
                self.index == other.index)

    def __lt__(self, other):
        """For heap comparison."""
        return (self.node_type, self.row, self.col) < (other.node_type, other.row, other.col)

    def to_tuple(self) -> Tuple:
        """Convert to tuple for dictionary keys."""
        return (self.node_type, self.row, self.col, self.index)


class SupplyChainGraph:
    """
    Graph representation of the supply chain network.
    
    The graph models:
    - Intersections as nodes (corners between 4 cells, or fewer at boundaries)
    - Paths as edges between adjacent intersections
    - Edge costs based on adjacent terrain types
    - Special nodes for ports and stores
    """

    def __init__(self, problem: ProblemInstance):
        self.problem = problem
        self.n_rows = problem.n_rows
        self.n_cols = problem.n_cols

        # Graph adjacency list: node -> list of (neighbor, cost)
        self.adjacency: Dict[Tuple, List[Tuple[Tuple, int]]] = defaultdict(list)

        # All intersection nodes
        self.intersections: List[Tuple[int, int]] = []

        # Valid inventory locations (interior intersections only)
        self.valid_inventory_locations: List[Tuple[int, int]] = []
        self.inventory_setup_costs: Dict[Tuple[int, int], int] = {}

        # Port and store nodes
        self.port_nodes: List[Tuple] = []
        self.store_nodes: List[Tuple] = []

        # Build the graph
        self._build_graph()

    def _intersection_key(self, row: int, col: int) -> Tuple:
        """Get the key for an intersection node."""
        return ('intersection', row, col, -1)

    def _port_key(self, port_idx: int) -> Tuple:
        """Get the key for a port node."""
        return ('port', self.problem.ports[port_idx].row, -1, port_idx)

    def _store_key(self, store_idx: int) -> Tuple:
        """Get the key for a store node."""
        return ('store', self.problem.stores[store_idx].row, -1, store_idx)

    def _build_graph(self):
        """Build the complete graph structure."""
        # Create intersection nodes
        # Intersections are at corners: (0,0) to (n_rows, n_cols)
        for i in range(self.n_rows + 1):
            for j in range(self.n_cols + 1):
                self.intersections.append((i, j))

                # Check if valid inventory location (interior only)
                if self.problem.is_valid_inventory_location(i, j):
                    self.valid_inventory_locations.append((i, j))
                    self.inventory_setup_costs[(i, j)] = self.problem.get_inventory_setup_cost(i, j)

        # Add edges between adjacent intersections
        self._add_intersection_edges()

        # Add port nodes and connections
        self._add_port_nodes()

        # Add store nodes and connections
        self._add_store_nodes()

    def _add_intersection_edges(self):
        """
        Add edges between adjacent intersections.
        
        For an intersection at (i, j), it connects to:
        - (i, j+1) horizontal edge (between cells (i-1,j) and (i,j))
        - (i+1, j) vertical edge (between cells (i,j-1) and (i,j))
        
        Edge cost is sum of terrain costs of the two adjacent cells.
        If both cells have the same terrain, the edge is blocked (no edge added).
        """
        for i in range(self.n_rows + 1):
            for j in range(self.n_cols + 1):
                node_key = self._intersection_key(i, j)

                # Horizontal edge to (i, j+1)
                if j < self.n_cols:
                    # This edge is between cells (i-1, j) and (i, j)
                    terrain1 = None if i == 0 else self.problem.get_terrain(i - 1, j)
                    terrain2 = None if i == self.n_rows else self.problem.get_terrain(i, j)

                    if terrain1 is not None and terrain2 is not None:
                        cost = self.problem.costs.get_path_cost(terrain1, terrain2)
                        if cost is not None:
                            neighbor_key = self._intersection_key(i, j + 1)
                            self.adjacency[node_key].append((neighbor_key, cost))
                            self.adjacency[neighbor_key].append((node_key, cost))

                # Vertical edge to (i+1, j)
                if i < self.n_rows:
                    # This edge is between cells (i, j-1) and (i, j)
                    terrain1 = None if j == 0 else self.problem.get_terrain(i, j - 1)
                    terrain2 = None if j == self.n_cols else self.problem.get_terrain(i, j)

                    if terrain1 is not None and terrain2 is not None:
                        cost = self.problem.costs.get_path_cost(terrain1, terrain2)
                        if cost is not None:
                            neighbor_key = self._intersection_key(i + 1, j)
                            self.adjacency[node_key].append((neighbor_key, cost))
                            self.adjacency[neighbor_key].append((node_key, cost))

    def _add_port_nodes(self):
        """
        Add port nodes connected to left boundary intersections.
        
        Each port at row r connects to intersections (r, 0) and (r+1, 0)
        with zero cost (ports are at the boundary).
        """
        for idx, port in enumerate(self.problem.ports):
            port_key = self._port_key(idx)
            self.port_nodes.append(port_key)

            # Connect to intersections at (port.row, 0) and (port.row+1, 0)
            for r in [port.row, port.row + 1]:
                if 0 <= r <= self.n_rows:
                    int_key = self._intersection_key(r, 0)
                    # Zero cost to enter the grid from port
                    self.adjacency[port_key].append((int_key, 0))
                    self.adjacency[int_key].append((port_key, 0))

    def _add_store_nodes(self):
        """
        Add store nodes connected to right boundary intersections.
        
        Each store at row r connects to intersections (r, n_cols) and (r+1, n_cols)
        with zero cost.
        """
        for idx, store in enumerate(self.problem.stores):
            store_key = self._store_key(idx)
            self.store_nodes.append(store_key)

            # Connect to intersections at (store.row, n_cols) and (store.row+1, n_cols)
            for r in [store.row, store.row + 1]:
                if 0 <= r <= self.n_rows:
                    int_key = self._intersection_key(r, self.n_cols)
                    # Zero cost to reach the store
                    self.adjacency[store_key].append((int_key, 0))
                    self.adjacency[int_key].append((store_key, 0))

    def get_neighbors(self, node_key: Tuple) -> List[Tuple[Tuple, int]]:
        """Get all neighbors of a node with their edge costs."""
        return self.adjacency[node_key]

    def dijkstra(self, source: Tuple, targets: Set[Tuple] = None) -> Dict[Tuple, Tuple[int, List[Tuple]]]:
        """
        Run Dijkstra's algorithm from a source node.
        
        Args:
            source: Source node key
            targets: Optional set of target nodes. If provided, stops when all targets reached.
        
        Returns:
            Dictionary mapping each reachable node to (distance, path)
        """
        distances: Dict[Tuple, int] = {source: 0}
        previous: Dict[Tuple, Tuple] = {source: None}
        visited: Set[Tuple] = set()
        heap = [(0, source)]
        targets_found = set()

        while heap:
            dist, node = heapq.heappop(heap)

            if node in visited:
                continue
            visited.add(node)

            if targets and node in targets:
                targets_found.add(node)
                if targets_found == targets:
                    break

            for neighbor, cost in self.adjacency[node]:
                if neighbor in visited:
                    continue
                new_dist = dist + cost
                if neighbor not in distances or new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    previous[neighbor] = node
                    heapq.heappush(heap, (new_dist, neighbor))

        # Reconstruct paths
        result = {}
        for node, dist in distances.items():
            path = []
            current = node
            while current is not None:
                path.append(current)
                current = previous.get(current)
            path.reverse()
            result[node] = (dist, path)

        return result

    def get_shortest_paths_from_ports(self) -> Dict[int, Dict[Tuple[int, int], int]]:
        """
        Compute shortest paths from each port to all valid inventory locations.
        
        Returns:
            Dict mapping port_idx -> {(inv_row, inv_col) -> distance}
        """
        result = {}
        inv_keys = {self._intersection_key(r, c) for r, c in self.valid_inventory_locations}

        for idx in range(len(self.problem.ports)):
            port_key = self._port_key(idx)
            distances = self.dijkstra(port_key, inv_keys)
            result[idx] = {}
            for (r, c) in self.valid_inventory_locations:
                inv_key = self._intersection_key(r, c)
                if inv_key in distances:
                    result[idx][(r, c)] = distances[inv_key][0]
                else:
                    result[idx][(r, c)] = float('inf')

        return result

    def get_shortest_paths_to_stores(self) -> Dict[Tuple[int, int], Dict[int, int]]:
        """
        Compute shortest paths from each valid inventory location to all stores.
        
        Returns:
            Dict mapping (inv_row, inv_col) -> {store_idx -> distance}
        """
        result = {}
        store_keys = set(self.store_nodes)

        for (r, c) in self.valid_inventory_locations:
            inv_key = self._intersection_key(r, c)
            distances = self.dijkstra(inv_key, store_keys)
            result[(r, c)] = {}
            for idx in range(len(self.problem.stores)):
                store_key = self._store_key(idx)
                if store_key in distances:
                    result[(r, c)][idx] = distances[store_key][0]
                else:
                    result[(r, c)][idx] = float('inf')

        return result

    def compute_distance_matrix(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute all relevant distance matrices for the optimization.
        
        Returns:
            port_to_inv: (n_ports x n_inventories) distance matrix
            inv_to_store: (n_inventories x n_stores) distance matrix
            inv_to_inv: (n_inventories x n_inventories) distance matrix (for min distance constraint)
        """
        n_ports = len(self.problem.ports)
        n_stores = len(self.problem.stores)
        n_inv = len(self.valid_inventory_locations)

        port_to_inv = np.full((n_ports, n_inv), np.inf)
        inv_to_store = np.full((n_inv, n_stores), np.inf)
        inv_to_inv = np.full((n_inv, n_inv), np.inf)

        # Port to inventory distances
        port_distances = self.get_shortest_paths_from_ports()
        for p_idx, inv_dists in port_distances.items():
            for i, (r, c) in enumerate(self.valid_inventory_locations):
                if (r, c) in inv_dists:
                    port_to_inv[p_idx, i] = inv_dists[(r, c)]

        # Inventory to store distances
        inv_distances = self.get_shortest_paths_to_stores()
        for i, (r, c) in enumerate(self.valid_inventory_locations):
            if (r, c) in inv_distances:
                for s_idx, dist in inv_distances[(r, c)].items():
                    inv_to_store[i, s_idx] = dist

        # Inventory to inventory distances (for minimum distance constraint)
        for i, (r1, c1) in enumerate(self.valid_inventory_locations):
            inv_key = self._intersection_key(r1, c1)
            distances = self.dijkstra(inv_key)
            for j, (r2, c2) in enumerate(self.valid_inventory_locations):
                other_key = self._intersection_key(r2, c2)
                if other_key in distances:
                    inv_to_inv[i, j] = distances[other_key][0]

        return port_to_inv, inv_to_store, inv_to_inv

    def compute_port_distances(self) -> np.ndarray:
        """
        Compute distances from ports to all inventory locations.
        Used for the minimum distance constraint from ports.
        
        Returns:
            (n_ports x n_inventories) distance matrix (in number of edges)
        """
        n_ports = len(self.problem.ports)
        n_inv = len(self.valid_inventory_locations)
        distances = np.full((n_ports, n_inv), np.inf)

        for p_idx in range(n_ports):
            port_key = self._port_key(p_idx)
            # Use BFS for edge count (not weighted distance)
            edge_distances = self._bfs_edge_count(port_key)
            for i, (r, c) in enumerate(self.valid_inventory_locations):
                inv_key = self._intersection_key(r, c)
                if inv_key in edge_distances:
                    distances[p_idx, i] = edge_distances[inv_key]

        return distances

    def _bfs_edge_count(self, source: Tuple) -> Dict[Tuple, int]:
        """BFS to count number of edges (not weighted distance)."""
        from collections import deque
        distances = {source: 0}
        queue = deque([source])

        while queue:
            node = queue.popleft()
            for neighbor, _ in self.adjacency[node]:
                if neighbor not in distances:
                    distances[neighbor] = distances[node] + 1
                    queue.append(neighbor)

        return distances

    def compute_edge_distance_matrix(self) -> np.ndarray:
        """
        Compute edge distances between all inventory locations.
        Used for the minimum distance constraint between inventories.
        
        Returns:
            (n_inventories x n_inventories) edge distance matrix
        """
        n_inv = len(self.valid_inventory_locations)
        distances = np.full((n_inv, n_inv), np.inf)

        for i, (r, c) in enumerate(self.valid_inventory_locations):
            inv_key = self._intersection_key(r, c)
            edge_distances = self._bfs_edge_count(inv_key)
            for j, (r2, c2) in enumerate(self.valid_inventory_locations):
                other_key = self._intersection_key(r2, c2)
                if other_key in edge_distances:
                    distances[i, j] = edge_distances[other_key]

        return distances


def print_graph_stats(graph: SupplyChainGraph):
    """Print statistics about the graph."""
    print(f"\nGraph Statistics:")
    print(f"  Total intersections: {len(graph.intersections)}")
    print(f"  Valid inventory locations: {len(graph.valid_inventory_locations)}")
    print(f"  Number of ports: {len(graph.port_nodes)}")
    print(f"  Number of stores: {len(graph.store_nodes)}")
    print(f"  Total edges: {sum(len(v) for v in graph.adjacency.values()) // 2}")

    if graph.valid_inventory_locations:
        costs = list(graph.inventory_setup_costs.values())
        print(f"  Inventory setup costs: min={min(costs)}, max={max(costs)}, avg={np.mean(costs):.1f}")

% =============================================================================
% Supply Chain Network Optimization - MiniZinc Model (Part 2)
% =============================================================================
% This model solves the supply chain optimization problem to optimality using
% Mixed Integer Programming (MIP).
%
% Decision Variables:
% - open[i]: Binary, whether inventory i is open
% - flow_port_inv[p,i]: Integer, flow from port p to inventory i  
% - flow_inv_store[i,s]: Integer, flow from inventory i to store s
% - shortage[s]: Integer, unmet demand at store s
%
% Objective: Minimize total cost (setup + transport + shortage penalty)
%
% Constraints:
% - Flow conservation at inventories
% - Supply limits at ports
% - Demand satisfaction at stores (with shortage allowed)
% - Inventory capacity limits
% - Min/max number of open inventories
% - Minimum distance between inventories
% - Minimum distance from ports to inventories
% =============================================================================

% -----------------------------------------------------------------------------
% PARAMETERS (to be provided in data file)
% -----------------------------------------------------------------------------

% Grid dimensions
int: n_rows;
int: n_cols;

% Number of entities
int: n_ports;
int: n_stores;
int: n_inventories;  % Number of valid inventory locations

% Supply and demand
array[1..n_ports] of int: supply;
array[1..n_stores] of int: demand;

% Distance/cost matrices (precomputed from graph)
array[1..n_ports, 1..n_inventories] of int: cost_port_inv;  % Cost from port to inventory
array[1..n_inventories, 1..n_stores] of int: cost_inv_store;  % Cost from inventory to store

% Inventory setup costs
array[1..n_inventories] of int: setup_cost;

% Inventory capacity
int: inventory_capacity;

% Facility count constraints
int: min_inventories;
int: max_inventories;

% Minimum distance constraint (in edges)
int: min_distance;
array[1..n_inventories, 1..n_inventories] of int: edge_distance_inv;  % Edge distance between inventories
array[1..n_ports, 1..n_inventories] of int: edge_distance_port;  % Edge distance from ports to inventories

% Shortage penalty
int: shortage_penalty;

% Large constant for infeasible paths
int: INF = 1000000;

% -----------------------------------------------------------------------------
% DECISION VARIABLES
% -----------------------------------------------------------------------------

% Binary: is inventory i open?
array[1..n_inventories] of var 0..1: open;

% Flow from port p to inventory i
array[1..n_ports, 1..n_inventories] of var 0..max(supply): flow_port_inv;

% Flow from inventory i to store s
array[1..n_inventories, 1..n_stores] of var 0..max(demand): flow_inv_store;

% Shortage at each store
array[1..n_stores] of var 0..max(demand): shortage;

% -----------------------------------------------------------------------------
% AUXILIARY VARIABLES
% -----------------------------------------------------------------------------

% Total flow into each inventory
array[1..n_inventories] of var 0..sum(supply): inflow;

% Total flow out of each inventory
array[1..n_inventories] of var 0..sum(supply): outflow;

% -----------------------------------------------------------------------------
% CONSTRAINTS
% -----------------------------------------------------------------------------

% Define inflow and outflow
constraint forall(i in 1..n_inventories)(
    inflow[i] = sum(p in 1..n_ports)(flow_port_inv[p,i])
);

constraint forall(i in 1..n_inventories)(
    outflow[i] = sum(s in 1..n_stores)(flow_inv_store[i,s])
);

% Flow conservation at inventories: outflow <= inflow
constraint forall(i in 1..n_inventories)(
    outflow[i] <= inflow[i]
);

% Supply constraint: total flow from port <= supply
constraint forall(p in 1..n_ports)(
    sum(i in 1..n_inventories)(flow_port_inv[p,i]) <= supply[p]
);

% Demand constraint: flow to store + shortage = demand
constraint forall(s in 1..n_stores)(
    sum(i in 1..n_inventories)(flow_inv_store[i,s]) + shortage[s] = demand[s]
);

% Capacity constraint: flow through inventory <= capacity (if open)
constraint forall(i in 1..n_inventories)(
    inflow[i] <= inventory_capacity * open[i]
);

% Flow only through open inventories
constraint forall(p in 1..n_ports, i in 1..n_inventories)(
    flow_port_inv[p,i] <= supply[p] * open[i]
);

constraint forall(i in 1..n_inventories, s in 1..n_stores)(
    flow_inv_store[i,s] <= demand[s] * open[i]
);

% No flow on infeasible paths
constraint forall(p in 1..n_ports, i in 1..n_inventories where cost_port_inv[p,i] >= INF)(
    flow_port_inv[p,i] = 0
);

constraint forall(i in 1..n_inventories, s in 1..n_stores where cost_inv_store[i,s] >= INF)(
    flow_inv_store[i,s] = 0
);

% Min/max number of inventories
constraint sum(i in 1..n_inventories)(open[i]) >= min_inventories;
constraint sum(i in 1..n_inventories)(open[i]) <= max_inventories;

% Minimum distance between inventories
constraint forall(i in 1..n_inventories, j in 1..n_inventories where i < j)(
    (open[i] + open[j] <= 1) \/ (edge_distance_inv[i,j] >= min_distance)
);

% Minimum distance from ports to inventories
constraint forall(p in 1..n_ports, i in 1..n_inventories)(
    open[i] = 0 \/ edge_distance_port[p,i] >= min_distance
);

% -----------------------------------------------------------------------------
% OBJECTIVE FUNCTION
% -----------------------------------------------------------------------------

% Setup cost
var int: total_setup_cost = sum(i in 1..n_inventories)(setup_cost[i] * open[i]);

% Transport cost (port to inventory)
var int: transport_port_inv = sum(p in 1..n_ports, i in 1..n_inventories)(
    flow_port_inv[p,i] * min(cost_port_inv[p,i], INF-1)
);

% Transport cost (inventory to store)
var int: transport_inv_store = sum(i in 1..n_inventories, s in 1..n_stores)(
    flow_inv_store[i,s] * min(cost_inv_store[i,s], INF-1)
);

% Shortage cost
var int: total_shortage_cost = sum(s in 1..n_stores)(shortage[s]) * shortage_penalty;

% Total cost
var int: total_cost = total_setup_cost + transport_port_inv + transport_inv_store + total_shortage_cost;

% Minimize total cost
solve minimize total_cost;

% -----------------------------------------------------------------------------
% OUTPUT
% -----------------------------------------------------------------------------

output [
    "=== SOLUTION (Part 2: MiniZinc Optimal) ===\n",
    "Total Cost: ", show(total_cost), "\n",
    "  Setup Cost: ", show(total_setup_cost), "\n",
    "  Transport Cost: ", show(transport_port_inv + transport_inv_store), "\n",
    "  Shortage Cost: ", show(total_shortage_cost), "\n",
    "\nOpen Inventories (\(sum(open))): ",
    show([i | i in 1..n_inventories where fix(open[i]) = 1]), "\n",
    "\nFlow Port -> Inventory:\n"
] ++
[
    if fix(flow_port_inv[p,i]) > 0 then
        "  Port " ++ show(p) ++ " -> Inv " ++ show(i) ++ ": " ++ show(flow_port_inv[p,i]) ++ "\n"
    else ""
    endif
    | p in 1..n_ports, i in 1..n_inventories
] ++
["\nFlow Inventory -> Store:\n"] ++
[
    if fix(flow_inv_store[i,s]) > 0 then
        "  Inv " ++ show(i) ++ " -> Store " ++ show(s) ++ ": " ++ show(flow_inv_store[i,s]) ++ "\n"
    else ""
    endif
    | i in 1..n_inventories, s in 1..n_stores
] ++
[
    if fix(shortage[s]) > 0 then
        "\nShortage at Store " ++ show(s) ++ ": " ++ show(shortage[s]) ++ "\n"
    else ""
    endif
    | s in 1..n_stores
];

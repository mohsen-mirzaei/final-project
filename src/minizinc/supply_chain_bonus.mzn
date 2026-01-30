% =============================================================================
% Supply Chain Network Optimization - MiniZinc Model (BONUS Part)
% =============================================================================
% Modified constraints for the bonus problem:
% - Each supplier must transfer its goods to exactly one inventory facility
% - Inventory capacity constraints are assumed to be infinite
% - Customers must receive their demanded goods from exactly one inventory
%
% This model uses assignment-based flow rather than split flow.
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
int: n_inventories;

% Supply and demand
array[1..n_ports] of int: supply;
array[1..n_stores] of int: demand;

% Distance/cost matrices
array[1..n_ports, 1..n_inventories] of int: cost_port_inv;
array[1..n_inventories, 1..n_stores] of int: cost_inv_store;

% Inventory setup costs
array[1..n_inventories] of int: setup_cost;

% Facility count constraints
int: min_inventories;
int: max_inventories;

% Minimum distance constraint
int: min_distance;
array[1..n_inventories, 1..n_inventories] of int: edge_distance_inv;
array[1..n_ports, 1..n_inventories] of int: edge_distance_port;

% Shortage penalty
int: shortage_penalty;

% Large constant for infeasible paths
int: INF = 1000000;

% -----------------------------------------------------------------------------
% DECISION VARIABLES
% -----------------------------------------------------------------------------

% Binary: is inventory i open?
array[1..n_inventories] of var 0..1: open;

% Assignment: which inventory does port p send to? (0 = no valid inventory)
array[1..n_ports] of var 0..n_inventories: port_assigned;

% Assignment: which inventory does store s receive from? (0 = no valid inventory = shortage)
array[1..n_stores] of var 0..n_inventories: store_assigned;

% Binary helper: port p is assigned to inventory i
array[1..n_ports, 1..n_inventories] of var 0..1: port_to_inv;

% Binary helper: store s is assigned to inventory i
array[1..n_inventories, 1..n_stores] of var 0..1: inv_to_store;

% Shortage indicator for each store
array[1..n_stores] of var 0..1: has_shortage;

% -----------------------------------------------------------------------------
% CONSTRAINTS
% -----------------------------------------------------------------------------

% Link assignment variables to binary helpers
constraint forall(p in 1..n_ports)(
    sum(i in 1..n_inventories)(port_to_inv[p,i]) <= 1
);

constraint forall(p in 1..n_ports, i in 1..n_inventories)(
    port_to_inv[p,i] = 1 <-> port_assigned[p] = i
);

constraint forall(s in 1..n_stores)(
    sum(i in 1..n_inventories)(inv_to_store[i,s]) + has_shortage[s] = 1
);

constraint forall(i in 1..n_inventories, s in 1..n_stores)(
    inv_to_store[i,s] = 1 <-> store_assigned[s] = i
);

% Port assigned to 0 means no assignment (this shouldn't happen if solution is good)
constraint forall(p in 1..n_ports)(
    port_assigned[p] = 0 <-> sum(i in 1..n_inventories)(port_to_inv[p,i]) = 0
);

% Store assigned to 0 means shortage
constraint forall(s in 1..n_stores)(
    store_assigned[s] = 0 <-> has_shortage[s] = 1
);

% Can only assign to open inventories
constraint forall(p in 1..n_ports, i in 1..n_inventories)(
    port_to_inv[p,i] <= open[i]
);

constraint forall(i in 1..n_inventories, s in 1..n_stores)(
    inv_to_store[i,s] <= open[i]
);

% Cannot assign to infeasible paths
constraint forall(p in 1..n_ports, i in 1..n_inventories where cost_port_inv[p,i] >= INF)(
    port_to_inv[p,i] = 0
);

constraint forall(i in 1..n_inventories, s in 1..n_stores where cost_inv_store[i,s] >= INF)(
    inv_to_store[i,s] = 0
);

% Flow conservation: total flow into inventory >= total flow out
% Since each port sends all its supply to one inventory, and each store receives from one
% We need: sum of supplies to inv i >= sum of demands from inv i
constraint forall(i in 1..n_inventories)(
    sum(p in 1..n_ports)(port_to_inv[p,i] * supply[p]) >= 
    sum(s in 1..n_stores)(inv_to_store[i,s] * demand[s])
);

% Each port must be assigned (all supply must be sent)
constraint forall(p in 1..n_ports)(
    sum(i in 1..n_inventories)(port_to_inv[p,i]) = 1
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

% Transport cost (port to inventory) - each port sends all supply to assigned inventory
var int: transport_port_inv = sum(p in 1..n_ports, i in 1..n_inventories)(
    port_to_inv[p,i] * supply[p] * min(cost_port_inv[p,i], INF-1)
);

% Transport cost (inventory to store) - each store receives all demand from assigned inventory
var int: transport_inv_store = sum(i in 1..n_inventories, s in 1..n_stores)(
    inv_to_store[i,s] * demand[s] * min(cost_inv_store[i,s], INF-1)
);

% Shortage cost - stores not assigned have full shortage
var int: total_shortage_cost = sum(s in 1..n_stores)(has_shortage[s] * demand[s]) * shortage_penalty;

% Total cost
var int: total_cost = total_setup_cost + transport_port_inv + transport_inv_store + total_shortage_cost;

% Minimize total cost
solve minimize total_cost;

% -----------------------------------------------------------------------------
% OUTPUT
% -----------------------------------------------------------------------------

output [
    "=== SOLUTION (BONUS: Single Assignment) ===\n",
    "Total Cost: ", show(total_cost), "\n",
    "  Setup Cost: ", show(total_setup_cost), "\n",
    "  Transport Cost: ", show(transport_port_inv + transport_inv_store), "\n",
    "  Shortage Cost: ", show(total_shortage_cost), "\n",
    "\nOpen Inventories (\(sum(open))): ",
    show([i | i in 1..n_inventories where fix(open[i]) = 1]), "\n",
    "\nPort Assignments:\n"
] ++
[
    "  Port " ++ show(p) ++ " (supply=" ++ show(supply[p]) ++ ") -> Inv " ++ 
    show(port_assigned[p]) ++ "\n"
    | p in 1..n_ports
] ++
["\nStore Assignments:\n"] ++
[
    if fix(has_shortage[s]) = 0 then
        "  Store " ++ show(s) ++ " (demand=" ++ show(demand[s]) ++ ") <- Inv " ++ 
        show(store_assigned[s]) ++ "\n"
    else
        "  Store " ++ show(s) ++ " (demand=" ++ show(demand[s]) ++ ") -> SHORTAGE\n"
    endif
    | s in 1..n_stores
];

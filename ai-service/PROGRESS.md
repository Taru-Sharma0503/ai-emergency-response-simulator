# PROGRESS: AI Service (AI/Algorithms module)

> All results are simulation estimates on synthetic data. Not a real dispatch system.

## Completed modules
- Folder structure, venv, requirements
- Data models (`app/models/entities.py`), field names match the team architecture doc (units differ: `distance_km`, `speed_limit_kmh`)
- City graph (`app/models/city_graph.py`)
- Synthetic 5x5 grid city (`app/simulation/synthetic_city.py`)
- A* pathfinding (`app/algorithms/astar.py`)
- Baseline dispatch (`app/algorithms/dispatch.py`)
- Hospital selection (`app/algorithms/hospital.py`)
- Global assignment, Hungarian (`app/algorithms/assignment.py`)
- Greedy vs Hungarian comparison (`app/algorithms/compare.py`)
- Simulation engine (app/simulation/engine.py, scenario.py, events.py), console runner (app/simulation/console.py)
- FastAPI service (app/main.py, app/api/): GET /health, POST /route/plan, POST /dispatch/assign (stateless, doc field names)
- Evaluation metrics (app/simulation/metrics.py)

## Pending modules
- FastAPI endpoints (`/route/plan`, `/dispatch/assign`, `/hospital/select`)
- Evaluation metrics (average and p95 response, unserved, distance, utilization, multi-seed comparison)
- README (setup, run commands, architecture, limitations)
- FastAPI: /hospital/select (optional, not in the architecture doc)
- Evaluation runner: random and nearest-only baseline policies, multi-seed comparison of all policies
- None planned. Optional: surge scenario, /hospital/select endpoint

## Algorithms implemented
- A* (heapq, time-based edge cost, straight-line heuristic, verified against Dijkstra on all pairs)
- Baseline dispatch: severity -> waiting time -> nearest feasible ambulance, with candidate logging
- Hospital selection: capability + capacity filter, A* minimum travel time, bed reservation
- Global assignment: SciPy Hungarian (`linear_sum_assignment`) on an (ambulances + dummy) x incidents cost matrix; cost = severity x A* travel time; infeasible pairs never chosen; unserved penalty ranks severity -> waiting time -> travel time (same priority order as the baseline); each ambulance and incident used at most once; deterministic
- Comparison: `compare_dispatch` runs greedy and Hungarian on the same snapshot (served, response times, distance)
- Simulation: deterministic ticks (1 tick = 1 simulated minute); seeded incident and traffic streams that don't depend on the dispatch policy; mission phases (to incident, on scene, to hospital, handover); atomic bed reservation with timed discharge; event log; routes fixed at dispatch
- 20-seed comparison (240 min): baseline beats nearest/random in 18-20 of 20 seeds; Hungarian ties baseline (contested decisions ~2% of dispatch rounds); system is bed/ambulance capacity-limited
  
## Test results
- 166  passed (`python -m pytest -v`)

## Known bugs
- None; limitation: waiting-time tier in Hungarian is a sum, not strict ordering

## Next task
none

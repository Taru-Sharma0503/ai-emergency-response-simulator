# AI Emergency Response & Resource Allocation Simulator: AI service

A software-only educational simulation of a synthetic city's emergency system. It recommends
ambulance assignments, routes and hospitals. **All data is synthetic and all results are
simulation estimates. This is not a real emergency dispatch system.**

## Setup (Windows PowerShell)

```powershell
cd ai-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q          # expect: 166 passed
```

## Run

```powershell
# API server (docs at http://127.0.0.1:8000/docs)
uvicorn app.main:app --reload --port 8000

# One simulation, summary only (add --events for the full event log)
python -m app.simulation.console --seed 42 --ticks 120 --policy baseline

# Compare all policies over 20 seeds
python -m app.simulation.evaluate --seeds 20 --ticks 240
```

## Architecture

```
app/
  models/       Node, Road, Incident, Ambulance, Hospital; CityGraph (NetworkX DiGraph)
  algorithms/   astar.py        A* with heapq, explainable routes
                dispatch.py     greedy baseline: severity -> waiting time -> nearest ambulance
                hospital.py     capability + capacity filter, minimum travel time, bed reservation
                assignment.py   Hungarian (SciPy linear_sum_assignment) global assignment
                baselines.py    nearest-only and random comparison policies
                compare.py      greedy vs Hungarian on one snapshot
  simulation/   synthetic_city.py, scenario.py, engine.py (deterministic ticks),
                events.py, metrics.py, evaluate.py, console.py
  api/          FastAPI schemas, converters, routes
tests/          pytest suite
```

## API

Stateless: every request carries the city and entities it needs, and the service only
recommends. The backend owns and updates state. Field names follow the team architecture doc.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /route/plan` | A* route between two nodes |
| `POST /dispatch/assign` | Assignment recommendation, `policy`: `baseline` (greedy) or `optimal` (Hungarian) |

Errors are HTTP 422 with `{"error": <code>, "detail": ...}`. An unreachable destination is
a normal 200 response with `found: false`.

## Simulation model

- 1 tick = 1 simulated minute. Seeded incident and traffic streams do not depend on the
  dispatch policy, so every policy sees the same world on the same seed.
- Ambulance mission: to incident, on scene, to hospital, handover, available again.
- Hospital bed is reserved atomically when transport starts and released after a stay.
- Incidents that wait too long become `UNASSIGNED`.

## Findings (20 seeds, 240 simulated minutes, mean over seeds)

| Policy | Unserved severity points | Mean response (min) | p95 response (min) |
|---|---|---|---|
| baseline (greedy) | 17.4 | 10.4 | 27.9 |
| optimal (Hungarian) | 17.3 | 10.5 | 27.9 |
| nearest-only | 25.6 | 16.0 | 31.7 |
| random | 25.8 | 16.3 | 32.0 |

- Severity-aware dispatch clearly beats nearest-only and random.
- Hungarian ties the greedy baseline here: only about 2% of dispatch rounds had two or more
  waiting incidents and two or more free ambulances, so the two rarely differ. Hungarian is
  provably better when such a conflict occurs (see `tests/test_assignment.py`).
- The default scenario is capacity-limited (hospital beds and ambulances), which dominates
  the outcome. No Genetic Algorithm or Reinforcement Learning was added, because the
  evidence shows no assignment-quality gap for them to close.

## Limitations

- Routes are fixed when a mission starts; later traffic changes do not reroute it.
- Busy time and utilization are counted per whole tick.
- The Hungarian waiting-time tier is a sum over unserved incidents, not a strict ordering.
- One synthetic 5x5 grid city, at most one new incident per tick.
- Response-time statistics cover served incidents only; read them with served/unserved counts.
- SciPy tie-breaking between equal-cost optima is deterministic but may differ across versions.
- `/hospital/select` is not exposed; hospital selection runs inside the simulation only.
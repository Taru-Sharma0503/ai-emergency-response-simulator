"""Global ambulance-incident assignment with the Hungarian algorithm (SciPy).

Unlike the greedy baseline (app/algorithms/dispatch.py), which serves incidents one
at a time, this module decides all pending incidents at once so the *total* cost is
minimal. The greedy baseline is untouched and remains the comparison reference.
All times are simulation estimates, not real-world guarantees.

Cost matrix
-----------
Rows are the n available ambulances followed by m dummy "unserved" rows; columns are
the m pending incidents (an (n + m) x m matrix, so every incident can always be
matched, to a real ambulance or to a dummy).

* Feasible pair (ambulance i, incident j):  severity_j * A*_travel_time(i, j).
* Infeasible pair (capability mismatch or no route with current closures):
  INFEASIBLE_COST, which is always larger than any "unserved" cost, so it is never
  chosen.
* Dummy row, column j: the "unserved" penalty of incident j (below).

Unserved penalty and priority tiers
-----------------------------------
penalty_j = SEVERITY_UNIT * severity_j + WAIT_UNIT * waiting_ticks_j

The units are sized so the tiers cannot outweigh each other, giving the same
priority order as the baseline:

  1. severity   : leaving a more severe incident unserved always costs more.
  2. waiting    : at equal severity, leaving a longer-waiting incident unserved
                  always costs more (waiting time is capped at WAIT_CAP_TICKS).
  3. travel time: only among assignments equal in tiers 1 and 2 does the solver
                  minimise total severity-weighted travel time.

Serving an incident is always cheaper than leaving it unserved, so no ambulance is
left idle while a feasible incident waits. Incidents left unserved are reported with
the reason; ambulances that receive no incident simply stay available. Each ambulance
and each incident appears in at most one assignment. Inputs are sorted by id and
priority before the matrix is built, so the result does not depend on input order.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.algorithms.astar import PathResult, astar
from app.algorithms.dispatch import Candidate, DispatchDecision, can_respond
from app.models.city_graph import CityGraph
from app.models.entities import Ambulance, Incident, IncidentStatus

INFEASIBLE_COST = 1e9  # floor; raised automatically if the penalties ever exceed it
WAIT_CAP_TICKS = 10_000  # waits beyond this are treated as equal (keeps floats precise)


def _priority(incident: Incident, current_tick: int) -> tuple[int, int]:
    """Same ordering key the baseline uses: severity, then waiting time (higher = first)."""
    return int(incident.severity), incident.waiting_time(current_tick)


def dispatch_optimal(
    city: CityGraph,
    incidents: list[Incident],
    ambulances: list[Ambulance],
    current_tick: int,
) -> list[DispatchDecision]:
    """Return one decision per pending incident, in the baseline's priority order.

    Mutates nothing; use dispatch.apply_decisions to commit the result.
    """
    pending = sorted(
        (i for i in incidents if i.status == IncidentStatus.PENDING),
        key=lambda i: (-int(i.severity), -i.waiting_time(current_tick), i.id),
    )
    if not pending:
        return []
    free = sorted((a for a in ambulances if a.is_available), key=lambda a: a.id)
    n, m = len(free), len(pending)

    # 1. Evaluate every ambulance-incident pair once.
    routes: dict[tuple[int, int], PathResult] = {}
    candidates: list[list[Candidate]] = [[] for _ in pending]
    for j, inc in enumerate(pending):
        for amb in free:
            if not can_respond(amb, inc):
                candidates[j].append(Candidate(
                    amb.id, None,
                    f"rejected: capability {amb.capability.value} "
                    f"cannot serve {inc.required_capability.value}",
                ))
                continue
            route = astar(city, amb.current_node_id, inc.node_id)
            if not route.found:
                candidates[j].append(Candidate(
                    amb.id, None, "rejected: no route with current closures"))
                continue
            routes[(amb.id, inc.id)] = route
            candidates[j].append(Candidate(amb.id, route.cost_min, "feasible"))

    # 2. Build the (n + m) x m cost matrix (see module docstring for the tiers).
    weights = [float(int(inc.severity)) for inc in pending]
    waits = [min(inc.waiting_time(current_tick), WAIT_CAP_TICKS) for inc in pending]
    max_eta = max((r.cost_min for r in routes.values()), default=0.0)
    travel_bound = m * max(weights) * max_eta  # upper bound on any assignment's travel cost
    wait_unit = travel_bound + 1.0  # one tick of waiting outweighs all travel differences
    severity_unit = wait_unit * m * max(waits) + travel_bound + 1.0  # one severity step outweighs
    unserved_cost = [severity_unit * weights[j] + wait_unit * waits[j] for j in range(m)]
    infeasible = max(INFEASIBLE_COST, 10.0 * max(unserved_cost))

    cost = np.full((n + m, m), infeasible)
    for j, inc in enumerate(pending):
        for i, amb in enumerate(free):
            route = routes.get((amb.id, inc.id))
            if route is not None:
                cost[i, j] = weights[j] * route.cost_min
        cost[n:, j] = unserved_cost[j]  # dummy "unserved" rows

    # 3. Solve, then translate the matching back into decisions.
    rows, cols = linear_sum_assignment(cost)
    row_for_col = {int(c): int(r) for r, c in zip(rows, cols)}
    served_by: dict[int, int] = {  # incident id -> ambulance id
        pending[j].id: free[row].id for j, row in row_for_col.items() if row < n
    }
    incident_of_ambulance = {amb_id: inc_id for inc_id, amb_id in served_by.items()}
    pending_by_id = {i.id: i for i in pending}

    decisions: list[DispatchDecision] = []
    for j, inc in enumerate(pending):
        header = (
            f"Simulation estimate (global optimum): incident {inc.id} "
            f"({inc.severity.name}, waited {inc.waiting_time(current_tick)} ticks)"
        )
        row = row_for_col[j]
        route = routes.get((free[row].id, inc.id)) if row < n else None
        if route is None:
            feasible_ids = [c.ambulance_id for c in candidates[j] if c.response_time_min is not None]
            reason = (
                _competition_reason(
                    inc, feasible_ids, incident_of_ambulance, pending_by_id, current_tick)
                if feasible_ids else "no feasible ambulance"
            )
            decisions.append(DispatchDecision(
                inc.id, None, None, None, candidates[j],
                f"{header} -> unserved: {reason}.",
            ))
            continue
        decisions.append(DispatchDecision(
            inc.id, free[row].id, route.cost_min, route, candidates[j],
            f"{header} -> ambulance {free[row].id}, ETA {route.cost_min:.2f} min.",
        ))
    return decisions


def _competition_reason(
    inc: Incident,
    feasible_ids: list[int],
    incident_of_ambulance: dict[int, int],
    pending_by_id: dict[int, Incident],
    current_tick: int,
) -> str:
    """Explain why an incident with feasible ambulances still went unserved."""
    rivals = sorted({
        incident_of_ambulance[a] for a in feasible_ids if a in incident_of_ambulance
    })
    ids = ", ".join(str(r) for r in rivals)
    mine = _priority(inc, current_tick)
    rival_keys = [_priority(pending_by_id[r], current_tick) for r in rivals]
    if rivals and all(k > mine for k in rival_keys):
        return f"every feasible ambulance is assigned to higher-priority incidents ({ids})"
    if rivals and all(k >= mine for k in rival_keys):
        return (
            "every feasible ambulance is assigned to incidents of equal or higher priority "
            f"({ids}); the global optimum serves those at lower total travel time"
        )
    return f"its feasible ambulances are committed to other incidents ({ids}) in the global optimum"
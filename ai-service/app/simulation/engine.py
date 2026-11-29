"""Deterministic tick-based emergency simulation.

One tick = `tick_minutes` simulated minutes (default 1). Per tick, in this order:
release due discharges -> generate incident -> change traffic -> expire stale incidents
-> dispatch (the configured policy) -> track busy time -> advance every mission.

Routes are fixed when a mission starts: traffic changes affect later dispatches but do
not reroute an ambulance already moving. All outputs are simulation estimates.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum

from app.algorithms.assignment import dispatch_optimal
from app.algorithms.astar import RouteStep
from app.algorithms.baselines import dispatch_nearest, dispatch_random
from app.algorithms.dispatch import apply_decisions, dispatch_baseline
from app.algorithms.hospital import release_bed, reserve_bed, select_hospital
from app.models.city_graph import CityGraph
from app.models.entities import (
    Ambulance, AmbulanceStatus, Capability, Hospital, Incident, IncidentStatus, Severity,
)
from app.simulation.events import SimEvent
from app.simulation.scenario import IncidentGenerator, TrafficModel

EPS = 1e-9
POLICIES = ("baseline", "optimal", "nearest", "random")


@dataclass
class SimulationConfig:
    seed: int = 0
    tick_minutes: float = 1.0
    incident_probability: float = 0.25
    traffic_change_probability: float = 0.3
    scene_service_min: float = 8.0
    handover_min: float = 5.0
    patient_stay_min: float = 60.0
    incident_timeout_ticks: int = 30
    policy: str = "baseline"

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if self.tick_minutes <= 0:
            raise ValueError("tick_minutes must be positive")
        for p in (self.incident_probability, self.traffic_change_probability):
            if not 0.0 <= p <= 1.0:
                raise ValueError("probabilities must be between 0 and 1")


class Phase(str, Enum):
    TO_INCIDENT = "TO_INCIDENT"
    ON_SCENE = "ON_SCENE"
    WAITING = "WAITING_FOR_HOSPITAL"
    TO_HOSPITAL = "TO_HOSPITAL"
    HANDOVER = "HANDOVER"


@dataclass
class Mission:
    ambulance_id: int
    incident_id: int
    phase: Phase = Phase.TO_INCIDENT
    steps: list[RouteStep] = field(default_factory=list)
    step_index: int = 0
    step_left: float = 0.0  # minutes left on the current road step
    timer_left: float = 0.0  # minutes left on scene / handover
    hospital_id: int | None = None

    def load_route(self, steps: list[RouteStep]) -> None:
        self.steps = list(steps)
        self.step_index = 0
        self.step_left = self.steps[0].minutes if self.steps else 0.0


class Simulation:
    def __init__(
        self,
        city: CityGraph,
        ambulances: list[Ambulance],
        hospitals: list[Hospital],
        config: SimulationConfig | None = None,
    ) -> None:
        self.city = city
        self.ambulances = ambulances
        self.hospitals = hospitals
        self.config = config or SimulationConfig()
        self.incidents: list[Incident] = []
        self.tick = 0
        self.events: list[SimEvent] = []
        self.missions: dict[int, Mission] = {}
        self.response_times_min: dict[int, float] = {}
        self.ambulance_distance_km: dict[int, float] = {a.id: 0.0 for a in ambulances}
        self.ambulance_busy_min: dict[int, float] = {a.id: 0.0 for a in ambulances}
        self._amb = {a.id: a for a in ambulances}
        self._inc: dict[int, Incident] = {}
        self._next_incident_id = 1
        self._discharges: list[tuple[float, int]] = []
        self._generator = IncidentGenerator(
            [n.id for n in city.nodes], self.config.seed, self.config.incident_probability)
        self._traffic = TrafficModel(self.config.seed + 1, self.config.traffic_change_probability)
        self._policy_rng = random.Random(self.config.seed + 2)  # used only by the random policy

    # ---- public API ---------------------------------------------------
    @property
    def time_min(self) -> float:
        return self.tick * self.config.tick_minutes

    def add_incident(
        self, node_id: int, severity: Severity, capability: Capability = Capability.GENERAL,
    ) -> Incident:
        try:
            self.city.node(node_id)
        except KeyError:
            raise ValueError(f"unknown node id {node_id}") from None
        inc = Incident(self._next_incident_id, node_id, severity, self.tick, capability)
        self._next_incident_id += 1
        self.incidents.append(inc)
        self._inc[inc.id] = inc
        self._log("incident_created", inc.id,
                  f"{severity.name} {capability.value} incident at node {node_id}")
        return inc

    def step(self) -> None:
        self._release_discharges()
        spec = self._generator.maybe_create()
        if spec is not None:
            self.add_incident(spec.node_id, spec.severity, spec.capability)
        change = self._traffic.maybe_change(self.city)
        if change is not None:
            self._log("traffic_changed", change[0], f"road {change[0]} traffic factor {change[1]}")
        self._expire_incidents()
        self._dispatch()
        for amb in self.ambulances:
            if amb.status != AmbulanceStatus.AVAILABLE:
                self.ambulance_busy_min[amb.id] += self.config.tick_minutes
        for amb_id in sorted(self.missions):
            self._advance(amb_id)
        self.tick += 1

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.step()

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for inc in self.incidents:
            counts[inc.status.value] = counts.get(inc.status.value, 0) + 1
        return counts

    # ---- tick phases --------------------------------------------------
    def _log(self, event_type: str, entity_id: int | None, detail: str, at: float | None = None) -> None:
        self.events.append(SimEvent(
            self.tick, self.time_min if at is None else at, event_type, entity_id, detail))

    def _release_discharges(self) -> None:
        due = sorted(d for d in self._discharges if d[0] <= self.time_min + EPS)
        self._discharges = [d for d in self._discharges if d[0] > self.time_min + EPS]
        for at, hospital_id in due:
            release_bed(hospital_id, self.hospitals)
            self._log("patient_discharged", hospital_id, f"hospital {hospital_id} bed released")

    def _expire_incidents(self) -> None:
        for inc in self.incidents:
            if (inc.status == IncidentStatus.PENDING
                    and inc.waiting_time(self.tick) > self.config.incident_timeout_ticks):
                inc.status = IncidentStatus.UNASSIGNED
                self._log("incident_unassigned", inc.id,
                          f"no ambulance within {self.config.incident_timeout_ticks} ticks")

    def _dispatch(self) -> None:
        if not any(i.status == IncidentStatus.PENDING for i in self.incidents):
            return
        args = (self.city, self.incidents, self.ambulances, self.tick)
        if self.config.policy == "baseline":
            decisions = dispatch_baseline(*args)
        elif self.config.policy == "optimal":
            decisions = dispatch_optimal(*args)
        elif self.config.policy == "nearest":
            decisions = dispatch_nearest(*args)
        else:
            decisions = dispatch_random(*args, self._policy_rng)
        apply_decisions(decisions, self.incidents, self.ambulances)
        for d in decisions:
            if d.ambulance_id is None or d.route is None:
                continue
            mission = Mission(d.ambulance_id, d.incident_id)
            mission.load_route(d.route.steps)
            self.missions[d.ambulance_id] = mission
            self._inc[d.incident_id].status = IncidentStatus.EN_ROUTE
            self._log("ambulance_dispatched", d.ambulance_id, d.explanation)

    # ---- mission movement ---------------------------------------------
    def _advance(self, amb_id: int) -> None:
        m = self.missions[amb_id]
        amb = self._amb[amb_id]
        inc = self._inc[m.incident_id]
        budget = self.config.tick_minutes
        clock = self.time_min
        while True:
            if m.phase in (Phase.TO_INCIDENT, Phase.TO_HOSPITAL):
                if m.step_index >= len(m.steps):
                    self._arrive(m, amb, inc, clock)
                    continue
                if budget <= EPS:
                    return
                step = m.steps[m.step_index]
                used = min(budget, m.step_left)
                m.step_left -= used
                budget -= used
                clock += used
                self.ambulance_distance_km[amb.id] += step.distance_km * used / step.minutes
                if m.step_left <= EPS:
                    amb.current_node_id = step.to_node
                    m.step_index += 1
                    if m.step_index < len(m.steps):
                        m.step_left = m.steps[m.step_index].minutes
            elif m.phase == Phase.WAITING:
                if self._start_transport(m, amb, inc, clock):
                    continue
                return
            else:  # ON_SCENE or HANDOVER
                used = min(budget, m.timer_left)
                m.timer_left -= used
                budget -= used
                clock += used
                if m.timer_left > EPS:
                    return
                if m.phase == Phase.ON_SCENE:
                    self._log("scene_complete", amb.id, f"incident {inc.id} treated on scene", clock)
                    m.phase = Phase.WAITING
                    continue
                self._complete(m, amb, inc, clock)
                return

    def _arrive(self, m: Mission, amb: Ambulance, inc: Incident, clock: float) -> None:
        if m.phase == Phase.TO_INCIDENT:
            amb.status = AmbulanceStatus.AT_INCIDENT
            inc.status = IncidentStatus.ARRIVED
            m.phase = Phase.ON_SCENE
            m.timer_left = self.config.scene_service_min
            response = clock - inc.created_at * self.config.tick_minutes
            self.response_times_min[inc.id] = response
            self._log("ambulance_arrived", amb.id,
                      f"incident {inc.id}, response {response:.2f} min", clock)
        else:  # arrived at hospital
            m.phase = Phase.HANDOVER
            m.timer_left = self.config.handover_min
            self._discharges.append((clock + self.config.patient_stay_min, m.hospital_id))
            self._log("hospital_arrival", amb.id,
                      f"incident {inc.id} patient at hospital {m.hospital_id}", clock)

    def _start_transport(self, m: Mission, amb: Ambulance, inc: Incident, clock: float) -> bool:
        decision = select_hospital(
            self.city, amb.current_node_id, inc.required_capability, self.hospitals)
        if decision.hospital_id is None or decision.route is None:
            return False
        reserve_bed(decision, self.hospitals)  # atomic: selection and reservation, no gap
        m.hospital_id = decision.hospital_id
        m.phase = Phase.TO_HOSPITAL
        m.load_route(decision.route.steps)
        amb.status = AmbulanceStatus.TO_HOSPITAL
        inc.status = IncidentStatus.TRANSPORTING
        self._log("transport_started", amb.id, decision.explanation, clock)
        return True

    def _complete(self, m: Mission, amb: Ambulance, inc: Incident, clock: float) -> None:
        amb.status = AmbulanceStatus.AVAILABLE
        amb.assigned_incident_id = None
        inc.status = IncidentStatus.RESOLVED
        del self.missions[amb.id]
        self._log("incident_resolved", inc.id, f"ambulance {amb.id} available again", clock)
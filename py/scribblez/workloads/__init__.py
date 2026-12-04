"""The workload registry: every kind of launchable work, declared once.

Each module in this package declares one workload as a WorkloadSpec (see
base.py for the contract). The registry must stay importable without torch or
the engine: heavy code is referenced by dotted path and imported only when it
runs.
"""

from scribblez.workloads import (
    blind_spots,
    deep_bot,
    match_arms,
    position_eval,
    rack_inference,
    value_net,
    value_net_hasty_rollouts,
)
from scribblez.workloads.base import (
    RoleSpec,
    SchedulerHooks,
    StatsSpec,
    WorkerContext,
    WorkloadSpec,
    resolve,
)

WORKLOADS = {
    spec.name: spec
    for spec in (
        position_eval.SPEC,
        match_arms.SPEC,
        blind_spots.SPEC,
        rack_inference.SPEC,
        value_net.SPEC,
        value_net_hasty_rollouts.SPEC,
        deep_bot.SPEC,
    )
}


def get(name: str) -> WorkloadSpec:
    assert name in WORKLOADS, f"unknown workload '{name}'"
    return WORKLOADS[name]


__all__ = [
    "WORKLOADS",
    "get",
    "resolve",
    "RoleSpec",
    "SchedulerHooks",
    "StatsSpec",
    "WorkerContext",
    "WorkloadSpec",
]

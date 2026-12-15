"""A multi-model trainer's units (deep_bot's four), built from the
tag's seeds (docs/plans/subtree_bot_generations.md, "Seeds and warm start").

A seed is a rolling checkpoint copied to seeds/<kind>.pt under the tag
(seeds.py): a standalone workload's, or a multi-model trainer's, which holds
every unit's model and config under its kind (unit_set.checkpoint_config).
The recorded config gives the unit's params, so the unit's architecture is
the seed's by construction, with the windows and the rows-clocks re-sized
from the tag's params: `<kind>_window`, `<kind>_turns_per_game`, `<kind>_lr`,
`games_per_generation`, `warmup_generations` and `averaging_generations`. The
models start from the seeds' weights with fresh optimizers.

The draw and action-value networks have no seed of their own: they take the
value network's. A multi-model trainer's checkpoint that holds such a unit
starts it from its own weights; any other seed gives it the value network's
shape and trunk under a new head (draw_net/unit.py, action_value/unit.py).
"""

from dataclasses import fields, replace
from pathlib import Path

import torch

from scribblez.action_value.unit import ActionValueParams, ActionValueUnit
from scribblez.deep_bot import ACTION, DRAW, RACK, VALUE
from scribblez.deep_bot.seeds import seed_path
from scribblez.draw_net.unit import DrawNetParams, DrawNetUnit
from scribblez.paths import TagPaths
from scribblez.rack_inference.unit import RackInferenceUnit
from scribblez.value_net.unit import ValueNetUnit
from scribblez.workloads.rack_inference import RackInferenceParams
from scribblez.workloads.value_net import ValueNetParams

# A game's eligible turns, for sizing a rows-clock when a unit trains them all.
TURNS_PER_GAME = 20

UNIT_CLASSES = {
    RACK: RackInferenceUnit,
    VALUE: ValueNetUnit,
    DRAW: DrawNetUnit,
    ACTION: ActionValueUnit,
}
PARAMS_CLASSES = {
    RACK: RackInferenceParams,
    VALUE: ValueNetParams,
    DRAW: DrawNetParams,
    ACTION: ActionValueParams,
}
# The seed each model starts from, by kind.
SEED_OF = {RACK: RACK, VALUE: VALUE, DRAW: VALUE, ACTION: VALUE}


def window(params, kind: str) -> int:
    """The generations `kind` trains over."""
    return getattr(params, f"{kind}_window")


def turns_per_game(params, kind: str) -> float:
    """About how many rows of a game `kind` trains: its turns per game, or
    with 0 every one it has, which for the action-value network are the
    labeled turns, self-play's test turns."""
    every = TURNS_PER_GAME * (params.prefilter_probability if kind == ACTION else 1)
    return getattr(params, f"{kind}_turns_per_game") or every


def rows_per_generation(params, kind: str) -> int:
    """About how many rows `kind` trains each generation, the unit of its
    rows-clock: every game of its window, at its turns per game."""
    return int(params.games_per_generation * window(params, kind) * turns_per_game(params, kind))


def unit_params(kind: str, seed_config: dict, params):
    """`kind`'s unit params: the seed's, with this tag's window, turns per
    game, learning rate and rows-clocks, and for the value network its share
    of belief-mode rows, which read the .belief sidecars the generators write,
    and its value loss and luck correction, which read the .luck sidecars."""
    cls = PARAMS_CLASSES[kind]
    seed = cls(**{f.name: seed_config[f.name] for f in fields(cls) if f.name in seed_config})
    rows = rows_per_generation(params, kind)
    changes = {
        "window": window(params, kind),
        "lr": getattr(params, f"{kind}_lr"),
        "lr_warmup_rows": params.warmup_generations * rows,
        "averaging_window_rows": params.averaging_generations * rows,
        "max_rows": -1,
        "turns_per_game": getattr(params, f"{kind}_turns_per_game"),
    }
    if kind == VALUE:
        changes["belief_fraction"] = params.value_belief_fraction
        changes["wld_loss"] = params.value_wld_loss
        changes["luck_weight"] = params.value_luck_weight
        changes["luck_source"] = params.value_luck_source
    return replace(seed, **changes)


def check_seed(unit, seed_config: dict, path: Path):
    """Refuse a seed written under other formats or leave values than this
    code's and this machine's."""
    current = unit.versions()
    for key in current:
        if seed_config.get(key) != current[key]:
            raise RuntimeError(
                f"{path} has {key}={seed_config.get(key)}, but this run has {current[key]}; "
                "seed the tag from a tag trained with this code"
            )


def holds(seed: dict, kind: str) -> bool:
    """Whether the loaded seed `seed` is a multi-model trainer's checkpoint
    with a `kind` unit."""
    return kind in seed["config"].get("units", {})


def seed_part(seed: dict, kind: str) -> tuple[dict, dict]:
    """`kind`'s config and weights in a loaded seed: all of a standalone
    workload's checkpoint, or the part of a multi-model trainer's under
    `kind`."""
    configs = seed["config"].get("units")
    if configs is None:
        return seed["config"], seed["model_state_dict"]
    prefix = f"{kind}."
    weights = {
        key.removeprefix(prefix): value
        for key, value in seed["model_state_dict"].items()
        if key.startswith(prefix)
    }
    return configs[kind], weights


def build_unit(kind: str, paths: TagPaths, params, device):
    """`kind`'s unit at its seed's weights, with a fresh optimizer; a draw or
    action-value network its seed does not hold, at the value network's
    trunk, a new action-value network's head of the tag's
    `action_head_layers`."""
    path = seed_path(paths, SEED_OF[kind])
    seed = torch.load(path, map_location=device, weights_only=False)
    new = SEED_OF[kind] != kind and not holds(seed, kind)
    config, weights = seed_part(seed, SEED_OF[kind] if new else kind)
    built = unit_params(kind, config, params)
    if new and kind == ACTION:
        built = replace(built, head_layers=params.action_head_layers)
    unit = UNIT_CLASSES[kind](built, device)
    check_seed(unit, config, path)
    if new:
        unit.model.load_value_trunk(weights)
    else:
        unit.model.load_state_dict(weights)
    return unit


def build_units(paths: TagPaths, params, device, kinds: tuple[str, ...]) -> dict:
    """The units of `kinds` at their seeds, by kind."""
    return {kind: build_unit(kind, paths, params, device) for kind in kinds}

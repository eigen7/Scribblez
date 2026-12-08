"""Data for match_arms' Arms tab table. Registered with the rest of the data
plane by api.make_app().

Routes (task + tag):
  /api/match_arms/arms  every declared arm in the experiment's order, each
                        with its finished result, its running tally while in
                        play, or neither yet
"""

from pathlib import Path

import tornado.web

from scribblez import params as params_mod
from scribblez import workloads
from scribblez.dashboard import db, tasks
from scribblez.paths import MATCH_ARMS, TagPaths
from scribblez.workloads.match_arms import parse_arms

# The columns an arm's result or running tally contributes to its table row.
_TALLY = ("games", "wins", "draws", "losses", "score", "ci_half_width", "elapsed_s")


def declared_arms(tag: str, mount_root: str) -> list[str]:
    """The names of a match_arms tag's arms, in its frozen params' order; none
    for a tag without a task.json (one the CLI ran)."""
    raw = tasks.read_params(workloads.get(MATCH_ARMS), tag, Path(mount_root))
    return [] if raw is None else [a.name for a in parse_arms(raw["arms"])]


def _arm_row(arm, done: dict | None, playing: dict | None) -> dict:
    """One table row. An arm with a match_arm row is done; one with only a
    tally is partway."""
    row = {"name": arm.name, "player_spec": arm.player_spec}
    if done is not None:
        return {**row, "status": "done", **{k: done[k] for k in _TALLY}}
    if playing is not None:
        tally = {k: playing[k] for k in (*_TALLY, "pairs_done", "pairs_total")}
        return {**row, "status": "partial", **tally}
    return {**row, "status": "pending"}


def arms_table(conn, params) -> dict:
    """The Arms tab table for a tag with frozen `params` and dashboard DB
    `conn` (None before the runner first writes one)."""
    done = {r["arm"]: r for r in db.read_all_match_arms(conn)} if conn else {}
    playing = db.read_match_arm_progress(conn) if conn else {}
    return {
        "opponent": params.opponent,
        "pairs_per_arm": params.pairs_per_arm,
        "arms": [
            _arm_row(a, done.get(a.name), playing.get(a.name)) for a in parse_arms(params.arms)
        ],
    }


class ArmsHandler(tornado.web.RequestHandler):
    def get(self):
        task, tag = self.get_query_argument("task"), self.get_query_argument("tag")
        mount_root = Path(self.settings["mount_root"])
        spec = workloads.get(task)
        raw = tasks.read_params(spec, tag, mount_root)
        if raw is None:
            self.set_status(404)
            self.write({"error": "unknown tag"})
            return
        params = params_mod.validate(spec.params_cls, raw)
        db_path = TagPaths(tag, task, mount_root).dashboard_db
        conn = db.connect(db_path) if db_path.is_file() else None
        try:
            self.write(arms_table(conn, params))
        finally:
            if conn is not None:
                conn.close()


ROUTES = [
    (r"/api/match_arms/arms", ArmsHandler),
]

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


CACHE_VERSION = 9
OBJECT_PLAN_REVISIONS = {
    "tissues": 2
}
CACHE_PATH = (
    Path.home()
    / ".cache"
    / "delilah_simple"
    / "successful_grasps.json"
)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(key): _json_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]

    return value


def _fingerprint_value(value):
    if isinstance(value, np.ndarray):
        return _fingerprint_value(value.tolist())

    if isinstance(value, np.generic):
        return _fingerprint_value(value.item())

    if isinstance(value, dict):
        return {
            str(key): _fingerprint_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(item) for item in value]

    if isinstance(value, float):
        return round(value, 6)

    return value


def scene_fingerprint(
    seed,
    objects,
    environment,
    object_states,
    object_name=None
):
    scene = {
        "version": CACHE_VERSION,
        "seed": seed,
        "objects": objects,
        "environment": environment,
        "object_states": object_states
    }

    if object_name in OBJECT_PLAN_REVISIONS:
        scene["planner_revision"] = (
            OBJECT_PLAN_REVISIONS[object_name]
        )

    encoded = json.dumps(
        _fingerprint_value(scene),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def load_cached_candidate(name, fingerprint, path=CACHE_PATH):
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        print(f"Warning: grasp cache unavailable: {error}")
        return None

    if not isinstance(cache, dict):
        print("Warning: grasp cache has an invalid format.")
        return None

    if cache.get("version") != CACHE_VERSION:
        return None

    plans = cache.get("plans")
    if not isinstance(plans, dict):
        return None

    object_plans = plans.get(name)
    if not isinstance(object_plans, dict):
        return None

    return object_plans.get(fingerprint)


def save_cached_candidate(
    name,
    fingerprint,
    candidate,
    path=CACHE_PATH
):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            cache = json.loads(
                path.read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            cache = {"version": CACHE_VERSION, "plans": {}}
        except json.JSONDecodeError:
            print("Warning: replacing invalid grasp cache.")
            cache = {"version": CACHE_VERSION, "plans": {}}

        if not isinstance(cache, dict) or cache.get("version") != CACHE_VERSION:
            cache = {"version": CACHE_VERSION, "plans": {}}

        plans = cache.setdefault("plans", {})
        if not isinstance(plans, dict):
            plans = {}
            cache["plans"] = plans

        if not isinstance(plans.get(name), dict):
            plans[name] = {}

        plans.setdefault(name, {})[fingerprint] = _json_value(
            candidate
        )

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f"{path.name}.",
                suffix=".tmp",
                delete=False
            ) as file:
                temporary_path = Path(file.name)
                json.dump(
                    cache,
                    file,
                    indent=2,
                    allow_nan=False
                )
                file.write("\n")

            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    except OSError as error:
        print(f"Warning: could not save successful grasp: {error}")

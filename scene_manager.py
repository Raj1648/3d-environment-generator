"""Project persistence: manifest, versions (undo/redo), operation log, and Blender sync bookkeeping."""
import copy, json, os, re, time
from pathlib import Path

import operations as ops_mod

# Changing these affects everything placed on the ground, so all objects are rebuilt (deterministic seeds).
GLOBAL_TYPES = {"terrain", "river", "lake", "road", "building"}  # building: it levels the ground under itself
# Vegetation avoids these, so vegetation is rebuilt when they change.
AVOIDED_TYPES = {"bridge", "cliff"}


def _write(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def diff_manifests(old, new):
    """Return (ids_to_rebuild, ids_to_remove) so Blender only touches what changed."""
    if old is None:
        return list(new["objects"]), []
    oo, no = old["objects"], new["objects"]
    removed = [i for i in oo if i not in no]
    changed = [i for i, o in no.items() if oo.get(i) != o]
    touched = {(no.get(i) or oo.get(i))["type"] for i in changed + removed}
    if old["scene"].get("season") != new["scene"].get("season") or touched & GLOBAL_TYPES:
        return list(no), removed
    if touched & AVOIDED_TYPES:
        changed += [i for i, o in no.items() if o["type"] == "forest" and i not in changed]
    return changed, removed


def safe_name(name):
    n = re.sub(r"[^A-Za-z0-9_\- ]", "", name).strip().replace(" ", "_")
    if not n:
        raise ValueError("Project name must contain letters or digits")
    return n[:60]


def list_projects(root):
    root = Path(root)
    return sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists()) if root.exists() else []


class Project:
    def __init__(self, path):
        self.path = Path(path)
        self.history_dir = self.path / "history"
        self.state = _read(self.path / "state.json")
        self.manifest = _read(self.path / "manifest.json")

    # ---- creation / loading ----
    @classmethod
    def create(cls, root, name):
        path = Path(root) / safe_name(name)
        if (path / "manifest.json").exists():
            raise FileExistsError(f"Project '{path.name}' already exists")
        (path / "history").mkdir(parents=True, exist_ok=True)
        (path / "exports").mkdir(exist_ok=True)
        m = ops_mod.empty_manifest(path.name)
        _write(path / "history" / "v0000.json", m)
        _write(path / "manifest.json", m)
        _write(path / "state.json", {"cursor": 0, "versions": [{"file": "v0000.json", "label": "Empty project",
                                                               "time": time.time()}]})
        return cls(path)

    @classmethod
    def open(cls, root, name):
        path = Path(root) / name
        if not (path / "manifest.json").exists():
            raise FileNotFoundError(f"Project '{name}' not found in {root}")
        return cls(path)

    # ---- editing ----
    @property
    def blend_path(self):
        return self.path / "scene.blend"

    def log(self, entry):
        with open(self.path / "ops.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(entry, time=time.time())) + "\n")

    def apply(self, ops, label="edit"):
        """Validate + apply ops, snapshot a new version, persist. Raises OpError and changes nothing on failure."""
        try:
            new, summary = ops_mod.apply_ops(self.manifest, ops)
        except ops_mod.OpError as e:
            self.log({"status": "rejected", "label": label, "ops": ops, "error": str(e)})
            raise
        self._commit(new, label)
        self.log({"status": "applied", "label": label, "ops": ops, "summary": summary})
        return summary

    def _commit(self, manifest, label):
        v = self.state["versions"][: self.state["cursor"] + 1]  # drop redo branch
        fname = f"v{len(v):04d}.json"
        v.append({"file": fname, "label": label, "time": time.time()})
        _write(self.history_dir / fname, manifest)
        self.state = {"cursor": len(v) - 1, "versions": v}
        self.manifest = manifest
        _write(self.path / "manifest.json", manifest)
        _write(self.path / "state.json", self.state)

    def can_undo(self):
        return self.state["cursor"] > 0

    def can_redo(self):
        return self.state["cursor"] < len(self.state["versions"]) - 1

    def _goto(self, cursor, why):
        self.manifest = _read(self.history_dir / self.state["versions"][cursor]["file"])
        self.state["cursor"] = cursor
        _write(self.path / "manifest.json", self.manifest)
        _write(self.path / "state.json", self.state)
        self.log({"status": why, "cursor": cursor})

    def undo(self):
        if not self.can_undo():
            raise ops_mod.OpError("Nothing to undo")
        self._goto(self.state["cursor"] - 1, "undo")

    def redo(self):
        if not self.can_redo():
            raise ops_mod.OpError("Nothing to redo")
        self._goto(self.state["cursor"] + 1, "redo")

    # ---- Blender sync ----
    def synced_manifest(self):
        p = self.path / "synced.json"
        return _read(p) if p.exists() and self.blend_path.exists() else None

    def is_synced(self):
        return self.synced_manifest() == self.manifest

    def sync(self, engine):
        """Bring scene.blend up to date by applying only the diff since the last successful sync."""
        old = self.synced_manifest()
        up, rm = diff_manifests(old, self.manifest)
        if old is not None and not up and not rm and old == self.manifest:
            return {"rebuilt": 0, "removed": 0}
        engine.sync(self.path, up, rm, self.manifest)
        _write(self.path / "synced.json", self.manifest)
        return {"rebuilt": len(up), "removed": len(rm)}

    def describe(self):
        return [{"id": o["id"], "type": o["type"], "name": o["name"], "collection": ops_mod.COLLECTION[o["type"]],
                 "position": o["position"] if not o["params"].get("points") else ops_mod.center(o)}
                for o in self.manifest["objects"].values()]

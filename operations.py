"""Operation schema, validator and applier. The LLM emits these dicts; it never emits code."""
import copy, math, random, uuid

OPS = {"CREATE_OBJECT", "DELETE_OBJECT", "UPDATE_OBJECT", "MOVE_OBJECT", "ROTATE_OBJECT", "SCALE_OBJECT",
       "REPLACE_OBJECT", "UPDATE_MATERIAL", "UPDATE_LIGHTING", "UPDATE_TERRAIN", "REGENERATE_OBJECT",
       "REGENERATE_REGION"}
SEED = ("int", 0, 999999)
SPECS = {
    "terrain": {"size": ("num", 40, 400), "height": ("num", 0, 40), "mountains": ("num", 0, 2),
                "ground": ("choice", ["grass", "dirt", "rock", "sand", "snow"]),
                "shape": ("choice", ["hills", "basin", "plains", "mountains", "island", "volcano"]),
                "water": ("choice", ["none", "ocean"]), "peak": ("num", 0, 4)},
    "forest": {"kind": ("choice", ["tree", "bush", "rock", "grass"]), "count": ("int", 0, 1500),
               "cx": ("num", -1000, 1000), "cy": ("num", -1000, 1000), "radius": ("num", 3, 400),
               "species": ("choice", ["pine", "broadleaf", "palm", "dead"]), "size": ("num", 0.2, 4),
               "max_height": ("num", 0, 200),
               "clear_around": ("clear",)},
    "building": {"style": ("choice", ["cabin", "house", "stone", "concrete", "ruin", "hut", "villa"]),
                 "width": ("num", 3, 60), "depth": ("num", 3, 60), "floors": ("int", 1, 8),
                 "broken_windows": ("num", 0, 1), "overgrown": ("num", 0, 1)},
    "road": {"points": ("points",), "width": ("num", 1, 20)},
    "river": {"points": ("points",), "width": ("num", 1, 60)},
    "lake": {"radius": ("num", 3, 150)},
    "bridge": {"length": ("num", 2, 100), "width": ("num", 1, 12)},
    "fence": {"points": ("points",), "height": ("num", 0.5, 3)},
    "cliff": {"width": ("num", 3, 100), "height": ("num", 2, 80), "depth": ("num", 2, 60)},
    "prop": {"kind": ("choice", ["barrel", "crate", "bench", "table", "chair", "lamp", "tent", "pool", "umbrella", "sunbed"]),
             "size": ("num", 0.3, 4)},
}
for _s in SPECS.values():
    _s["seed"] = SEED
DEFAULT_PARAMS = {
    "terrain": {"size": 160, "height": 8, "mountains": 1.0, "ground": "grass", "shape": "hills", "water": "none", "peak": 0},
    "forest": {"kind": "tree", "count": 100, "cx": 0, "cy": 0, "radius": 70, "species": "pine", "size": 1.0,
               "max_height": 200, "clear_around": []},
    "building": {"style": "cabin", "width": 8, "depth": 6, "floors": 1, "broken_windows": 0, "overgrown": 0},
    "road": {"points": [[-60, -20], [-20, -15], [0, -8]], "width": 4},
    "river": {"points": [[-80, 30], [0, 35], [80, 28]], "width": 8},
    "lake": {"radius": 15},
    "bridge": {"length": 14, "width": 3},
    "fence": {"points": [[-8, -8], [8, -8]], "height": 1.2},
    "cliff": {"width": 30, "height": 14, "depth": 8},
    "prop": {"kind": "crate", "size": 1.0},
}
COLLECTION = {"terrain": "Terrain", "forest": "Vegetation", "building": "Buildings", "road": "Environment",
              "river": "Environment", "lake": "Environment", "bridge": "Environment",
              "fence": "Environment", "cliff": "Environment", "prop": "Props"}
LIGHTING = ["day", "dawn", "sunset", "night", "overcast"]
SEASONS = ["summer", "autumn", "winter"]
POINT_TYPES = {"road", "river", "fence"}
LIM = 1000


class OpError(ValueError):
    pass


def new_id(existing):
    while True:
        i = "obj_" + uuid.uuid4().hex[:8]
        if i not in existing:
            return i


def empty_manifest(name="scene"):
    return {"schema": 1, "name": name, "scene": {"lighting": "day", "fog": 0.0, "season": "summer"},
            "objects": {}}


def center(o):
    pts = o["params"].get("points")
    if pts:
        return [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)]
    return list(o["position"])


def _num(v, lo, hi):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= hi


def _pt(p):
    return isinstance(p, (list, tuple)) and len(p) >= 2 and all(_num(c, -LIM, LIM) for c in p[:2])


def check_param(manifest, t, k, v):
    spec = SPECS[t].get(k)
    if spec is None:
        return f"'{k}' is not a valid parameter for {t} (valid: {sorted(SPECS[t])})"
    kind = spec[0]
    if kind == "num" and not _num(v, spec[1], spec[2]):
        return f"{t}.{k}={v!r} must be a number in [{spec[1]}, {spec[2]}]"
    if kind == "int" and not (_num(v, spec[1], spec[2]) and float(v).is_integer()):
        return f"{t}.{k}={v!r} must be an integer in [{spec[1]}, {spec[2]}]"
    if kind == "choice" and v not in spec[1]:
        return f"{t}.{k}={v!r} must be one of {spec[1]}"
    if kind == "points" and not (isinstance(v, list) and 2 <= len(v) <= 30 and all(_pt(p) for p in v)):
        return f"{t}.{k} must be a list of 2-30 [x, y] points within +-{LIM}"
    if kind == "clear":
        if not isinstance(v, list):
            return f"{t}.{k} must be a list of {{id, radius}}"
        for c in v:
            if not (isinstance(c, dict) and c.get("id") in manifest["objects"] and _num(c.get("radius"), 1, 300)):
                return f"{t}.{k} entry {c!r} must reference an existing object id with radius 1-300"
    return None


def _check_common(op, errs):
    if "position" in op and not _pt(op["position"]):
        errs.append("position must be [x, y] within limits")
    if "rotation_z" in op and not _num(op["rotation_z"], -3600, 3600):
        errs.append("rotation_z must be degrees in [-3600, 3600]")
    if "scale" in op and not _num(op["scale"], 0.1, 10):
        errs.append("scale must be in [0.1, 10]")
    if "name" in op and not (isinstance(op["name"], str) and 0 < len(op["name"]) <= 60):
        errs.append("name must be a string of 1-60 chars")
    m = op.get("material")
    if m is not None and not (isinstance(m, dict) and set(m) <= {"color"} and
                              (m.get("color") is None or (isinstance(m["color"], list) and len(m["color"]) == 3
                                                          and all(_num(c, 0, 1) for c in m["color"])))):
        errs.append("material must be {'color': [r, g, b]} with values 0-1")


def validate(manifest, ops):
    """Return a list of human-readable errors; an empty list means every op is safe to apply."""
    errs, objs = [], manifest["objects"]
    if not isinstance(ops, list):
        return ["operations must be a list"]
    for n, op in enumerate(ops, 1):
        e = []
        if not isinstance(op, dict) or op.get("op") not in OPS:
            errs.append(f"op #{n}: unknown operation {op.get('op') if isinstance(op, dict) else op!r}")
            continue
        kind, tgt = op["op"], op.get("target")
        needs_target = kind in {"DELETE_OBJECT", "UPDATE_OBJECT", "MOVE_OBJECT", "ROTATE_OBJECT", "SCALE_OBJECT",
                                "REPLACE_OBJECT", "REGENERATE_OBJECT"}
        if kind == "UPDATE_MATERIAL" and tgt != "all":
            needs_target = True
        if needs_target and tgt not in objs:
            e.append(f"target {tgt!r} does not exist")
        _check_common(op, e)
        typ = objs[tgt]["type"] if tgt in objs else None
        if kind == "CREATE_OBJECT":
            typ = op.get("type")
            if typ not in SPECS:
                e.append(f"type {typ!r} must be one of {sorted(SPECS)}")
            elif typ == "terrain" and any(o["type"] == "terrain" for o in objs.values()):
                e.append("a terrain already exists; use UPDATE_TERRAIN")
        if kind == "REPLACE_OBJECT" and op.get("new_type", typ) not in SPECS:
            e.append(f"new_type {op.get('new_type')!r} is invalid")
        if kind in {"CREATE_OBJECT", "UPDATE_OBJECT", "REPLACE_OBJECT", "UPDATE_TERRAIN"}:
            t = op.get("new_type", typ) if kind == "REPLACE_OBJECT" else typ
            if kind == "UPDATE_TERRAIN":
                t = "terrain"
                if not any(o["type"] == "terrain" for o in objs.values()):
                    e.append("no terrain exists")
            if t in SPECS:
                for k, v in (op.get("params") or {}).items():
                    r = check_param(manifest, t, k, v)
                    if r:
                        e.append(r)
        if kind == "MOVE_OBJECT":
            if "toward" in op:
                if op["toward"] not in objs:
                    e.append(f"toward {op['toward']!r} does not exist")
                if not _num(op.get("distance"), 0, 2000):
                    e.append("distance must be a number in [0, 2000]")
            elif "offset" in op:
                if not (isinstance(op["offset"], list) and len(op["offset"]) >= 2 and
                        all(_num(c, -2000, 2000) for c in op["offset"][:2])):
                    e.append("offset must be [dx, dy]")
            elif not _pt(op.get("position")):
                e.append("MOVE_OBJECT needs position, offset or toward+distance")
        if kind == "ROTATE_OBJECT" and not _num(op.get("rotation_z"), -3600, 3600):
            e.append("ROTATE_OBJECT needs rotation_z in degrees")
        if kind == "SCALE_OBJECT":
            if not _num(op.get("factor"), 0.1, 10):
                e.append("factor must be in [0.1, 10]")
            if op.get("what", "object") not in ("object", "width"):
                e.append("what must be 'object' or 'width'")
            if op.get("what") == "width" and typ is not None and "width" not in SPECS[typ]:
                e.append(f"{typ} has no width to scale")
        if kind == "UPDATE_MATERIAL":
            if "season" in op and op["season"] not in SEASONS:
                e.append(f"season must be one of {SEASONS}")
            if "ground" in op and op["ground"] not in SPECS["terrain"]["ground"][1]:
                e.append("invalid ground")
            if tgt == "all" and "material" in op:
                e.append("per-object color needs a specific target")
        if kind == "UPDATE_LIGHTING":
            if "preset" in op and op["preset"] not in LIGHTING:
                e.append(f"preset must be one of {LIGHTING}")
            if "fog" in op and not _num(op["fog"], 0, 1):
                e.append("fog must be in [0, 1]")
            if not ({"preset", "fog"} & set(op)):
                e.append("UPDATE_LIGHTING needs preset and/or fog")
        if kind == "REGENERATE_REGION" and not (_pt(op.get("center")) and _num(op.get("radius"), 1, 1000)):
            e.append("REGENERATE_REGION needs center [x, y] and radius")
        errs += [f"op #{n} {kind}: {x}" for x in e]
    return errs


def make_object(manifest, typ, name=None, position=None, params=None, rotation_z=0, scale=1, material=None):
    p = copy.deepcopy(DEFAULT_PARAMS[typ])
    p.update(copy.deepcopy(params or {}))
    p.setdefault("seed", random.randint(0, 999999))
    oid = new_id(manifest["objects"])
    n = sum(1 for o in manifest["objects"].values() if o["type"] == typ) + 1
    return {"id": oid, "type": typ, "name": name or f"{typ.title()} {n}", "position": list((position or [0, 0])[:2]),
            "rotation_z": rotation_z, "scale": scale, "params": p, "material": material or {}}


def _drop_refs(manifest, old, new=None):
    """Remove (or remap to `new`) clear_around references to a deleted/replaced object."""
    for o in manifest["objects"].values():
        ca = o["params"].get("clear_around")
        if ca:
            o["params"]["clear_around"] = [dict(c, id=new) if c["id"] == old else c for c in ca
                                           if c["id"] != old or new]


def apply_ops(manifest, ops):
    """Validate then apply all ops to a deep copy. Returns (new_manifest, summaries). All-or-nothing."""
    errs = validate(manifest, ops)
    if errs:
        raise OpError("; ".join(errs))
    m, out = copy.deepcopy(manifest), []
    objs = m["objects"]
    for op in ops:
        k, tgt = op["op"], op.get("target")
        o = objs.get(tgt)
        if k == "CREATE_OBJECT":
            n = make_object(m, op["type"], op.get("name"), op.get("position"), op.get("params"),
                            op.get("rotation_z", 0), op.get("scale", 1), op.get("material"))
            objs[n["id"]] = n
            out.append(f"Created {n['name']} ({n['id']})")
        elif k == "DELETE_OBJECT":
            del objs[tgt]
            _drop_refs(m, tgt)
            out.append(f"Deleted {o['name']} ({tgt})")
        elif k in ("UPDATE_OBJECT", "UPDATE_TERRAIN"):
            if k == "UPDATE_TERRAIN":
                o = next(x for x in objs.values() if x["type"] == "terrain")
            o["params"].update(copy.deepcopy(op.get("params") or {}))
            for f in ("name", "position", "rotation_z", "scale"):
                if f in op:
                    o[f] = list(op[f][:2]) if f == "position" else op[f]
            if "material" in op:
                o["material"] = op["material"]
            out.append(f"Updated {o['name']} ({o['id']})")
        elif k == "MOVE_OBJECT":
            cx, cy = center(o)
            if "toward" in op:
                tx, ty = center(objs[op["toward"]])
                dx, dy = cx - tx, cy - ty
                d = math.hypot(dx, dy) or 1.0
                nx, ny = tx + dx / d * op["distance"], ty + dy / d * op["distance"]
            elif "offset" in op:
                nx, ny = cx + op["offset"][0], cy + op["offset"][1]
            else:
                nx, ny = op["position"][:2]
            if o["params"].get("points"):
                o["params"]["points"] = [[p[0] + nx - cx, p[1] + ny - cy] for p in o["params"]["points"]]
            else:
                o["position"] = [nx, ny]
            out.append(f"Moved {o['name']} to ({nx:.1f}, {ny:.1f})")
        elif k == "ROTATE_OBJECT":
            o["rotation_z"] = op["rotation_z"]
            out.append(f"Rotated {o['name']} to {op['rotation_z']} deg")
        elif k == "SCALE_OBJECT":
            if op.get("what") == "width":
                lo, hi = SPECS[o["type"]]["width"][1:]
                o["params"]["width"] = min(hi, max(lo, o["params"]["width"] * op["factor"]))
            else:
                o["scale"] = min(10, max(0.1, o["scale"] * op["factor"]))
            out.append(f"Scaled {o['name']} x{op['factor']}")
        elif k == "REPLACE_OBJECT":
            t = op.get("new_type", o["type"])
            n = make_object(m, t, op.get("name"), o["position"], op.get("params"), o["rotation_z"], o["scale"],
                            o["material"])
            if t in POINT_TYPES and o["params"].get("points") and "points" not in (op.get("params") or {}):
                n["params"]["points"] = o["params"]["points"]
            del objs[tgt]
            objs[n["id"]] = n
            _drop_refs(m, tgt, n["id"])
            out.append(f"Replaced {o['name']} with {n['name']} ({n['id']})")
        elif k == "UPDATE_MATERIAL":
            if "season" in op:
                m["scene"]["season"] = op["season"]
            if "ground" in op:
                for x in objs.values():
                    if x["type"] == "terrain":
                        x["params"]["ground"] = op["ground"]
            if tgt != "all" and "material" in op:
                o["material"] = op["material"]
            out.append("Updated materials")
        elif k == "UPDATE_LIGHTING":
            for f in ("preset", "fog"):
                if f in op:
                    m["scene"]["lighting" if f == "preset" else "fog"] = op[f]
            out.append("Updated lighting")
        elif k == "REGENERATE_OBJECT":
            o["params"]["seed"] = random.randint(0, 999999)
            out.append(f"Regenerated {o['name']} ({tgt})")
        elif k == "REGENERATE_REGION":
            cx, cy = op["center"][:2]
            hit = [x for x in objs.values() if x["type"] != "terrain" and
                   math.hypot(center(x)[0] - cx, center(x)[1] - cy) <= op["radius"]]
            for x in hit:
                x["params"]["seed"] = random.randint(0, 999999)
            out.append(f"Regenerated {len(hit)} objects in region")
    return m, out

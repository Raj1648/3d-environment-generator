"""Turns prompts into validated operation lists. Local LLM (llama.cpp) first, deterministic rules as fallback."""
import json, math, random, re

import config, operations as O, procedural as P

_llm = {"path": None, "obj": None}

SYSTEM = """You plan edits for a 3D scene. Reply with ONE JSON object: {"ops": [ ... ]}. No prose, no code.
Operations (field "op"): CREATE_OBJECT{type,name?,position[x,y]?,rotation_z?,scale?,params?,material?}, DELETE_OBJECT{target},
UPDATE_OBJECT{target,params?,name?}, MOVE_OBJECT{target,position|offset[dx,dy]|toward,distance}, ROTATE_OBJECT{target,rotation_z},
SCALE_OBJECT{target,factor,what:"object"|"width"}, REPLACE_OBJECT{target,new_type?,params}, UPDATE_MATERIAL{target:id|"all",season?,ground?},
UPDATE_LIGHTING{preset?,fog?}, UPDATE_TERRAIN{params}, REGENERATE_OBJECT{target}, REGENERATE_REGION{center,radius}.
"target" must be an id from the scene list. Object types and parameters: %s
lighting presets: %s; seasons: %s. Units are metres; the world is centred on (0,0). Vegetation is type "forest" with
params kind(tree|bush|rock|grass), count, cx, cy, radius, species; to clear vegetation near an object use
UPDATE_OBJECT params.clear_around=[{"id":<object id>,"radius":<m>}]. Change only what is asked.
Terrain shapes: hills (default rolling), basin (hills ringing a flat centre), plains, mountains, island, volcano (island with a
cone+crater at the centre). For island/volcano always set water="ocean". An island with a central mountain: shape
island with peak 2-3 (peak multiplies height; 0 = flat-topped island). Island land reaches about 0.27*size from the centre,
beaches are ~0.22-0.27*size out; keep buildings/props within 0.25*size of the centre. Tree species: pine, broadleaf, palm, dead.
Building styles: cabin, house, stone, concrete, ruin, hut (thatched bungalow), villa (modern white resort building).
Props: barrel, crate, bench, table, chair, lamp, tent, pool, umbrella, sunbed. Fog is 0 unless the user asks for it.
Example, "tropical island with a resort": {"ops":[{"op":"CREATE_OBJECT","type":"terrain","params":{"size":240,"height":8,
"shape":"island","water":"ocean"}},{"op":"CREATE_OBJECT","type":"forest","params":{"kind":"tree","species":"palm","count":150,
"radius":70}},{"op":"CREATE_OBJECT","type":"building","position":[0,-45],"params":{"style":"villa","width":20,"depth":11,
"floors":2}},{"op":"CREATE_OBJECT","type":"prop","position":[0,-58],"params":{"kind":"pool"}}]}"""


def _llm_obj(settings):
    path = config.find_model(settings)
    if not path:
        return None
    if _llm["path"] != path:
        try:
            from llama_cpp import Llama
            _llm["obj"] = Llama(model_path=path, n_ctx=settings["n_ctx"], n_gpu_layers=settings["n_gpu_layers"],
                                verbose=False)
        except Exception:
            _llm["obj"] = None
        _llm["path"] = path
    return _llm["obj"]


def describe(manifest):
    rows = []
    for o in manifest["objects"].values():
        keep = {k: v for k, v in o["params"].items() if k not in ("seed", "clear_around")}
        rows.append({"id": o["id"], "type": o["type"], "name": o["name"], "position": [round(c) for c in O.center(o)],
                     "params": keep})
    return {"scene": manifest["scene"], "objects": rows}


def _extract(text):
    text = text.strip()
    a, b = text.find("{"), text.rfind("}")
    data = json.loads(text[a:b + 1])
    return data["ops"] if isinstance(data, dict) and "ops" in data else data


def llm_plan(user_text, manifest, settings):
    """Returns (ops, note) or (None, reason). Retries malformed/invalid output a limited number of times."""
    llm = _llm_obj(settings)
    if llm is None:
        return None, "no local model available"
    sysmsg = SYSTEM % (json.dumps({t: {k: v[1:] if v[0] in ("num", "int", "choice") else v[0]
                                       for k, v in s.items()} for t, s in O.SPECS.items()}), O.LIGHTING, O.SEASONS)
    msgs = [{"role": "system", "content": sysmsg},
            {"role": "user", "content": f"Scene: {json.dumps(describe(manifest))}\nRequest: {user_text}"}]
    err = ""
    for attempt in range(settings["llm_retries"] + 1):
        try:
            out = llm.create_chat_completion(messages=msgs, temperature=0.2, max_tokens=1500,
                                             response_format={"type": "json_object"})
            text = out["choices"][0]["message"]["content"]
            ops = _extract(text)
            errs = O.validate(manifest, ops)
            if not errs:
                return ops, f"LLM ({attempt + 1} attempt(s))"
            err = "; ".join(errs[:5])
        except Exception as e:
            err, text = f"invalid JSON: {e}", ""
        msgs += [{"role": "assistant", "content": text or "{}"},
                 {"role": "user", "content": f"That was rejected: {err}. Return corrected JSON only."}]
    return None, f"LLM output rejected after retries ({err})"

# ---------------------------------------------------------------- deterministic fallback
def _has(t, *words):
    return any(re.search(r"\b" + w, t) for w in words)


def _word(t, *words):
    """Whole-word match (optional plural s): 'peak' matches 'peaks' but not 'peaked'."""
    return any(re.search(r"\b" + w + r"s?\b", t) for w in words)


# nouns the built-in generators cannot make; the user is told instead of the request being silently dropped
UNSUPPORTED = ("lighthouse", "dock", "pier", "jetty", "boat", "ship", "spaceship", "car", "truck", "vehicle", "plane",
               "airplane", "city", "skyscraper", "statue", "windmill", "waterfall", "fountain", "cactus", "flower",
               "animal", "horse", "person", "people", "dragon", "castle wall", "swamp", "mars", "moon base")


def unsupported_in(text):
    t = text.lower()
    return [w for w in UNSUPPORTED if re.search(r"\b" + w + r"(e?s)?\b", t)]


def fallback_create(prompt, style="", complexity="medium", size=None, height=None):
    t = (prompt + " " + style).lower()
    mult = {"low": .5, "medium": 1, "high": 1.8}.get(complexity, 1)
    if _has(t, "volcan", "island", "tropic", "beach", "atoll", "lagoon", "archipel", "ocean", "coast") or _word(t, "sea"):
        return fallback_island(t, mult, size, height)
    S = size or {"low": 100, "medium": 160, "high": 240}.get(complexity, 160)
    shape = "basin" if _has(t, "valley", "basin", "surrounded", "surrounding", "crater") else \
        "mountains" if (_has(t, "mountain", "alpine", "cliffs") or _word(t, "peak", "range")) and not _has(t, "hills") else \
        "plains" if _has(t, "flat", "plain", "desert", "farm", "field", "meadow", "prairie", "savanna", "steppe") else "hills"
    mount = 1.4 if _has(t, "high mountain", "tall", "towering") else .9
    ground = "sand" if _has(t, "desert", "dune") else ("snow" if _has(t, "snow", "winter", "arctic") else "grass")
    ops = [{"op": "CREATE_OBJECT", "type": "terrain", "params": {"size": S, "height": height or 8, "mountains": mount,
                                                                  "ground": ground, "shape": shape}}]
    ruined = _has(t, "abandon", "ruin", "derelict", "broken", "overgrown")
    bstyle = "villa" if _has(t, "villa", "modern", "luxury", "resort", "hotel") else "hut" if _has(t, "hut", "bungalow", "thatch") else \
        "concrete" if _has(t, "concrete", "facility", "research", "bunker", "lab", "industrial") else \
        "stone" if _has(t, "stone", "castle", "medieval", "tower", "fort", "church") else "house" if _has(t, "house", "village", "farm") else "cabin"
    nature_only = _has(t, "forest", "tree", "wood", "mountain", "river", "lake", "field", "meadow", "desert", "plain",
                       "empty", "valley", "canyon", "cliff", "jungle", "hill", "snow", "stream")
    if _has(t, "building", "house", "cabin", "facility", "lab", "bunker", "castle", "village", "farm", "hut", "base",
            "station", "barn", "tower", "lodge", "villa", "resort", "hotel", "shack", "church", "warehouse", "factory",
            "school", "tavern", "mill", "fort") or not nature_only:
        p = {"style": bstyle, "width": 16 if bstyle == "concrete" else 8, "depth": 10 if bstyle == "concrete" else 6,
             "floors": 2 if bstyle == "concrete" else 1}
        if ruined:
            p.update(broken_windows=.7, overgrown=.8)
        ops.append({"op": "CREATE_OBJECT", "type": "building", "position": [0, 0], "params": p,
                    "name": "Research Facility" if bstyle == "concrete" else f"{bstyle.title()} Building"})
        if _has(t, "village", "town") and mult >= 1:
            for i, pos in enumerate(([25, 8], [-22, 14], [18, -22])):
                ops.append({"op": "CREATE_OBJECT", "type": "building", "position": pos, "rotation_z": i * 40,
                            "params": {"style": "house" if i else "cabin", "width": 7, "depth": 6}})
    dense = _has(t, "dense", "thick", "jungle")
    if _has(t, "forest", "tree", "wood", "jungle", "vegetation") or not _has(t, "desert"):
        n = int((650 if dense else 80 if _has(t, "sparse") else 280) * mult * (S / 160) ** 2)
        if _has(t, "desert", "dune"):
            n = min(n, int(30 * mult))
        ops.append({"op": "CREATE_OBJECT", "type": "forest", "name": "Trees",
                    "params": {"kind": "tree", "count": min(1500, n), "radius": S * .46,
                               "species": "palm" if _has(t, "palm") else "pine" if _has(t, "pine", "conifer", "forest") else "broadleaf"}})
        ops.append({"op": "CREATE_OBJECT", "type": "forest", "name": "Bushes",
                    "params": {"kind": "bush", "count": min(1500, int(120 * mult)), "radius": S * .45}})
    if _has(t, "overgrown", "grass", "meadow", "field") or ruined:
        ops.append({"op": "CREATE_OBJECT", "type": "forest", "name": "Grass",
                    "params": {"kind": "grass", "count": min(1500, int(500 * mult)), "radius": S * .35}})
    ops.append({"op": "CREATE_OBJECT", "type": "forest", "name": "Rocks",
                "params": {"kind": "rock", "count": int(40 * mult), "radius": S * .45}})
    if _has(t, "road", "path", "street", "track"):
        ops.append({"op": "CREATE_OBJECT", "type": "road", "name": "Road",
                    "params": {"points": [[-S * .48, -S * .22], [-S * .2, -S * .12], [-S * .05, -14], [0, -9]],
                               "width": 4}})
    river = _has(t, "river", "stream", "creek")
    if river:
        ops.append({"op": "CREATE_OBJECT", "type": "river", "name": "River",
                    "params": {"points": [[-S * .5, S * .22], [-S * .15, S * .2], [S * .15, S * .26], [S * .5, S * .2]],
                               "width": 8}})
    if _has(t, "lake", "pond"):
        ops.append({"op": "CREATE_OBJECT", "type": "lake", "name": "Lake", "position": [S * .22, -S * .22],
                    "params": {"radius": 14}})
    if river and _has(t, "bridge"):
        ops.append({"op": "CREATE_OBJECT", "type": "bridge", "position": [-S * .15 + 8, S * .2 + 2],
                    "rotation_z": 90, "params": {"length": 14}})
    if _has(t, "fence", "wall"):
        ops.append({"op": "CREATE_OBJECT", "type": "fence",
                    "params": {"points": [[-14, -12], [14, -12], [14, 12], [-14, 12], [-14, -12]]}})
    if _has(t, "cliff"):
        ops.append({"op": "CREATE_OBJECT", "type": "cliff", "position": [-S * .35, S * .3], "rotation_z": 20})
    placed = 0
    for w, kind in (("tent", "tent"), ("barrel", "barrel"), ("crate", "crate"), ("bench", "bench"), ("table", "table"),
                    ("chair", "chair"), ("lamp", "lamp"), ("pool", "pool"), ("umbrella", "umbrella"),
                    ("sunbed", "sunbed"), ("lounger", "sunbed")):
        if _word(t, w):
            for i in range(3 if re.search(r"\b" + w + r"s\b", t) else 1):
                ang, r = math.radians(-60 - placed * 47), (15 if kind == "pool" else 11) + 3 * i
                ops.append({"op": "CREATE_OBJECT", "type": "prop", "position": [round(r * math.cos(ang), 1), round(r * math.sin(ang), 1)],
                            "params": {"kind": kind}})
                placed += 1
    if not placed and (_has(t, "prop", "camp", "furniture") or ruined):
        ops += [{"op": "CREATE_OBJECT", "type": "prop", "position": [6, -9], "params": {"kind": "barrel"}},
                {"op": "CREATE_OBJECT", "type": "prop", "position": [-6, -10], "params": {"kind": "crate"}}]
    pre = "sunset" if _has(t, "sunset", "dusk", "golden") else "night" if _has(t, "night", "moon") else \
        "dawn" if _has(t, "dawn", "sunrise") else "overcast" if _has(t, "overcast", "gloomy", "cloud", "abandon") else "day"
    ops.append({"op": "UPDATE_LIGHTING", "preset": pre,
                "fog": .35 if _has(t, "fog", "mist", "atmospher", "haze") else 0.0})
    if _has(t, "winter", "snow"):
        ops.append({"op": "UPDATE_MATERIAL", "target": "all", "season": "winter"})
    elif _has(t, "autumn", "fall"):
        ops.append({"op": "UPDATE_MATERIAL", "target": "all", "season": "autumn"})
    return ops


def _inland(H, x, y, min_z=1.0):
    """Move (x, y) toward the island centre until it is on dry land."""
    for _ in range(80):
        if H(x, y) >= min_z:
            break
        d = math.hypot(x, y) or 1.0
        x, y = x - x / d * 2, y - y / d * 2
    return x, y


def _land_at(H, angle_deg, lo, hi, S):
    """Outermost point along a compass direction whose terrain height is in [lo, hi] (beach, low ground...)."""
    a = math.radians(angle_deg)
    for r in range(int(S * .48), 2, -1):
        x, y = r * math.cos(a), r * math.sin(a)
        if lo <= H(x, y) <= hi:
            return x, y
    return None


def fallback_island(t, mult, size, height):
    volcano = _has(t, "volcan")
    mountain = not volcano and (_has(t, "mountain", "summit") or _word(t, "peak"))
    S = max(size or 240, 200)
    ops = [{"op": "CREATE_OBJECT", "type": "terrain", "name": "Volcanic Island" if volcano else "Island",
            "params": {"size": S, "height": height or 8, "shape": "volcano" if volcano else "island", "water": "ocean",
                       "ground": "grass", "mountains": 1.0, "seed": random.randint(1, 999999),
                       "peak": 2.6 if mountain else 0}}]
    H = P.make_height_fn(O.apply_ops(O.empty_manifest(), ops)[0])  # same seed as the real terrain -> real heights
    c = lambda typ, pos, params, name=None, rot=0: {"op": "CREATE_OBJECT", "type": typ, "position": [round(pos[0], 1), round(pos[1], 1)],
                                                    "params": params, "rotation_z": rot, **({"name": name} if name else {})}
    resort = _has(t, "resort", "hotel", "villa", "lodge")
    if resort:  # main building well inland, pool between it and the beach, bungalows spaced along the shore
        px, py = _land_at(H, -90, 1.6, 2.2, S) or (0, -S * .25)
        d = math.hypot(px, py) or 1.0
        mx, my = px * (1 - 14 / d), py * (1 - 14 / d)  # main building 14 m inland of the pool, same bearing
        ops.append(c("building", (mx, my), {"style": "villa", "width": 20, "depth": 11, "floors": 2}, "Resort Main Building"))
        ops.append(c("prop", (px, py), {"kind": "pool"}, "Swimming Pool"))
        for dx in (-6, 6):
            ops.append(c("prop", (px + dx, py - 4), {"kind": "sunbed"}))
        for i, ang in enumerate((-155, -125, -55, -25)):
            b = _land_at(H, ang, 2.0, 3.2, S)
            if b:
                ops.append(c("building", b, {"style": "hut", "width": 7, "depth": 6}, f"Bungalow {i + 1}", rot=ang + 90))
        for ang in (-115, -90, -65):
            b = _land_at(H, ang, .5, .9, S)
            if b:
                ops += [c("prop", b, {"kind": "umbrella"}), c("prop", (b[0] + 1.8, b[1]), {"kind": "sunbed"}, rot=90)]
        if _has(t, "road", "path"):
            ops.append({"op": "CREATE_OBJECT", "type": "road", "name": "Resort Path",
                        "params": {"points": [[mx, my + 8], [mx * .5, my * .4], [0, my * .1]], "width": 3}})
    elif _has(t, "hut", "bungalow", "village", "tiki", "cabin", "house"):
        many = _has(t, "village", "huts", "bungalows", "cabins", "houses")
        style = "cabin" if _has(t, "cabin") else "house" if _has(t, "house") and not _has(t, "hut", "bungalow") else "hut"
        on_beach = _has(t, "beach", "shore", "coast", "edge", "sand")
        lo, hi = (.5, .9) if on_beach else (1.8, 3.0)
        for i, ang in enumerate((-90, -135, -45, 10) if many else (-90,)):
            b = _land_at(H, ang, lo, hi, S) or _land_at(H, ang, 1.0, 2.0, S)
            if b:
                ops.append(c("building", b, {"style": style, "width": 8, "depth": 6},
                             f"{style.title()} {i + 1}" if many else f"{style.title()}", rot=ang + 90))
    f = lambda name, p: {"op": "CREATE_OBJECT", "type": "forest", "name": name, "params": p}
    ops += [f("Palm Trees", {"kind": "tree", "species": "palm", "count": min(1500, int(170 * mult)), "radius": S * .3,
                             "max_height": 3.2}),
            f("Bushes", {"kind": "bush", "count": int(160 * mult), "radius": S * .3}),
            f("Rocks", {"kind": "rock", "count": int(50 * mult), "radius": S * .3}),
            f("Grass", {"kind": "grass", "count": min(1500, int(250 * mult)), "radius": S * .28})]
    if volcano or _has(t, "jungle", "forest", "dense"):
        ops.insert(-4 + 1, f("Jungle Trees", {"kind": "tree", "species": "broadleaf", "count": min(1500, int(230 * mult)),
                                              "radius": S * .24, "max_height": 7 if volcano else 14}))
    pre = "sunset" if _has(t, "sunset", "dusk", "golden") else "night" if _has(t, "night", "moon") else \
        "dawn" if _has(t, "dawn", "sunrise") else "day"
    ops.append({"op": "UPDATE_LIGHTING", "preset": pre, "fog": .3 if _has(t, "fog", "mist", "haze", "atmospher") else 0.0})
    return ops


def snap_to_land(ops, manifest):
    """The LLM can't see terrain heights: move buildings/props it placed in the sea onto dry land."""
    ter = next((o for o in ops if isinstance(o, dict) and o.get("op") == "CREATE_OBJECT" and o.get("type") == "terrain"), None)
    if ter is not None:
        ter.setdefault("params", {}).setdefault("seed", random.randint(1, 999999))
        tm = O.apply_ops(O.empty_manifest(), [ter])[0]
    else:
        tm = manifest
    t = next((o for o in tm["objects"].values() if o["type"] == "terrain"), None)
    if not t or t["params"].get("water") != "ocean":
        return ops
    H = P.make_height_fn(tm)
    for o in ops:
        if o.get("op") == "CREATE_OBJECT" and o.get("type") in ("building", "prop") and o.get("position"):
            o["position"] = list(_inland(H, o["position"][0], o["position"][1], 0.8))
    return ops


STYLE_WORDS = {"cabin": ("building", "cabin"), "wooden": ("building", "cabin"), "stone": ("building", "stone"),
               "concrete": ("building", "concrete"), "facility": ("building", "concrete"),
               "house": ("building", None), "building": ("building", None), "ruin": ("building", "ruin"),
               "villa": ("building", "villa"), "resort": ("building", "villa"), "hut": ("building", "hut"),
               "bungalow": ("building", "hut")}
TYPE_WORDS = {"tree": ("forest", "tree"), "bush": ("forest", "bush"), "rock": ("forest", "rock"),
              "grass": ("forest", "grass"), "river": ("river", None), "stream": ("river", None), "road": ("road", None),
              "bridge": ("bridge", None), "fence": ("fence", None), "cliff": ("cliff", None), "lake": ("lake", None),
              "mountain": ("terrain", None), "terrain": ("terrain", None), "barrel": ("prop", "barrel"),
              "crate": ("prop", "crate"), "table": ("prop", "table"), "chair": ("prop", "chair"),
              "bench": ("prop", "bench"), "lamp": ("prop", "lamp"), "tent": ("prop", "tent"), "palm": ("forest", "tree"),
              "pool": ("prop", "pool"), "umbrella": ("prop", "umbrella"), "sunbed": ("prop", "sunbed")}


def find(manifest, text, selected=None):
    """Objects in the scene that a phrase refers to (by type/style/kind words or name)."""
    t = text.lower()
    hits = []
    for w, (typ, sub) in {**STYLE_WORDS, **TYPE_WORDS}.items():
        if re.search(r"\b" + w, t):
            for o in manifest["objects"].values():
                p = o["params"]
                if o["type"] == typ and (sub is None or sub in (p.get("style"), p.get("kind"))) and o not in hits:
                    hits.append(o)
    for o in manifest["objects"].values():
        if o["name"].lower() in t and o not in hits:
            hits.append(o)
    if not hits and selected in manifest["objects"] and re.search(r"\b(selected|this|it)\b", t):
        hits = [manifest["objects"][selected]]
    return hits


def fallback_edit(text, manifest, selected=None):
    t = text.lower().strip().rstrip(".")
    objs = manifest["objects"]
    ops, first = [], (lambda xs: xs[0] if xs else None)
    # lighting / season / fog
    for w, pre in (("sunset", "sunset"), ("dusk", "sunset"), ("night", "night"), ("dawn", "dawn"),
                   ("sunrise", "dawn"), ("overcast", "overcast"), ("daylight", "day"), ("midday", "day")):
        if _has(t, w) and _has(t, "light", "look", "make", "set", "turn"):
            ops.append({"op": "UPDATE_LIGHTING", "preset": pre})
            break
    if _has(t, "fog", "mist"):
        f = manifest["scene"]["fog"]
        ops.append({"op": "UPDATE_LIGHTING", "fog": 0 if _has(t, "remove", "no ", "clear", "without") else
                    min(1, f * 2 + .1) if not _has(t, "less", "reduce", "lighter") else f / 2})
    for w, s in (("winter", "winter"), ("snow", "winter"), ("autumn", "autumn"), ("fall", "autumn"),
                 ("summer", "summer")):
        if _has(t, w) and not ops and _has(t, "look", "make", "turn", "season", "environment"):
            ops.append({"op": "UPDATE_MATERIAL", "target": "all", "season": s})
            break
    if ops:
        return ops
    m = re.match(r"(?:please )?(?:remove|delete|clear|get rid of) (?:all )?(?:the )?(.+?)(?: (?:around|near|next to|close to|by) (?:the )?(.+))?$", t)
    if m:
        what = find(manifest, m.group(1), selected)
        if m.group(2):
            near = first(find(manifest, m.group(2), selected))
            if near and what:
                return [{"op": "UPDATE_OBJECT", "target": o["id"], "params": {"clear_around": [
                    {"id": near["id"], "radius": 25}]}} for o in what if o["type"] == "forest"]
        if what:
            return [{"op": "DELETE_OBJECT", "target": o["id"]} for o in what]
    m = re.search(r"(?:replace|swap) (?:the )?(.+?) (?:with|by|for) (?:a |an |the )?(.+)", t)
    if m:
        old, new = first(find(manifest, m.group(1), selected)), m.group(2)
        if old:
            for w, (typ, sub) in {**STYLE_WORDS, **TYPE_WORDS}.items():
                if re.search(r"\b" + w, new) and sub:
                    key = "style" if typ == "building" else "kind"
                    return [{"op": "REPLACE_OBJECT", "target": old["id"], "new_type": typ, "params": {key: sub}}]
    m = re.search(r"move (?:the )?(.+?) (closer|nearer|further|farther|away) (?:to|from) (?:the )?(.+)", t)
    if m:
        a, b = first(find(manifest, m.group(1), selected)), first(find(manifest, m.group(3), selected))
        if a and b:
            (ax, ay), (bx, by) = O.center(a), O.center(b)
            d = math.hypot(ax - bx, ay - by)
            return [{"op": "MOVE_OBJECT", "target": a["id"], "toward": b["id"],
                     "distance": max(5, d * .5) if m.group(2) in ("closer", "nearer") else min(2000, d * 1.5 + 10)}]
    if _has(t, "bridge") and _has(t, "add", "build", "create", "put"):
        riv = first([o for o in objs.values() if o["type"] == "river"])
        if riv:
            pts = riv["params"]["points"]
            i = len(pts) // 2
            (ax, ay), (bx, by) = pts[i - 1], pts[i]
            ang = math.degrees(math.atan2(by - ay, bx - ax)) + 90
            return [{"op": "CREATE_OBJECT", "type": "bridge", "position": [(ax + bx) / 2, (ay + by) / 2],
                     "rotation_z": ang, "params": {"length": riv["params"]["width"] * 1.8 + 4}}]
    m = re.search(r"(?:make|set) (?:the )?(.+?) (twice as (?:wide|big|large|tall|high)|(\d+(?:\.\d+)?) times as (?:wide|big|large)|wider|narrower|half as wide|bigger|larger|smaller|taller|shorter)", t)
    if m:
        tgt, how = first(find(manifest, m.group(1), selected)), m.group(2)
        f = 2.0 if how.startswith("twice") else float(m.group(3)) if m.group(3) else 0.5 if how in ("narrower", "smaller", "shorter") or "half" in how else 1.5
        if tgt:
            return [{"op": "SCALE_OBJECT", "target": tgt["id"], "factor": f,
                     "what": "width" if "width" in O.SPECS[tgt["type"]] and ("wide" in how or how == "narrower") else "object"}]
    if _has(t, "regenerate", "redo", "reroll"):
        tgts = find(manifest, t, selected)
        if tgts:
            return [{"op": "REGENERATE_OBJECT", "target": o["id"]} for o in tgts]
    m = re.search(r"add (?:(?:a|an|some|\d+) )?(?:more )?(\d+)? ?(palm trees?|palms?|trees?|bushes|rocks?|grass)", t)
    if m:
        n = int(m.group(1) or 40)
        kind = {"t": "tree", "p": "tree", "b": "bush", "r": "rock", "g": "grass"}[m.group(2)[0]]
        extra = {"species": "palm"} if m.group(2).startswith("palm") else {}
        return [{"op": "CREATE_OBJECT", "type": "forest", "params": dict(kind=kind, count=min(1500, n), **extra)}]
    m = re.search(r"add (?:a |an )?(cabin|house|villa|hut|bungalow|stone building|concrete building|barrel|crate|table|chair|bench|lamp|tent|fence|cliff|pool|umbrella|sunbed)", t)
    if m:
        w = m.group(1)
        typ, sub = (STYLE_WORDS.get(w.split()[0]) or TYPE_WORDS[w])
        return [{"op": "CREATE_OBJECT", "type": typ, "position": [15, -15],
                 "params": ({"style": sub} if typ == "building" else {"kind": sub} if typ == "prop" else {}) if sub else {}}]
    return []


def plan(user_text, manifest, settings, create=False, **create_opts):
    """Returns (ops, source, note). Always validated; falls back to rules when the LLM is unavailable/invalid."""
    note = ""
    if settings.get("model_path") or config.find_model(settings):
        ops, note = llm_plan(user_text, manifest, settings)
        if ops is not None:
            ops = snap_to_land(ops, manifest)
            if create and not any(o.get("type") == "terrain" for o in ops if o.get("op") == "CREATE_OBJECT"):
                ops.insert(0, {"op": "CREATE_OBJECT", "type": "terrain"})
            return ops, "llm", note + _unsupported_note(user_text)
    else:
        note = "no local model configured"
    ops = fallback_create(user_text, **create_opts) if create else fallback_edit(user_text, manifest,
                                                                                  create_opts.get("selected"))
    return ops, "rules", f"Rule-based planner used ({note})" + _unsupported_note(user_text)


def _unsupported_note(text):
    u = unsupported_in(text)
    return f" NOTE: no built-in generator for: {', '.join(u)} (skipped or approximated)." if u else ""

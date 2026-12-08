"""Procedural generators. Pure-Python helpers (height, avoidance) work anywhere; the bpy part only runs
inside Blender:  blender -b --factory-startup -P procedural.py -- job.json"""
import json, math, os, random, sys, traceback

try:
    import bpy, bmesh
    from mathutils import Matrix, Vector
except ImportError:  # imported from the Streamlit env / tests
    bpy = None

# ------------------------------------------------------------------ pure helpers
def _hash(ix, iy, seed):
    n = math.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453
    return n - math.floor(n)


def vnoise(x, y, seed):
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed)
    c, d = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy


def fbm(x, y, seed, octaves=4):
    v, amp, f = 0.0, 0.5, 1.0
    for _ in range(octaves):
        v += amp * vnoise(x * f, y * f, seed)
        amp, f = amp / 2, f * 2
    return v


def smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def dist_polyline(x, y, pts):
    best = 1e9
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        L = dx * dx + dy * dy or 1e-9
        t = min(1, max(0, ((x - ax) * dx + (y - ay) * dy) / L))
        best = min(best, math.hypot(x - ax - t * dx, y - ay - t * dy))
    return best


def chaikin(pts, n=2):
    for _ in range(n):
        out = [pts[0]]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            out += [[.75 * ax + .25 * bx, .75 * ay + .25 * by], [.25 * ax + .75 * bx, .25 * ay + .75 * by]]
        pts = out + [pts[-1]]
    return pts


WATER_Z = -0.2


def fog_density(fog):
    """World-fog density (1/m) for a 0-1 slider. 0.012 at max = ~80 m visibility; the old 0.03 blacked scenes out."""
    return 0.0 if fog <= 0.02 else min(1.0, fog) * 0.012


def make_height_fn(manifest):
    objs = list(manifest["objects"].values())
    t = next((o for o in objs if o["type"] == "terrain"), None)
    rivers = [o for o in objs if o["type"] == "river"]
    lakes = [o for o in objs if o["type"] == "lake"]
    if not t:
        return lambda x, y: 0.0
    p = t["params"]
    S, amp, mt, seed = p["size"], p["height"], p["mountains"], p["seed"]
    shape = p.get("shape", "basin")  # projects saved before shapes existed were basins
    rv = [(chaikin(o["params"]["points"]), o["params"]["width"]) for o in rivers]

    def base(x, y):
        r = math.hypot(x, y) / (S / 2)
        flat = smooth(0.12, 0.5, r)
        if shape == "basin":
            v = fbm(x / (S / 6), y / (S / 6), seed) * amp * (0.12 + 0.88 * flat)
            return v + (smooth(0.45, 1.0, r) ** 1.5) * mt * amp * 2.5 * (0.6 + 0.8 * fbm(x / 30, y / 30, seed + 5))
        if shape == "hills":
            return fbm(x / (S / 5), y / (S / 5), seed) * amp * (0.15 + 0.85 * flat)
        if shape == "plains":
            return fbm(x / (S / 3), y / (S / 3), seed) * amp * 0.25
        if shape == "mountains":
            ridge = 1 - abs(2 * fbm(x / (S / 3.5), y / (S / 3.5), seed) - 1)
            return ridge ** 1.8 * amp * mt * 2.2 * (0.1 + 0.9 * flat) + fbm(x / 20, y / 20, seed + 3) * amp * 0.1
        # island / volcano: irregular coastline, gentle beach, higher interior, optional cone with crater
        rr = r * (1 + 0.25 * (fbm(x / (S / 4), y / (S / 4), seed + 9) - 0.5))
        tt = (0.55 - rr) / 0.35
        if tt >= 0:
            v = WATER_Z + amp * min(tt, 1.0) ** 1.5 + fbm(x / (S / 6), y / (S / 6), seed) * amp * 0.35 * smooth(0, .5, tt)
        else:
            v = WATER_Z - 6 * smooth(0, .35, -tt)
        if shape == "volcano":
            v += amp * 2.8 * (1 - min(1.0, r / 0.42)) ** 1.25
            v -= amp * 1.6 * (1 - smooth(0, .1, r))
        elif p.get("peak", 0) > 0:  # central mountain: a ridged, irregular peak rising out of the island
            ridge = 0.75 + 0.5 * fbm(x / (S / 9), y / (S / 9), seed + 21)
            v += amp * p["peak"] * (1 - min(1.0, r / 0.4)) ** 1.3 * ridge
        return v

    pads = []  # level ground under buildings/pools: flat inside the footprint, blended into the slope around it
    for o in objs:
        q = o["params"]
        if o["type"] == "building":
            rad = math.hypot(q["width"], q["depth"]) / 2 * o["scale"] + 2.5
        elif o["type"] == "prop" and q.get("kind") == "pool":
            rad = 6.0
        else:
            continue
        pads.append((o["position"][0], o["position"][1], rad, base(*o["position"])))

    def h(x, y):
        v = base(x, y)
        for px, py, rad, z0 in pads:
            k = 1 - smooth(rad, rad + 10, math.hypot(x - px, y - py))
            if k > 0:
                v = v * (1 - k) + z0 * k
        for pts, w in rv:
            k = 1 - smooth(w * 0.5, w * 1.2, dist_polyline(x, y, pts))
            v = v * (1 - k) + (-0.7) * k
        for o in lakes:
            ox, oy = o["position"]
            k = 1 - smooth(o["params"]["radius"] * 0.8, o["params"]["radius"] * 1.3, math.hypot(x - ox, y - oy))
            v = v * (1 - k) + (-0.8) * k
        return v
    return h

def avoid_zones(manifest, forest_params):
    """Circles (x, y, r) and corridors (points, half_width) that vegetation must stay out of."""
    circles, lines, objs = [], [], manifest["objects"]
    for o in objs.values():
        p = o["params"]
        if o["type"] == "building":
            circles.append((*o["position"], math.hypot(p["width"], p["depth"]) / 2 * o["scale"] + 3))
        elif o["type"] == "cliff":
            circles.append((*o["position"], p["width"] / 2 * o["scale"]))
        elif o["type"] == "bridge":
            circles.append((*o["position"], p["length"] / 2 + 2))
        elif o["type"] == "road":
            lines.append((chaikin(p["points"]), p["width"] / 2 + 1.5))
        elif o["type"] == "river":
            lines.append((chaikin(p["points"]), p["width"] * 0.7 + 1.5))
        elif o["type"] == "lake":
            circles.append((*o["position"], p["radius"] * 1.3))
    for c in forest_params.get("clear_around", []):
        t = objs.get(c["id"])
        if t:
            pts = t["params"].get("points")
            cx, cy = (pts[len(pts) // 2] if pts else t["position"])
            circles.append((cx, cy, c["radius"]))
    return circles, lines


def scatter_points(params, zones, H, rng, kind, min_z=0.05):
    circles, lines = zones
    out, tries = [], 0
    while len(out) < params["count"] and tries < params["count"] * 8 + 50:
        tries += 1
        a, r = rng.uniform(0, 2 * math.pi), params["radius"] * math.sqrt(rng.random())
        x, y = params["cx"] + r * math.cos(a), params["cy"] + r * math.sin(a)
        if any(math.hypot(x - cx, y - cy) < cr for cx, cy, cr in circles):
            continue
        if any(dist_polyline(x, y, pts) < hw for pts, hw in lines):
            continue
        z = H(x, y)
        if z > params.get("max_height", 200) or (z < min_z and (kind != "rock" or min_z > 0.1)):
            continue
        out.append((x, y, z))
    return out


COLORS = {"ground": (.22, .36, .13), "dirt": (.33, .24, .15), "rock": (.38, .37, .36), "sand": (.7, .62, .4),
          "snow": (.93, .95, .98), "leaf_pine": (.07, .25, .1), "leaf_broad": (.14, .35, .09),
          "leaf_dead": (.25, .2, .15), "bark": (.2, .12, .07), "concrete": (.5, .5, .48), "wood": (.4, .26, .13),
          "stone": (.45, .43, .4), "roof": (.25, .15, .12), "glass": (.12, .2, .25), "dark": (.01, .01, .01),
          "door": (.3, .18, .1), "road": (.15, .15, .15), "water": (.05, .2, .3), "metal": (.35, .35, .38),
          "moss": (.1, .28, .06), "cloth": (.6, .5, .3), "grass": (.3, .5, .15), "lamp": (1, .85, .5),
          "leaf_palm": (.12, .42, .08), "thatch": (.5, .38, .16), "white": (.9, .9, .87), "basalt": (.1, .09, .09),
          "lava": (1, .25, .03)}
SNOWY = {"ground", "leaf_pine", "leaf_broad", "roof", "moss", "grass", "dirt"}


def season_color(key, season, ground_override=None):
    c = COLORS["ground" if key == "ground" and ground_override is None else (ground_override or key)]
    if key == "ground" and ground_override:
        c = COLORS[ground_override]
    if season == "winter" and key in SNOWY:
        f = 0.9 if key in ("ground", "roof", "grass") else 0.55
        c = tuple(a + (b - a) * f for a, b in zip(c, COLORS["snow"]))
    elif season == "autumn" and key in ("leaf_broad", "grass", "ground"):
        c = {"leaf_broad": (.7, .3, .05), "grass": (.5, .4, .12), "ground": (.3, .3, .12)}[key]
    return c

# ------------------------------------------------------------------ bpy builders
if bpy:
    def mat(key, season, override=None, ground=None):
        col = override or season_color(key, season, ground if key == "ground" else None)
        name = f"M_{key}_{season}_" + "_".join(f"{c:.2f}" for c in col)
        m = bpy.data.materials.get(name)
        if m is None:
            m = bpy.data.materials.new(name)
            m.use_nodes = True
            b = m.node_tree.nodes["Principled BSDF"]
            b.inputs["Base Color"].default_value = (*col, 1)
            b.inputs["Roughness"].default_value = 0.05 if key in ("water", "glass") else 0.9
            if key in ("lamp", "lava"):
                for n in ("Emission Color", "Emission"):
                    if n in b.inputs:
                        b.inputs[n].default_value = (*col, 1)
                        break
                if "Emission Strength" in b.inputs:
                    b.inputs["Emission Strength"].default_value = 8 if key == "lamp" else 4
        return m

    def box(bm, cx, cy, cz, sx, sy, sz, mi, rz=0.0):
        c, s = math.cos(rz), math.sin(rz)
        vs = []
        for z in (-.5, .5):
            for y in (-.5, .5):
                for x in (-.5, .5):
                    px, py = x * sx, y * sy
                    vs.append(bm.verts.new((cx + px * c - py * s, cy + px * s + py * c, cz + z * sz)))
        for q in [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]:
            bm.faces.new([vs[i] for i in q]).material_index = mi

    def prim(bm, fn, mi, **kw):
        before = set(bm.faces)
        fn(bm, **kw)
        for f in set(bm.faces) - before:
            f.material_index = mi

    def cone(bm, pos, r1, r2, depth, mi, az=0.0, tilt=0.0, seg=7):
        M = Matrix.Translation(pos) @ Matrix.Rotation(az, 4, 'Z') @ Matrix.Rotation(tilt, 4, 'X') @ \
            Matrix.Translation((0, 0, depth / 2))
        prim(bm, bmesh.ops.create_cone, mi, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=depth,
             matrix=M)

    def blob(bm, pos, sx, sy, sz, mi, rng, jitter=0.0, sub=1):
        M = Matrix.Translation(pos) @ Matrix.Diagonal((sx, sy, sz, 1))
        before = set(bm.verts)
        prim(bm, bmesh.ops.create_icosphere, mi, subdivisions=sub, radius=1.0, matrix=M)
        for v in set(bm.verts) - before:
            v.co += Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * jitter

    def gable(bm, w, d, z0, rise, mi):
        hw, hd = w / 2, d / 2
        v = [bm.verts.new(c) for c in [(-hw, -hd, z0), (hw, -hd, z0), (hw, hd, z0), (-hw, hd, z0),
                                       (-hw, 0, z0 + rise), (hw, 0, z0 + rise)]]
        for f in [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5)]:
            bm.faces.new([v[i] for i in f]).material_index = mi

    def finish(bm, name, keys, season, override=None, ground=None, smooth_shade=False):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for i, k in enumerate(keys):
            me.materials.append(mat(k, season, override if i == 0 else None, ground))
        if smooth_shade:
            for p in me.polygons:
                p.use_smooth = True
        me.update()
        return me

    def link(name, me, coll, sid, loc=(0, 0, 0), rz=0.0, scale=1.0):
        o = bpy.data.objects.new(name, me)
        o.location, o.rotation_euler, o.scale = loc, (0, 0, math.radians(rz)), (scale,) * 3
        o["sid"] = sid
        coll.objects.link(o)
        return o

    def get_coll(name):
        c = bpy.data.collections.get(name)
        if c is None:
            c = bpy.data.collections.new(name)
            bpy.context.scene.collection.children.link(c)
        return c

    # ---- individual generators; each returns a list of bpy objects
    def gen_terrain(o, ctx):
        p, H, S = o["params"], ctx["H"], o["params"]["size"]
        shape, island = p.get("shape", "basin"), p.get("shape", "basin") in ("island", "volcano")
        n = int(min(120, max(40, S / 2)))
        bm = bmesh.new()
        grid = [[bm.verts.new((-S / 2 + S * i / n, -S / 2 + S * j / n, 0)) for i in range(n + 1)]
                for j in range(n + 1)]
        for row in grid:
            for v in row:
                v.co.z = H(v.co.x, v.co.y)
        zmax = max(v.co.z for row in grid for v in row)
        top = p["height"] * (1 + p["mountains"])
        keys = ["ground", "basalt" if shape == "volcano" else "rock", "sand" if island else "dirt"]
        if shape == "volcano":
            keys.append("lava")
        for j in range(n):
            for i in range(n):
                f = bm.faces.new([grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]])
                z = sum(v.co.z for v in f.verts) / 4
                cx = sum(v.co.x for v in f.verts) / 4
                cy = sum(v.co.y for v in f.verts) / 4
                if island:  # beach band near sea level, crater lava, dark rock high on a volcano
                    r = math.hypot(cx, cy) / (S / 2)
                    mi = 2 if z < 1.3 else 0
                    if mi == 0 and shape == "volcano":
                        mi = 3 if (r < .055 and z > p["height"]) else (1 if z > .45 * zmax else 0)
                    elif mi == 0 and p.get("peak", 0) > 0 and z > .5 * zmax and zmax > 10:
                        mi = 1  # bare rock on the upper slopes of the mountain
                elif shape == "mountains":
                    mi = 2 if z < 0.25 else (1 if z > .55 * zmax and zmax > 4 else 0)
                else:
                    mi = 2 if z < 0.25 else (1 if z > 0.55 * top and top > 4 else 0)
                f.material_index = mi
        me = finish(bm, o["name"], keys, ctx["season"], ground=p["ground"], smooth_shade=True)
        out = [link(o["name"], me, ctx["coll"](o), o["id"])]
        if p.get("water") == "ocean":
            ob, W = bmesh.new(), S * 4
            ob.faces.new([ob.verts.new(c) for c in ((-W, -W, WATER_Z), (W, -W, WATER_Z), (W, W, WATER_Z), (-W, W, WATER_Z))])
            out.append(link("Ocean", finish(ob, "Ocean", ["water"], "summer"), ctx["coll"](o), o["id"]))
        return out

    def tree_mesh(species, rng, s):
        bm = bmesh.new()
        if species == "pine":
            cone(bm, (0, 0, 0), .3 * s, .15 * s, 4 * s, 1)
            for k, (r, h) in enumerate([(2.2, 3.4), (1.7, 3.0), (1.2, 2.6)]):
                cone(bm, (0, 0, (2.6 + k * 2.0) * s), r * s, 0.05, h * s, 0, seg=8)
            keys = ["leaf_pine", "bark"]
        elif species == "palm":
            az0, pos = rng.uniform(0, 6.28), Vector((0, 0, 0))
            for k in range(6):  # gently leaning, tapering trunk built from tilted segments
                tilt, seg = .05 + k * .05, 1.35 * s
                cone(bm, pos, .24 * s * (1 - k * .07), .22 * s * (1 - k * .07), seg, 1, az=az0, tilt=tilt, seg=6)
                pos = pos + Vector((math.sin(tilt) * math.sin(az0), -math.sin(tilt) * math.cos(az0), math.cos(tilt))) * seg
            for k in range(9):  # drooping fronds
                cone(bm, pos, .45 * s, .02, 3.6 * s, 0, az=k * 0.7 + rng.uniform(-.2, .2), tilt=rng.uniform(1.05, 1.5), seg=3)
            for _ in range(3):
                blob(bm, pos + Vector((rng.uniform(-.25, .25), rng.uniform(-.25, .25), -.3)), .22 * s, .22 * s, .22 * s, 1, rng, 0)
            keys = ["leaf_palm", "bark"]
        elif species == "broadleaf":
            cone(bm, (0, 0, 0), .35 * s, .2 * s, 3.2 * s, 1)
            blob(bm, (0, 0, 4.8 * s), 2.3 * s, 2.3 * s, 2.0 * s, 0, rng, .25 * s)
            for _ in range(2):
                blob(bm, (rng.uniform(-1.3, 1.3) * s, rng.uniform(-1.3, 1.3) * s, 4.2 * s), 1.4 * s, 1.4 * s,
                     1.2 * s, 0, rng, .2 * s)
            keys = ["leaf_broad", "bark"]
        else:
            cone(bm, (0, 0, 0), .3 * s, .1 * s, 6 * s, 0)
            for _ in range(4):
                cone(bm, (0, 0, rng.uniform(2.5, 5) * s), .1 * s, .03, 2.2 * s, 0, az=rng.uniform(0, 6.28),
                     tilt=rng.uniform(.7, 1.2), seg=5)
            keys = ["leaf_dead"]
        return bm, keys

    def gen_forest(o, ctx):
        p, kind = o["params"], o["params"]["kind"]
        rng = random.Random(p["seed"])
        ter = next((x for x in ctx["manifest"]["objects"].values() if x["type"] == "terrain"), None)
        min_z = 0.35 if ter and ter["params"].get("water") == "ocean" else 0.05  # keep vegetation out of the sea
        pts = scatter_points(p, avoid_zones(ctx["manifest"], p), ctx["H"], rng, kind, min_z)
        s, variants = p["size"], []
        for i in range(4):
            if kind == "tree":
                bm, keys = tree_mesh(p["species"], rng, s)
            else:
                bm, keys = bmesh.new(), []
                if kind == "bush":
                    for _ in range(3):
                        blob(bm, (rng.uniform(-.5, .5) * s, rng.uniform(-.5, .5) * s, .5 * s), .8 * s, .8 * s,
                             .6 * s, 0, rng, .12 * s)
                    keys = ["leaf_broad"]
                elif kind == "rock":
                    blob(bm, (0, 0, .3 * s), rng.uniform(.5, 1.2) * s, rng.uniform(.5, 1.0) * s, .5 * s, 0, rng,
                         .18 * s)
                    keys = ["rock"]
                else:
                    for _ in range(6):
                        cone(bm, (rng.uniform(-.2, .2) * s, rng.uniform(-.2, .2) * s, 0), .05 * s, 0.01,
                             rng.uniform(.4, .8) * s, 0, az=rng.uniform(0, 6.28), tilt=rng.uniform(0, .4), seg=3)
                    keys = ["grass"]
            variants.append(finish(bm, f"{o['id']}_v{i}", keys, ctx["season"]))
        out = []
        for n, (x, y, z) in enumerate(pts):
            out.append(link(f"{o['name']}_{n}", variants[n % 4] if kind != "tree" else rng.choice(variants),
                            ctx["coll"](o), o["id"], (x, y, z - 0.1), rng.uniform(0, 360), rng.uniform(.7, 1.4)))
        return out

    def gen_building(o, ctx):
        p, rng, st = o["params"], random.Random(o["params"]["seed"]), o["params"]["style"]
        w, d, fl = p["width"], p["depth"], p["floors"]
        fh = 3.4 if st == "concrete" else 3.1 if st == "villa" else 2.8
        h = fl * fh
        wall = {"cabin": "wood", "house": "wood", "stone": "stone", "concrete": "concrete", "ruin": "stone",
                "hut": "wood", "villa": "white"}[st]
        bm = bmesh.new()
        box(bm, 0, 0, -.15, w + .4, d + .4, 1.3, 4)
        box(bm, 0, 0, .5 + h / 2, w, d, h, 0)
        if st in ("concrete", "villa"):
            box(bm, 0, 0, .5 + h + .15, w + .5, d + .5, .3, 1)
        else:
            gable(bm, w + .8, d + .8, .5 + h, min(w, d) * (.25 if st == "ruin" else .5 if st == "hut" else .38), 1)
        n = max(1, int(w // 3.0))
        for f in range(fl):
            zc = .5 + f * fh + fh * .55
            for i in range(n):
                x = -w / 2 + (i + .5) * w / n
                if f == 0 and abs(x) < 1.1:
                    continue
                for side in (-1, 1):
                    broken = rng.random() < p["broken_windows"]
                    box(bm, x, side * (d / 2 + .02), zc, 1.0, .08, 1.2, 6 if broken else 2)
            for side in (-1, 1):
                box(bm, side * (w / 2 + .02), 0, zc, .08, 1.0, 1.2, 6 if rng.random() < p["broken_windows"] else 2)
        box(bm, 0, -d / 2 - .03, .5 + 1.05, 1.1, .1, 2.1, 3)
        for _ in range(int(p["overgrown"] * 18)):
            side = rng.choice((-1, 1))
            if rng.random() < .5:
                box(bm, rng.uniform(-w / 2, w / 2), side * (d / 2 + .05), .5 + rng.uniform(0, h * .8),
                    rng.uniform(.8, 2.2), .12, rng.uniform(.8, 2.6), 5)
            else:
                box(bm, side * (w / 2 + .05), rng.uniform(-d / 2, d / 2), .5 + rng.uniform(0, h * .8), .12,
                    rng.uniform(.8, 2.2), rng.uniform(.8, 2.6), 5)
        me = finish(bm, o["name"], [wall, "thatch" if st == "hut" else "white" if st == "villa" else "concrete" if st == "concrete" else "roof", "glass", "door", "concrete",
                                    "moss", "dark"], ctx["season"], o["material"].get("color"))
        x, y = o["position"]
        z = min(ctx["H"](x + dx, y + dy) for dx in (-w / 2, 0, w / 2) for dy in (-d / 2, 0, d / 2))
        return [link(o["name"], me, ctx["coll"](o), o["id"], (x, y, z), o["rotation_z"], o["scale"])]

    def ribbon(pts, width, H, lift, absolute=None):
        bm, L = bmesh.new(), chaikin(pts)
        prev = None
        for i, (x, y) in enumerate(L):
            ax, ay = L[min(i + 1, len(L) - 1)][0] - L[max(i - 1, 0)][0], L[min(i + 1, len(L) - 1)][1] - L[max(i - 1, 0)][1]
            n = math.hypot(ax, ay) or 1
            nx, ny = -ay / n * width / 2, ax / n * width / 2
            row = []
            for sx, sy in ((x + nx, y + ny), (x - nx, y - ny)):
                z = absolute if absolute is not None else H(sx, sy) + lift
                row.append(bm.verts.new((sx, sy, z)))
            if prev:
                bm.faces.new([prev[0], prev[1], row[1], row[0]])
            prev = row
        return bm

    def gen_road(o, ctx):
        bm = ribbon(o["params"]["points"], o["params"]["width"], ctx["H"], 0.07)
        me = finish(bm, o["name"], ["road"], "summer")
        return [link(o["name"], me, ctx["coll"](o), o["id"])]

    def gen_river(o, ctx):
        bm = ribbon(o["params"]["points"], o["params"]["width"] * 1.3, ctx["H"], 0, absolute=WATER_Z)
        me = finish(bm, o["name"], ["water"], "summer")
        return [link(o["name"], me, ctx["coll"](o), o["id"])]

    def gen_lake(o, ctx):
        bm = bmesh.new()
        r = o["params"]["radius"] * 1.15
        vs = [bm.verts.new((r * math.cos(a), r * math.sin(a), WATER_Z)) for a in
              [i * math.pi / 16 for i in range(32)]]
        bm.faces.new(vs)
        me = finish(bm, o["name"], ["water"], "summer")
        return [link(o["name"], me, ctx["coll"](o), o["id"], (*o["position"], 0))]

    def gen_bridge(o, ctx):
        p, bm = o["params"], bmesh.new()
        L, W = p["length"], p["width"]
        box(bm, 0, 0, .55, L, W, .3, 0)
        for s in (-1, 1):
            box(bm, 0, s * (W / 2 - .06), 1.15, L, .12, .9, 0)
            for x in (-L / 2 + .3, L / 2 - .3):
                box(bm, x, s * (W / 2 - .15), -.3, .4, .4, 1.8, 1)
        me = finish(bm, o["name"], ["wood", "stone"], ctx["season"])
        return [link(o["name"], me, ctx["coll"](o), o["id"], (*o["position"], 0), o["rotation_z"], o["scale"])]

    def gen_fence(o, ctx):
        p, bm, H = o["params"], bmesh.new(), ctx["H"]
        for (ax, ay), (bx, by) in zip(p["points"], p["points"][1:]):
            L, ang = math.hypot(bx - ax, by - ay), math.atan2(by - ay, bx - ax)
            for k in range(max(1, int(L / 2)) + 1):
                t = k / max(1, int(L / 2))
                x, y = ax + (bx - ax) * t, ay + (by - ay) * t
                z = H(x, y)
                box(bm, x, y, z + p["height"] / 2, .12, .12, p["height"], 0)
            zm = H((ax + bx) / 2, (ay + by) / 2)
            for hh in (.4, .8):
                box(bm, (ax + bx) / 2, (ay + by) / 2, zm + p["height"] * hh, L, .06, .08, 0, ang)
        me = finish(bm, o["name"], ["wood"], ctx["season"])
        return [link(o["name"], me, ctx["coll"](o), o["id"])]

    def gen_cliff(o, ctx):
        p, rng, bm = o["params"], random.Random(o["params"]["seed"]), bmesh.new()
        for i in range(12):
            x = (i / 11 - .5) * p["width"]
            blob(bm, (x, rng.uniform(-1, 1), p["height"] * .4), p["width"] / 8, p["depth"] / 2 * rng.uniform(.7, 1),
                 p["height"] * rng.uniform(.3, .55), 0, rng, p["height"] * .05)
        me = finish(bm, o["name"], ["rock"], ctx["season"])
        x, y = o["position"]
        return [link(o["name"], me, ctx["coll"](o), o["id"], (x, y, ctx["H"](x, y) - 1), o["rotation_z"], o["scale"])]

    PROPS = {"crate": [(0, 0, .4, .8, .8, .8, "wood")], "barrel": None, "lamp": None, "umbrella": None,
             "bench": [(0, 0, .45, 1.6, .5, .1, "wood"), (-.7, 0, .22, .1, .4, .44, "metal"),
                       (.7, 0, .22, .1, .4, .44, "metal"), (0, .22, .75, 1.6, .08, .4, "wood")],
             "table": [(0, 0, .75, 1.4, .8, .08, "wood")] + [(sx * .6, sy * .32, .36, .08, .08, .72, "wood")
                                                             for sx in (-1, 1) for sy in (-1, 1)],
             "chair": [(0, 0, .45, .45, .45, .06, "wood"), (0, .2, .75, .45, .06, .6, "wood")] +
                      [(sx * .18, sy * .18, .22, .05, .05, .44, "wood") for sx in (-1, 1) for sy in (-1, 1)],
             "tent": "tent",
             "pool": [(0, 0, .125, 8, 4.4, .25, "white"), (0, 0, .14, 7.4, 3.8, .26, "water")],
             "sunbed": [(0, 0, .32, .7, 1.9, .12, "white"), (0, .75, .5, .7, .1, .45, "white")] +
                       [(sx * .28, sy * .8, .13, .06, .06, .26, "metal") for sx in (-1, 1) for sy in (-1, 1)]}

    def gen_prop(o, ctx):
        p, k, s = o["params"], o["params"]["kind"], o["params"]["size"]
        bm, keys = bmesh.new(), ["wood"]
        rng = random.Random(p["seed"])
        if k == "barrel":
            cone(bm, (0, 0, 0), .35 * s, .35 * s, .9 * s, 0, seg=10)
            keys = ["metal"]
        elif k == "lamp":
            cone(bm, (0, 0, 0), .06 * s, .06 * s, 3 * s, 0, seg=6)
            blob(bm, (0, 0, 3.1 * s), .25 * s, .25 * s, .25 * s, 1, rng)
            keys = ["metal", "lamp"]
        elif k == "tent":
            gable(bm, 2.5 * s, 3 * s, 0, 1.6 * s, 0)
            keys = ["cloth"]
        elif k == "umbrella":
            cone(bm, (0, 0, 0), .04 * s, .04 * s, 2.3 * s, 0, seg=6)
            cone(bm, (0, 0, 2.0 * s), 1.3 * s, .05, .55 * s, 1, seg=8)
            keys = ["metal", "cloth"]
        else:
            names = []
            for (x, y, z, a, b, c, m) in PROPS[k]:
                if m not in names:
                    names.append(m)
                box(bm, x * s, y * s, z * s, a * s, b * s, c * s, names.index(m))
            keys = names
        me = finish(bm, o["name"], keys, ctx["season"], o["material"].get("color"))
        x, y = o["position"]
        return [link(o["name"], me, ctx["coll"](o), o["id"], (x, y, ctx["H"](x, y)), o["rotation_z"], o["scale"])]

    GEN = {"terrain": gen_terrain, "forest": gen_forest, "building": gen_building, "road": gen_road,
           "river": gen_river, "lake": gen_lake, "bridge": gen_bridge, "fence": gen_fence, "cliff": gen_cliff,
           "prop": gen_prop}

    # ---- scene-level: lighting, fog, camera
    PRESETS = {"day": (55, 135, 3.0, (1, .96, .9), (.45, .62, .85)),
               "dawn": (10, 100, 2.0, (1, .7, .5), (.6, .6, .75)),
               "sunset": (6, 250, 2.5, (1, .45, .2), (.9, .45, .3)),
               "night": (25, 200, .25, (.5, .6, 1), (.01, .02, .05)),
               "overcast": (45, 135, 1.0, (.85, .88, .9), (.6, .63, .66))}

    def apply_lighting(scene_cfg):
        elev, az, energy, col, sky = PRESETS[scene_cfg["lighting"]]
        sun = bpy.data.objects.get("Sun")
        if sun is None:
            sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
            get_coll("Lighting").objects.link(sun)
        sun.data.energy, sun.data.color = energy, col
        sun.rotation_euler = (math.radians(90 - elev), 0, math.radians(az))
        w = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
        bpy.context.scene.world = w
        w.use_nodes = True
        nt = w.node_tree
        bg = nt.nodes.get("Background")
        bg.inputs["Color"].default_value = (*sky, 1)
        bg.inputs["Strength"].default_value = 1.0 if scene_cfg["lighting"] != "night" else 0.3
        out = nt.nodes.get("World Output")
        for l in list(out.inputs["Volume"].links):
            nt.links.remove(l)
        try:  # let the sky light the fog too (Cycles defaults to 0, which makes fog render as black)
            bpy.context.scene.cycles.volume_bounces = 2
        except Exception:
            pass
        if fog_density(scene_cfg["fog"]) > 0:
            vs = nt.nodes.get("FogVol") or nt.nodes.new("ShaderNodeVolumeScatter")
            vs.name = "FogVol"
            vs.inputs["Density"].default_value = fog_density(scene_cfg["fog"])
            vs.inputs["Color"].default_value = (*[min(1, c + .3) for c in sky], 1)
            nt.links.new(vs.outputs["Volume"], out.inputs["Volume"])

    def place_camera(manifest, angle="overview"):
        scene = bpy.context.scene
        cam = bpy.data.objects.get("Camera")
        if cam is None:
            cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
            get_coll("Lighting").objects.link(cam)
        scene.camera = cam
        objs = list(manifest["objects"].values())
        t = next((o for o in objs if o["type"] == "terrain"), None)
        S = t["params"]["size"] if t else 100
        b = next((o for o in objs if o["type"] == "building"), None)
        cam.data.clip_end = S * 6
        H = make_height_fn(manifest)
        if angle == "front" and b:
            bx, by = b["position"]
            loc, tgt = Vector((bx + b["params"]["width"], by - b["params"]["depth"] - 22, H(bx, by) + 6)), \
                Vector((bx, by, H(bx, by) + 3))
        elif angle == "top":
            loc, tgt = Vector((0, -.01, S * 1.0)), Vector((0, 0, 0))
        elif angle == "side" and b:
            bx, by = b["position"]
            loc, tgt = Vector((bx - 40, by + 30, H(bx, by) + 14)), Vector((bx, by, H(bx, by) + 3))
        else:
            loc, tgt = Vector((S * .42, -S * .46, S * .2)), Vector((0, 0, 2))
        cam.location = loc
        cam.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler()

    # ---- job runner
    def open_blend(path):
        if path and os.path.exists(path):
            bpy.ops.wm.open_mainfile(filepath=path)
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)

    def remove_sid(sid):
        for ob in [x for x in bpy.data.objects if x.get("sid") == sid]:
            bpy.data.objects.remove(ob, do_unlink=True)

    def action_sync(job):
        open_blend(job["blend"])
        m = job["manifest"]
        ctx = {"manifest": m, "H": make_height_fn(m), "season": m["scene"]["season"],
               "coll": lambda o: get_coll(job["collections"][o["type"]])}
        for sid in job["remove"] + job["upsert"]:
            remove_sid(sid)
        order = sorted(job["upsert"], key=lambda i: m["objects"][i]["type"] != "terrain")
        for sid in order:
            GEN[m["objects"][sid]["type"]](m["objects"][sid], ctx)
        for me in [x for x in bpy.data.meshes if x.users == 0]:
            bpy.data.meshes.remove(me)
        apply_lighting(m["scene"])
        place_camera(m)
        bpy.ops.wm.save_as_mainfile(filepath=job["out_blend"])

    def action_export(job):
        open_blend(job["blend"])
        if job["format"] == "glb":
            bpy.ops.export_scene.gltf(filepath=job["out"], export_format='GLB')
        elif job["format"] == "fbx":
            bpy.ops.export_scene.fbx(filepath=job["out"])
        else:
            raise ValueError("unsupported format " + job["format"])

    def action_render(job):
        open_blend(job["blend"])
        place_camera(job["manifest"], job["angle"])
        sc = bpy.context.scene
        for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
            try:
                sc.render.engine = eng
                break
            except TypeError:
                continue
        sc.render.resolution_x, sc.render.resolution_y = 960, 540
        sc.render.filepath = job["out"]
        sc.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True)

    def main():
        job_path = sys.argv[sys.argv.index("--") + 1]
        job = json.load(open(job_path, encoding="utf-8"))
        res = {"ok": False}
        try:
            {"sync": action_sync, "export": action_export, "render": action_render}[job["action"]](job)
            res["ok"] = True
        except Exception:
            res["error"] = traceback.format_exc()
        json.dump(res, open(job["result"], "w", encoding="utf-8"))

    if __name__ == "__main__":
        main()

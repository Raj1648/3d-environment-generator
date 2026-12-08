"""Run:  python -m unittest discover -s tests -v     (stdlib only; Blender tests skip if Blender is missing)"""
import json, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config, operations as O, scene_manager as SM, scene_planner as SP, procedural as P

BLENDER = config.find_blender()


class FakeEngine:
    def __init__(self):
        self.calls = []

    def sync(self, pd, up, rm, manifest):
        self.calls.append((list(up), list(rm)))
        (Path(pd) / "scene.blend").write_bytes(b"fake")


def base_ops():
    return [{"op": "CREATE_OBJECT", "type": "terrain"},
            {"op": "CREATE_OBJECT", "type": "building", "name": "Cabin", "position": [0, 0]},
            {"op": "CREATE_OBJECT", "type": "forest", "params": {"count": 20}},
            {"op": "CREATE_OBJECT", "type": "river"}]


class Core(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = SM.Project.create(self.tmp.name, "demo")

    def tearDown(self):
        self.tmp.cleanup()

    def ids(self, typ):
        return [i for i, o in self.p.manifest["objects"].items() if o["type"] == typ]

    def test_01_spec_parsing_and_fallback_scene(self):
        ops = SP.fallback_create("abandoned research facility in a dense forest with a road, hills and fog")
        self.assertEqual(O.validate(O.empty_manifest(), ops), [])
        types = {o.get("type") for o in ops if o["op"] == "CREATE_OBJECT"}
        self.assertTrue({"terrain", "building", "forest", "road"} <= types)

    def test_02_json_validation(self):
        m = O.empty_manifest()
        for bad in ([{"op": "NUKE"}], [{"op": "CREATE_OBJECT", "type": "dragon"}],
                    [{"op": "CREATE_OBJECT", "type": "terrain", "params": {"size": 99999}}],
                    [{"op": "CREATE_OBJECT", "type": "building", "params": {"colour": 1}}],
                    [{"op": "UPDATE_LIGHTING", "preset": "disco"}], "not a list"):
            self.assertTrue(O.validate(m, bad), bad)

    def test_03_unique_ids(self):
        self.p.apply([{"op": "CREATE_OBJECT", "type": "prop"} for _ in range(300)])
        self.assertEqual(len(set(self.p.manifest["objects"])), 300)

    def test_04_manifest_create_load_and_05_persistence(self):
        self.p.apply(base_ops(), "initial")
        again = SM.Project.open(self.tmp.name, "demo")
        self.assertEqual(again.manifest, self.p.manifest)
        self.assertEqual(again.state["cursor"], 1)
        self.assertIn("demo", SM.list_projects(self.tmp.name))

    def test_06_create_07_modify_08_delete(self):
        self.p.apply(base_ops())
        b = self.ids("building")[0]
        self.p.apply([{"op": "UPDATE_OBJECT", "target": b, "params": {"width": 12}},
                      {"op": "MOVE_OBJECT", "target": b, "position": [10, 5]},
                      {"op": "SCALE_OBJECT", "target": self.ids("river")[0], "factor": 2, "what": "width"}])
        self.assertEqual(self.p.manifest["objects"][b]["params"]["width"], 12)
        self.assertEqual(self.p.manifest["objects"][b]["position"], [10, 5])
        self.assertEqual(self.p.manifest["objects"][self.ids("river")[0]]["params"]["width"], 16)
        self.p.apply([{"op": "DELETE_OBJECT", "target": b}])
        self.assertNotIn(b, self.p.manifest["objects"])
        self.assertEqual(len(self.ids("forest")), 1)  # unrelated objects preserved

    def test_09_replace_keeps_position_and_unrelated(self):
        self.p.apply(base_ops())
        b = self.ids("building")[0]
        self.p.apply([{"op": "MOVE_OBJECT", "target": b, "position": [7, 3]}])
        self.p.apply([{"op": "REPLACE_OBJECT", "target": b, "params": {"style": "stone"}}])
        nb = self.ids("building")[0]
        self.assertNotEqual(nb, b)
        self.assertEqual(self.p.manifest["objects"][nb]["position"], [7, 3])
        self.assertEqual(self.p.manifest["objects"][nb]["params"]["style"], "stone")
        self.assertEqual(len(self.ids("terrain")), 1)

    def test_10_invalid_target_changes_nothing(self):
        self.p.apply(base_ops())
        before = json.dumps(self.p.manifest, sort_keys=True)
        with self.assertRaises(O.OpError):
            self.p.apply([{"op": "UPDATE_LIGHTING", "preset": "night"}, {"op": "DELETE_OBJECT", "target": "obj_nope"}])
        self.assertEqual(json.dumps(self.p.manifest, sort_keys=True), before)  # all-or-nothing
        self.assertEqual(self.p.state["cursor"], 1)

    def test_11_undo_redo(self):
        self.p.apply(base_ops())
        self.p.apply([{"op": "DELETE_OBJECT", "target": self.ids("river")[0]}])
        self.p.undo()
        self.assertEqual(len(self.ids("river")), 1)
        self.p.redo()
        self.assertEqual(len(self.ids("river")), 0)
        self.p.undo()
        self.p.apply([{"op": "UPDATE_LIGHTING", "preset": "sunset"}])  # new edit discards redo branch
        self.assertFalse(self.p.can_redo())
        self.p.undo(); self.p.undo()
        with self.assertRaises(O.OpError):
            self.p.undo()
        self.assertEqual(self.p.manifest["objects"], {})

    def test_12_incremental_sync_and_resume(self):
        eng = FakeEngine()
        self.p.apply(base_ops())
        self.p.sync(eng)
        self.assertEqual(len(eng.calls[0][0]), 4)
        b = self.ids("building")[0]
        self.p.apply([{"op": "MOVE_OBJECT", "target": b, "position": [4, 4]}])
        self.p.sync(eng)
        up, rm = eng.calls[1]
        self.assertIn(b, up)  # a building levels the terrain under it, so ground-dependent objects rebuild too
        self.assertIn(self.ids("terrain")[0], up)
        self.p.apply([{"op": "CREATE_OBJECT", "type": "prop", "position": [3, 3]}])
        self.p.sync(eng)
        self.assertEqual(len(eng.calls[2][0]), 1)  # adding a plain prop rebuilds only the prop
        eng.calls.pop(2)
        self.p.apply([{"op": "UPDATE_LIGHTING", "fog": .4}])
        self.assertEqual(self.p.sync(eng)["rebuilt"], 0)  # lighting only: no object rebuilt
        self.p.apply([{"op": "DELETE_OBJECT", "target": b}])
        self.p.sync(eng)
        self.assertEqual(eng.calls[-1][1], [b])
        self.assertTrue(SM.Project.open(self.tmp.name, "demo").is_synced())

    def test_13_llm_unavailable_fallback(self):
        s = dict(config.DEFAULTS, model_path=str(Path(self.tmp.name) / "missing.gguf"))
        ops, src, note = SP.plan("a cabin in a forest", O.empty_manifest(), s, create=True)
        self.assertEqual(src, "rules")
        self.assertEqual(O.validate(O.empty_manifest(), ops), [])
        self.p.apply(ops)
        for text, op in [("Make the river twice as wide", None), ("Make the lighting look like sunset", None),
                         ("Remove the trees around the cabin", None), ("Make the whole environment look like winter", None)]:
            self.p.apply(base_ops()[3:]) if text.startswith("Make the river") else None
            ops, src, _ = SP.plan(text, self.p.manifest, s)
            self.assertTrue(ops, text)
            self.p.apply(ops, text)
        self.assertEqual(self.p.manifest["scene"]["season"], "winter")
        self.assertEqual(self.p.manifest["scene"]["lighting"], "sunset")

    def test_16_terrain_shapes(self):
        def H(shape, **kw):
            m, _ = O.apply_ops(O.empty_manifest(), [{"op": "CREATE_OBJECT", "type": "terrain",
                               "params": dict(size=240, height=8, shape=shape, water="ocean", seed=5, **kw)}])
            return P.make_height_fn(m)
        isl, vol = H("island"), H("volcano")
        for f in (isl, vol):
            self.assertLess(f(110, 0), -3)          # open sea around the island
            self.assertGreater(f(0, 0), 3)          # land in the middle
        self.assertGreater(vol(0, 12), vol(0, 0))   # crater rim higher than crater floor
        self.assertGreater(max(vol(x, 0) for x in range(0, 40)), 15)
        self.assertNotEqual(H("hills")(70, 70), H("basin")(70, 70))
        self.assertGreater(H("basin")(75, 75), H("hills")(75, 75))  # basin has a mountain rim, hills do not

    def test_17_fog_is_never_thick_enough_to_black_out(self):
        self.assertEqual(P.fog_density(0), 0)
        self.assertEqual(P.fog_density(0.02), 0)
        self.assertLessEqual(max(P.fog_density(f / 100) for f in range(0, 101)), 0.012)
        ops = SP.fallback_create("a cabin in the woods")
        self.assertEqual([o for o in ops if o["op"] == "UPDATE_LIGHTING"][0]["fog"], 0.0)  # fog only when asked
        ops = SP.fallback_create("a cabin in the woods with atmospheric fog")
        self.assertGreater([o for o in ops if o["op"] == "UPDATE_LIGHTING"][0]["fog"], 0)

    def test_18_volcanic_island_resort_prompt(self):
        for seed in range(15):
            import random as R; R.seed(seed)
            ops = SP.fallback_create("A volcanic island with beaches, palm trees and a resort")
            m, _ = O.apply_ops(O.empty_manifest(), ops)
            H = P.make_height_fn(m)
            objs = list(m["objects"].values())
            ter = [o for o in objs if o["type"] == "terrain"][0]["params"]
            self.assertEqual((ter["shape"], ter["water"]), ("volcano", "ocean"))
            self.assertTrue(any(o["type"] == "forest" and o["params"].get("species") == "palm" for o in objs))
            self.assertTrue(any(o["type"] == "building" and o["params"]["style"] == "villa" for o in objs))
            self.assertTrue(any(o["type"] == "prop" and o["params"]["kind"] == "pool" for o in objs))
            for o in objs:
                if o["type"] in ("building", "prop"):
                    self.assertGreater(H(*o["position"]), 0.3, (seed, o["name"]))  # on dry land

    def test_19_llm_placement_in_sea_is_snapped_to_land(self):
        ops = [{"op": "CREATE_OBJECT", "type": "terrain", "params": {"size": 240, "shape": "island", "water": "ocean"}},
               {"op": "CREATE_OBJECT", "type": "building", "position": [100, 0], "params": {"style": "villa"}}]
        ops = SP.snap_to_land(ops, O.empty_manifest())
        m, _ = O.apply_ops(O.empty_manifest(), ops)
        b = [o for o in m["objects"].values() if o["type"] == "building"][0]
        self.assertGreater(P.make_height_fn(m)(*b["position"]), 0.5)

    def test_20_new_params_validate(self):
        m = O.empty_manifest()
        ok = [{"op": "CREATE_OBJECT", "type": "forest", "params": {"species": "palm", "max_height": 3}},
              {"op": "CREATE_OBJECT", "type": "building", "params": {"style": "villa"}},
              {"op": "CREATE_OBJECT", "type": "prop", "params": {"kind": "pool"}}]
        self.assertEqual(O.validate(m, ok), [])
        self.assertTrue(O.validate(m, [{"op": "CREATE_OBJECT", "type": "forest", "params": {"species": "cactus"}}]))
        self.assertTrue(O.validate(m, [{"op": "CREATE_OBJECT", "type": "terrain", "params": {"shape": "moon"}}]))

    def test_21_buildings_sit_on_level_ground(self):
        m, _ = O.apply_ops(O.empty_manifest(), [
            {"op": "CREATE_OBJECT", "type": "terrain", "params": {"size": 200, "shape": "mountains", "height": 20, "seed": 3}},
            {"op": "CREATE_OBJECT", "type": "building", "position": [40, 40], "params": {"width": 10, "depth": 8}}])
        H = P.make_height_fn(m)
        z = [H(40 + dx, 40 + dy) for dx in (-5, 0, 5) for dy in (-4, 0, 4)]
        self.assertLess(max(z) - min(z), 0.05)

    def test_22_diverse_prompts_give_different_terrain(self):
        shapes = {}
        for text in ("a desert village", "alpine mountain lodge", "a valley surrounded by hills", "a cabin in a forest",
                     "tropical island resort"):
            ops = SP.fallback_create(text)
            shapes[text] = [o for o in ops if o.get("type") == "terrain"][0]["params"]["shape"]
        self.assertEqual(shapes, {"a desert village": "plains", "alpine mountain lodge": "mountains",
                                  "a valley surrounded by hills": "basin", "a cabin in a forest": "hills",
                                  "tropical island resort": "island"})

    def test_23_island_with_central_mountain_and_one_beach_cabin(self):
        import random as R
        for seed in range(15):
            R.seed(seed)
            ops = SP.fallback_create("Create an island with a mountain in the centre, flat beaches with palm trees "
                                     "surrounding it on the edge, and a cabin at the edge on the beach.")
            m, _ = O.apply_ops(O.empty_manifest(), ops)
            H = P.make_height_fn(m)
            objs = list(m["objects"].values())
            ter = [o for o in objs if o["type"] == "terrain"][0]["params"]
            self.assertEqual((ter["shape"], ter["peak"] > 0), ("island", True))
            plateau = H(0, 40)
            self.assertGreater(max(H(x, 0) for x in range(-20, 21, 2)), plateau + 10, seed)  # a real peak, not a plateau
            cabins = [o for o in objs if o["type"] == "building"]
            self.assertEqual(len(cabins), 1)
            self.assertEqual(cabins[0]["params"]["style"], "cabin")
            self.assertLess(H(*cabins[0]["position"]), 2.0)  # at the beach, not up the hill
            self.assertGreater(H(*cabins[0]["position"]), 0.0)

    def test_24_battery_of_simple_prompts_never_breaks(self):
        import random as R
        prompts = ["a small wooden cabin in a pine forest", "a house on a hill with a road", "an empty field", "trees",
                   "a desert with a few rocks and a tent", "a snowy mountain with a cabin", "a river with a bridge",
                   "a lake with a cabin and a dock", "a village with several houses", "an island", "a volcano",
                   "a mountain", "a rocky canyon with cliffs", "a campsite near a river", "a foggy forest at night",
                   "a modern villa with a swimming pool", "a city street", "the sea", "a lighthouse on a rocky coast",
                   "a beach resort with umbrellas and sunbeds", "a tropical jungle with huts", "a farm with a barn"]
        for text in prompts:
            for cx, size in (("low", 120), ("medium", 240), ("high", 320)):
                R.seed(len(text) + size)
                ops = SP.fallback_create(text, complexity=cx, size=size)
                m, _ = O.apply_ops(O.empty_manifest(), ops)   # raises if any op is invalid
                H = P.make_height_fn(m)
                self.assertEqual(sum(o["type"] == "terrain" for o in m["objects"].values()), 1, text)
                for o in m["objects"].values():
                    if o["type"] in ("building", "prop"):
                        self.assertGreater(H(*o["position"]), -0.1, (text, o["name"]))

    def test_25_keyword_regressions(self):
        shape = lambda text: [o for o in SP.fallback_create(text) if o.get("type") == "terrain"][0]["params"]["shape"]
        kinds = lambda text: [(o.get("type"), o["params"].get("kind") or o["params"].get("style")) for o in SP.fallback_create(text)
                              if o.get("op") == "CREATE_OBJECT"]
        self.assertEqual(shape("a peaked roof cabin in the woods"), "hills")         # 'peaked' is not 'peak'
        self.assertEqual(shape("a desert oasis with palm trees and a small lake"), "plains")
        self.assertIn(("lake", None), kinds("a desert oasis with palm trees and a small lake"))
        self.assertIn(("prop", "pool"), kinds("a modern villa with a swimming pool"))
        self.assertIn(("prop", "tent"), kinds("a desert with a few rocks and a tent"))
        self.assertEqual(sum(t == "prop" and k == "bench" for t, k in kinds("a meadow with a bench")), 1)
        self.assertEqual(sum(t == "prop" and k == "barrel" for t, k in kinds("a camp with barrels")), 3)
        self.assertFalse([k for k in kinds("trees") if k[0] == "building"])           # no unrequested cabin
        self.assertFalse([k for k in kinds("an empty field") if k[0] == "building"])
        self.assertTrue([k for k in kinds("a research station on a snowy plain") if k[0] == "building"])
        self.assertEqual(shape("the sea"), "island")
        self.assertEqual(SP.unsupported_in("a lighthouse and a boat by a dock"), ["lighthouse", "dock", "boat"])
        s = dict(config.DEFAULTS, model_path=str(Path(self.tmp.name) / "none.gguf"))
        self.assertIn("lighthouse", SP.plan("a lighthouse on a rock", O.empty_manifest(), s, create=True)[2])

    def test_14_procedural_helpers(self):
        m, _ = O.apply_ops(O.empty_manifest(), base_ops())
        H = P.make_height_fn(m)
        self.assertLess(H(0, 35), -0.3)      # river carved
        self.assertEqual(H(3, 3), H(3, 3))  # deterministic
        import random
        f = [o for o in m["objects"].values() if o["type"] == "forest"][0]
        pts = P.scatter_points(f["params"], P.avoid_zones(m, f["params"]), H, random.Random(1), "tree")
        self.assertTrue(all(((x) ** 2 + (y) ** 2) ** .5 > 6 for x, y, _ in pts))


@unittest.skipUnless(BLENDER, "Blender not found - set BLENDER_EXE or data/settings.json")
class BlenderSmoke(unittest.TestCase):
    def test_smoke_terrain_cabin_trees_lighting_save_export(self):
        from blender_engine import BlenderEngine
        with tempfile.TemporaryDirectory() as td:
            p = SM.Project.create(td, "smoke")
            p.apply([{"op": "CREATE_OBJECT", "type": "terrain", "params": {"size": 80}},
                     {"op": "CREATE_OBJECT", "type": "building", "position": [0, 0], "params": {"style": "cabin"}},
                     {"op": "CREATE_OBJECT", "type": "forest", "params": {"count": 12, "radius": 30}},
                     {"op": "UPDATE_LIGHTING", "preset": "sunset", "fog": .3}])
            eng = BlenderEngine(BLENDER)
            p.sync(eng)
            self.assertGreater(p.blend_path.stat().st_size, 10000)
            glb = eng.export(p.path, "glb")
            self.assertEqual(glb.read_bytes()[:4], b"glTF")
            # incremental edit + undo through real Blender
            p.apply([{"op": "DELETE_OBJECT", "target": [i for i, o in p.manifest["objects"].items() if o["type"] == "forest"][0]}])
            p.sync(eng)
            p.undo()
            p.sync(eng)
            self.assertTrue(p.is_synced())



@unittest.skipUnless(BLENDER, "Blender not found - set BLENDER_EXE or data/settings.json")
class BlenderAllGenerators(unittest.TestCase):
    """Builds every object type/style/species/prop and every terrain shape in real Blender (about 7 runs)."""

    def sync_ok(self, ops, name):
        from blender_engine import BlenderEngine
        with tempfile.TemporaryDirectory() as td:
            p = SM.Project.create(td, name)
            p.apply(ops)
            p.sync(BlenderEngine(BLENDER))
            self.assertGreater(p.blend_path.stat().st_size, 5000)

    def test_every_object_type(self):
        C = lambda typ, pos=None, **params: {"op": "CREATE_OBJECT", "type": typ, "position": pos or [0, 0], "params": params}
        ops = [C("terrain", size=200, shape="hills")]
        ops += [C("building", [-70 + 20 * i, -60], style=s) for i, s in
                enumerate(["cabin", "house", "stone", "concrete", "ruin", "hut", "villa"])]
        ops += [C("forest", kind="tree", species=s, count=15, radius=60) for s in ("pine", "broadleaf", "palm", "dead")]
        ops += [C("forest", kind=k, count=15, radius=60) for k in ("bush", "rock", "grass")]
        ops += [C("road"), C("river"), C("lake", [40, -30]), C("bridge", [0, 33], ), C("fence"), C("cliff", [-60, 60])]
        ops += [C("prop", [-40 + 10 * i, 20], kind=k) for i, k in enumerate(
            ["barrel", "crate", "bench", "table", "chair", "lamp", "tent", "pool", "umbrella", "sunbed"])]
        ops += [{"op": "UPDATE_LIGHTING", "preset": "sunset", "fog": .3}, {"op": "UPDATE_MATERIAL", "target": "all", "season": "winter"}]
        self.sync_ok(ops, "allobjects")

    def test_every_terrain_shape(self):
        for shape in ("hills", "basin", "plains", "mountains", "island", "volcano"):
            with self.subTest(shape=shape):
                ocean = shape in ("island", "volcano")
                self.sync_ok([{"op": "CREATE_OBJECT", "type": "terrain",
                               "params": {"size": 240, "shape": shape, "water": "ocean" if ocean else "none",
                                          "peak": 2.5 if shape == "island" else 0}},
                              {"op": "CREATE_OBJECT", "type": "forest", "params": {"count": 20, "radius": 60}}], "shape_" + shape)

if __name__ == "__main__":
    unittest.main(verbosity=2)

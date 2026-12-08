# Local 3D Environment Generator (Blender + Streamlit)

Type a scene description, get **real editable 3D geometry** in Blender (terrain, buildings, vegetation, roads, rivers,
bridges, fences, cliffs, props, lighting, fog), edit it with plain-language instructions, undo/redo, save, and export
to `.blend` / `.glb` / `.fbx`. Everything runs locally; no API keys, no cloud, no internet needed after setup.

## Status: what has and hasn't been verified
- **Verified (automated, run in a sandbox without Blender):** manifest, validator, operations, undo/redo,
  persistence, incremental diff logic, rule-based planner, height/scatter math (18 tests).
- **Written but NOT yet run against real Blender:** `procedural.py` (all bpy geometry), the Blender subprocess,
  `.blend` save, GLB/FBX export, rendering. The smoke test (`BlenderSmoke`) covers these and runs automatically once
  Blender is found. **Run it first** (below) and report any traceback; Blender API details vary slightly by version.
- The LLM path (llama.cpp) is implemented but untested here; the rule-based planner works without it.

## What it can generate
- **Terrain shapes:** `hills` (default rolling land), `basin` (hills ringing a flat centre), `plains`, `mountains`,
  `island` (sea, irregular coast, sand beaches) and `volcano` (island with a cone, crater, dark rock and a lava pool).
  Islands/volcanoes use `water: ocean`. Buildings and pools get **level ground** automatically.
- **Vegetation:** pine, broadleaf, **palm** and dead trees, bushes, rocks, grass (with `max_height` to keep palms on low ground).
- **Buildings:** cabin, house, stone, concrete, ruin, **hut** (thatched bungalow), **villa** (modern white resort building).
- **Props:** barrel, crate, bench, table, chair, lamp, tent, **pool, umbrella, sunbed**.
- Example prompts: *"A volcanic island with beaches, palm trees and a resort"*, *"alpine mountain lodge by a river"*,
  *"desert village with a road"*, *"a valley surrounded by hills with a cabin and fog"*.
- Without the LLM, the rule-based planner recognises these themes by keyword. With the LLM, free-form prompts work
  better; buildings/props it places in the sea are automatically moved onto land. Everything the planner can make
  is limited to the generators above (see Known limitations).

## Fog
Fog is **off by default** and only added when the prompt asks for it ("fog", "mist", "haze"). The slider is capped so
that even at maximum the view stays ~80 m clear; an earlier version used a far denser world volume that rendered black.
If a render is ever black, set World -> Volume to None in Blender to rule fog out.

## Requirements
Windows 11, Python 3.10+, Blender 3.6+ (4.x recommended), ~2 GB free disk (+2 GB for the optional model).
NVIDIA GPU is optional (the LLM runs on CPU by default; Blender renders use whatever its defaults allow).

## Install (Windows, PowerShell)
```powershell
cd path\to\project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
**Blender:** install from blender.org. The app auto-detects `C:\Program Files\Blender Foundation\Blender *\blender.exe`
and `blender` on PATH. Otherwise set it in the app sidebar, `data/settings.json` (`"blender_exe"`), or the
`BLENDER_EXE` environment variable.

**Optional local LLM** (better understanding of free-form prompts/edits):
1. `pip install llama-cpp-python` (CPU build; this may need Visual Studio Build Tools to compile on Windows. If it
   fails, skip it - the rule-based planner still works.)
2. Download a GGUF yourself, e.g. *Qwen2.5-3B-Instruct* `Q4_K_M` (about 2 GB, from its Hugging Face GGUF repo), and
   put it in `data/models/`, or set its path in the sidebar. Nothing is downloaded automatically.
3. `LLM GPU layers` = 0 means CPU. A 3B Q4_K_M model should fit in 6 GB VRAM if you raise it, but that needs a
   CUDA build of llama-cpp-python and is untested here. Blender and the LLM are never run at the same time.

## Run
```powershell
python -m unittest discover -s tests -v     # core tests + Blender smoke test (skipped if Blender not found)
streamlit run app.py
```
1. Sidebar: create a project. 2. **Create Scene** tab: edit the prompt, click Generate (the first build takes a while).
3. **Scene Preview**: render from several cameras, or "Open scene in Blender" for real navigation.
4. **Scene Editor**: type e.g. *"Remove the trees around the cabin"*, *"Make the river twice as wide"*,
   *"Add a bridge across the river"*, *"Make the lighting look like sunset"*, *"Make the environment look like winter"*,
   *"Replace the stone house with a wooden cabin"*, *"Move the cabin closer to the river"*. Or select an object and
   edit its transform/parameters, regenerate or delete it. Undo/Redo at the top.
5. **Export**: `.blend`, `.glb`, `.fbx`. Files land in `data/projects/<name>/exports/`.

## How it works
`scene_planner` (LLM or rules) -> **operations** (JSON, validated; the LLM never writes code) -> `scene_manager`
(manifest + version snapshots + log) -> `blender_engine` runs `blender -b -P procedural.py` with only the *diff*.
Each object has a stable ID (`obj_xxxxxxxx`) stored in the manifest and as a custom property `sid` on every Blender
object. Vegetation uses shared mesh data per variant (instancing). Generation is seeded, so unchanged objects rebuild
identically. Changing terrain/river/lake/road rebuilds everything placed on the ground (heights depend on them);
other edits only rebuild the object (plus vegetation that avoids buildings/bridges/cliffs).

Project files (`data/projects/<name>/`): `manifest.json`, `scene.blend`, `synced.json`, `state.json`,
`history/vNNNN.json` (every version = undo/redo + checkpoints), `ops.log` (every applied/rejected operation).
`scene.blend` is written to a temp file and swapped in atomically, so an interrupted run can't corrupt it; if Blender
is unavailable, edits are still saved to the manifest and **Rebuild** catches Blender up later.

## Known limitations
- Preview is a Blender render (Eevee/Workbench), not an embedded interactive viewer.
- Optional image-to-3D (TripoSR) is **not implemented**; TripoSR needs roughly 6+ GB VRAM in practice, which is
  borderline for an RTX 4050 6 GB. The core app does not need it.
- Rule-based planner understands the common phrasings only; the LLM handles freer language but a 3B model can
  misidentify targets (invalid output is rejected and retried, then falls back to rules).
- Terrain is a heightfield; buildings are low-poly modules; no interiors. Max 1500 instances per vegetation group.
- If your prompt names something with no generator (lighthouse, boat, dock, city...), the app says so in the planner note instead of silently dropping it.
- Only the built-in generators exist (no statues, vehicles, boats, docks...). Palms and lava are stylised low-poly.
- Moving a building rebuilds all ground-dependent objects (it re-levels the terrain under itself); other edits stay incremental.
- Materials are flat colours (no image textures).

## Troubleshooting
- *"Blender executable not found"*: set the path in the sidebar. *"Blender produced no result"*: run
  `blender -b --factory-startup -P procedural.py` manually to see the error, and check your Blender version.
- *Render fails or is black*: Eevee needs a working GPU driver; the code falls back to Workbench if Eevee is missing.
- *llama-cpp-python won't install*: skip it; or use a prebuilt wheel matching your Python version.
- Rejected edits are listed in the red error box and in `ops.log`; the scene is left unchanged.

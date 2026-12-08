"""Streamlit UI.  Run:  streamlit run app.py"""
import json
from pathlib import Path

import streamlit as st

import config, operations as O, scene_manager as SM, scene_planner as SP
from blender_engine import BlenderEngine, BlenderError

st.set_page_config(page_title="Local 3D Environment Generator", layout="wide")
settings = config.load_settings()
config.PROJECTS.mkdir(parents=True, exist_ok=True)
ss = st.session_state
ss.setdefault("project", None)
ss.setdefault("msg", None)


def engine():
    exe = config.find_blender(settings)
    return BlenderEngine(exe, settings["blender_timeout"]) if exe else None


def run_and_sync(ops, label):
    """Apply ops (validated, all-or-nothing), then sync Blender. Errors are shown, never swallowed."""
    p = ss.project
    try:
        with st.status("Applying changes...", expanded=True) as status:
            summary = p.apply(ops, label)
            st.write("; ".join(summary[:8]) + (" ..." if len(summary) > 8 else ""))
            eng = engine()
            if eng is None:
                status.update(label="Saved to manifest; Blender not configured - not built yet", state="error")
            else:
                st.write("Building geometry in Blender (first build can take a minute)...")
                p.sync(eng)
                status.update(label="Done", state="complete")
    except (O.OpError, BlenderError, OSError) as e:
        st.error(f"{type(e).__name__}: {e}")


def history_action(fn):
    try:
        fn()
        eng = engine()
        if eng:
            ss.project.sync(eng)
    except (O.OpError, BlenderError) as e:
        st.error(str(e))


# ------------------------------------------------------------------ sidebar: settings + projects
with st.sidebar:
    st.header("Projects")
    names = SM.list_projects(config.PROJECTS)
    new = st.text_input("New project name")
    if st.button("Create project") and new:
        try:
            ss.project = SM.Project.create(config.PROJECTS, new)
        except (ValueError, FileExistsError) as e:
            st.error(str(e))
    if names:
        sel = st.selectbox("Open existing", names, index=names.index(ss.project.path.name) if ss.project and ss.project.path.name in names else 0)
        if st.button("Open"):
            ss.project = SM.Project.open(config.PROJECTS, sel)
    st.divider()
    st.header("Settings")
    exe = st.text_input("Blender executable", settings["blender_exe"] or config.find_blender(settings) or "")
    model = st.text_input("GGUF model path (optional)", settings["model_path"],
                          help="e.g. Qwen2.5-3B-Instruct Q4_K_M. Empty = rule-based planner.")
    gpu = st.number_input("LLM GPU layers (0 = CPU only)", 0, 99, int(settings["n_gpu_layers"]))
    if st.button("Save settings"):
        settings.update(blender_exe=exe, model_path=model, n_gpu_layers=int(gpu))
        config.save_settings(settings)
        st.success("Saved")
    st.caption(f"Blender: {'found' if engine() else 'NOT found'} | LLM: "
               f"{'model found' if config.find_model(settings) else 'none (rule-based)'}")

p = ss.project
st.title("Local 3D Environment Generator")
if p is None:
    st.info("Create or open a project in the sidebar to begin.")
    st.stop()
st.caption(f"Project **{p.path.name}** - version {p.state['cursor']} - "
           f"{len(p.manifest['objects'])} objects - Blender scene {'up to date' if p.is_synced() else 'OUT OF DATE'}")

tab_create, tab_edit, tab_prev, tab_exp = st.tabs(["Create Scene", "Scene Editor", "Scene Preview", "Export"])

# ------------------------------------------------------------------ create
with tab_create:
    prompt = st.text_area("Describe the environment", height=120, value="Create an abandoned research facility in a "
                          "dense forest, with a concrete building, broken windows, overgrown vegetation, a road, "
                          "surrounding hills and atmospheric fog.")
    c1, c2, c3 = st.columns(3)
    style = c1.selectbox("Style", ["realistic", "stylized", "tropical", "winter", "desert", "sunset"])
    cx = c2.select_slider("Complexity", ["low", "medium", "high"], "medium")
    size = c3.slider("Terrain size (m)", 60, 400, 160, 10)
    if st.button("Generate", type="primary"):
        if p.manifest["objects"]:
            st.warning("Scene already has objects - generation adds to it. Create a new project for a clean scene.")
        ops, src, note = SP.plan(prompt, p.manifest, settings, create=True, style=style, complexity=cx, size=size)
        st.caption(f"Planner: {src}. {note}")
        run_and_sync(ops, f"generate: {prompt[:50]}")

# ------------------------------------------------------------------ editor
with tab_edit:
    left, right = st.columns([1, 1])
    with left:
        b1, b2 = st.columns(2)
        if b1.button("Undo", disabled=not p.can_undo()):
            history_action(p.undo); st.rerun()
        if b2.button("Redo", disabled=not p.can_redo()):
            history_action(p.redo); st.rerun()
        st.subheader("Hierarchy")
        rows = p.describe()
        for coll in sorted({r["collection"] for r in rows}):
            with st.expander(coll, expanded=True):
                for r in [x for x in rows if x["collection"] == coll]:
                    st.text(f"{r['name']}  [{r['type']}]  {r['id']}  @ ({r['position'][0]:.0f}, {r['position'][1]:.0f})")
        sc = p.manifest["scene"]
        st.caption(f"Lighting: {sc['lighting']} | fog {sc['fog']} | season {sc['season']}")
        with st.expander("Version history"):
            for i, v in enumerate(p.state["versions"]):
                st.text(("-> " if i == p.state["cursor"] else "   ") + f"v{i}: {v['label']}")
    with right:
        st.subheader("Natural-language edit")
        ids = list(p.manifest["objects"])
        selected = st.selectbox("Selected object (optional; 'regenerate the selected ...' uses it)", [""] + ids,
                                format_func=lambda i: "" if not i else f"{p.manifest['objects'][i]['name']} ({i})")
        text = st.text_input("Instruction", placeholder="Make the river twice as wide")
        if st.button("Apply instruction") and text:
            ops, src, note = SP.plan(text, p.manifest, settings, selected=selected or None)
            st.caption(f"Planner: {src}. {note}")
            if not ops:
                st.warning("I couldn't turn that into a valid change. Try rephrasing, or edit the object directly below.")
            else:
                with st.expander("Operations"):
                    st.json(ops)
                run_and_sync(ops, text)
        st.subheader("Direct edit")
        if selected:
            o = p.manifest["objects"][selected]
            name = st.text_input("Name", o["name"])
            c1, c2 = st.columns(2)
            x = c1.number_input("X", value=float(O.center(o)[0]))
            y = c2.number_input("Y", value=float(O.center(o)[1]))
            rz = c1.number_input("Rotation Z (deg)", value=float(o["rotation_z"]))
            scl = c2.number_input("Scale", 0.1, 10.0, float(o["scale"]))
            params = st.text_area("Parameters (JSON)", json.dumps(o["params"], indent=1), height=200)
            cA, cB, cC = st.columns(3)
            if cA.button("Apply"):
                try:
                    ops = [{"op": "UPDATE_OBJECT", "target": selected, "name": name, "rotation_z": rz,
                            "scale": scl, "params": json.loads(params)},
                           {"op": "MOVE_OBJECT", "target": selected, "position": [x, y]}]
                    if o["params"].get("points"):
                        ops[1] = {"op": "MOVE_OBJECT", "target": selected, "position": [x, y]}
                    run_and_sync(ops, f"edit {o['name']}")
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")
            if cB.button("Regenerate"):
                run_and_sync([{"op": "REGENERATE_OBJECT", "target": selected}], f"regenerate {o['name']}")
            if cC.button("Delete"):
                run_and_sync([{"op": "DELETE_OBJECT", "target": selected}], f"delete {o['name']}")
        else:
            st.caption("Select an object above.")
        if not p.is_synced() and engine() and st.button("Rebuild Blender scene from manifest"):
            try:
                p.sync(engine())
            except BlenderError as e:
                st.error(str(e))

# ------------------------------------------------------------------ preview
with tab_prev:
    st.caption("This is a rendered preview from Blender (not an interactive viewer). For full 3D navigation, "
               "open the scene in Blender.")
    angle = st.radio("Camera", ["overview", "front", "side", "top"], horizontal=True)
    c1, c2 = st.columns(2)
    if c1.button("Render preview"):
        eng = engine()
        if not eng or not p.blend_path.exists():
            st.error("Blender is not configured or the scene has not been built yet.")
        else:
            try:
                if not p.is_synced():
                    p.sync(eng)
                with st.spinner("Rendering..."):
                    st.image(str(eng.render(p.path, p.manifest, angle)))
            except BlenderError as e:
                st.error(str(e))
    if c2.button("Open scene in Blender"):
        eng = engine()
        if eng and p.blend_path.exists():
            eng.open_in_blender(p.path)
            st.success("Launched Blender (orbit with middle mouse, select objects by clicking).")
        else:
            st.error("Blender not configured or no scene yet.")

# ------------------------------------------------------------------ export
with tab_exp:
    eng = engine()
    for fmt, label in (("blend", "Blender project (.blend)"), ("glb", "glTF binary (.glb)"), ("fbx", "FBX (.fbx)")):
        if st.button(f"Export {label}", key=fmt):
            if not eng or not p.blend_path.exists():
                st.error("Build the scene in Blender first (Blender must be configured).")
            else:
                try:
                    if not p.is_synced():
                        p.sync(eng)
                    out = eng.export(p.path, fmt)
                    st.success(f"Saved to {out}")
                    st.download_button("Download", out.read_bytes(), out.name, key="dl" + fmt)
                except BlenderError as e:
                    st.error(str(e))
    st.caption(f"Project folder: {p.path}")

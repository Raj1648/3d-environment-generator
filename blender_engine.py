"""Runs Blender as a subprocess. bpy is never imported here."""
import json, os, shutil, subprocess, tempfile
from pathlib import Path

import operations as ops_mod

PROC = Path(__file__).with_name("procedural.py")


class BlenderError(RuntimeError):
    pass


class BlenderEngine:
    def __init__(self, exe, timeout=900):
        if not exe or not Path(exe).is_file():
            raise BlenderError("Blender executable not found. Set it in the sidebar or BLENDER_EXE.")
        self.exe, self.timeout = exe, timeout

    def _run(self, job):
        with tempfile.TemporaryDirectory() as td:
            job = dict(job, result=str(Path(td) / "result.json"))
            jp = Path(td) / "job.json"
            jp.write_text(json.dumps(job), encoding="utf-8")
            cmd = [self.exe, "-b", "--factory-startup", "-P", str(PROC), "--", str(jp)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                raise BlenderError(f"Blender timed out after {self.timeout}s")
            rp = Path(job["result"])
            if not rp.exists():
                raise BlenderError("Blender produced no result (exit %s):\n%s" % (r.returncode, (r.stderr or r.stdout)[-1500:]))
            res = json.loads(rp.read_text(encoding="utf-8"))
            if not res.get("ok"):
                raise BlenderError(res.get("error", "unknown Blender error")[-2000:])

    def sync(self, project_dir, upsert, remove, manifest):
        blend, tmp = Path(project_dir) / "scene.blend", Path(project_dir) / "scene.tmp.blend"
        self._run({"action": "sync", "blend": str(blend), "out_blend": str(tmp), "upsert": upsert,
                   "remove": remove, "manifest": manifest, "collections": ops_mod.COLLECTION})
        os.replace(tmp, blend)  # atomic: an interrupted run never corrupts scene.blend
        Path(str(tmp) + "1").unlink(missing_ok=True)

    def export(self, project_dir, fmt):
        pd = Path(project_dir)
        out = pd / "exports" / f"{pd.name}.{fmt}"
        out.parent.mkdir(exist_ok=True)
        if fmt == "blend":
            shutil.copyfile(pd / "scene.blend", out)
        else:
            self._run({"action": "export", "blend": str(pd / "scene.blend"), "format": fmt, "out": str(out)})
        if not out.exists():
            raise BlenderError(f"Export produced no file: {out}")
        return out

    def render(self, project_dir, manifest, angle="overview"):
        pd = Path(project_dir)
        out = pd / f"preview_{angle}.png"
        self._run({"action": "render", "blend": str(pd / "scene.blend"), "manifest": manifest, "angle": angle,
                   "out": str(out)})
        return out

    def open_in_blender(self, project_dir):
        subprocess.Popen([self.exe, str(Path(project_dir) / "scene.blend")])

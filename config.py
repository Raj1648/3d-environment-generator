"""Settings and Blender/model discovery. No hardcoded install paths: everything is overridable."""
import glob, json, os, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROJECTS = DATA / "projects"
SETTINGS_FILE = DATA / "settings.json"
DEFAULTS = {"blender_exe": "", "model_path": "", "n_gpu_layers": 0, "n_ctx": 4096,
            "blender_timeout": 900, "llm_retries": 2}


def load_settings():
    s = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return s


def save_settings(s):
    DATA.mkdir(exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def find_blender(settings=None):
    """Order: BLENDER_EXE env var, settings.json, PATH, common Windows/Linux/macOS locations."""
    s = settings or load_settings()
    cands = [os.environ.get("BLENDER_EXE", ""), s.get("blender_exe", ""), shutil.which("blender") or ""]
    for pattern in (r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
                    r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
                    "/usr/bin/blender", "/Applications/Blender.app/Contents/MacOS/Blender"):
        cands += sorted(glob.glob(pattern), reverse=True)
    for c in cands:
        if c and Path(c).is_file():
            return str(c)
    return None


def find_model(settings=None):
    s = settings or load_settings()
    p = s.get("model_path", "")
    if p and Path(p).is_file():
        return p
    found = sorted((DATA / "models").glob("*.gguf"))
    return str(found[0]) if found else None

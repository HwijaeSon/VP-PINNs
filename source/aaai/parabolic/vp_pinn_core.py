"""Import alias for the unchanged supplementary ``vp_pinn_core (3).py``."""
import importlib.util
from pathlib import Path
import sys

_path = Path(__file__).with_name("vp_pinn_core (3).py")
_spec = importlib.util.spec_from_file_location("_supplementary_parabolic_core", _path)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
globals().update({name: value for name, value in vars(_module).items() if not name.startswith("_")})

"""
Root proxy launcher for EDXSO School Influencer Discovery Tool.
Allows running `streamlit run app.py` directly from workspace root.
"""

import os
import sys

# Add subfolder to sys.path first so internal modules resolve cleanly
subfolder = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "edxso-school-influencer-discovery")
)
if subfolder in sys.path:
    sys.path.remove(subfolder)
sys.path.insert(0, subfolder)

# Execute subfolder app with its own __file__ path
app_path = os.path.join(subfolder, "app.py")
with open(app_path, "r", encoding="utf-8") as f:
    code = f.read()

exec_globals = dict(globals())
exec_globals["__file__"] = app_path
exec_globals["__name__"] = "__main__"
exec(compile(code, app_path, "exec"), exec_globals)

"""
Root proxy launcher for EDXSO School Influencer Discovery Tool.
Allows running `streamlit run app.py` directly from workspace root.
"""

import os
import runpy
import sys

# Add subfolder to sys.path
subfolder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edxso-school-influencer-discovery")
if subfolder not in sys.path:
    sys.path.insert(0, subfolder)

# Execute subfolder app with its own __file__ context
app_path = os.path.join(subfolder, "app.py")
runpy.run_path(app_path, run_name="__main__")

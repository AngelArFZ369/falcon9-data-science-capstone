"""Author and execute the launch-site notebook in the dataset directory."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent
BASE = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets"

contents = nbf.v4.new_notebook(
    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    cells=[
        nbf.v4.new_markdown_cell(
            """# Mapping Falcon 9 launch sites and landing outcomes
The 56 records in the IBM Module 3 snapshot span June 2010 to June 2018. Four labels are present across the California and Florida areas. The separate CCAFS LC-40 and CCAFS SLC-40 labels follow the course CSV. Class 1 means a successful landing. Class 0 includes unsuccessful landings and non-attempts.

The notebook and the [Dash app](spacex_dashboard.py) use the same 56-flight scope. Run every cell from this folder with `folium`, `pandas` and `ipykernel` installed, or run `python launch_site_maps.py` to recreate the standalone maps. The maps require an internet connection for basemap tiles and Leaflet libraries."""
        ),
        nbf.v4.new_code_cell(
            """import json

import pandas as pd

from launch_site_maps import (
    LANDMARK_PATH,
    build_outcome_map,
    build_proximity_map,
    build_site_map,
    read_launches,
    summarize_sites,
)

launches = read_launches()
site_summary = pd.DataFrame.from_dict(summarize_sites(launches), orient="index")
site_summary.index.name = "Launch site"
site_summary["Success rate (%)"] = (100 * site_summary["successful"] / site_summary["total"]).round(1)
site_summary.drop(columns="location").sort_values("successful", ascending=False)"""
        ),
        nbf.v4.new_markdown_cell("## Sites across the United States\nThe national view locates the Florida and California groups. Zoom in to distinguish nearby Florida markers and read the per-site counts."),
        nbf.v4.new_code_cell("build_site_map(launches)"),
        nbf.v4.new_markdown_cell("## Flight outcomes\nSelect a cluster to inspect its individual launch records. Green represents a successful landing and red represents class 0. Select a pin to see the recorded date and outcome."),
        nbf.v4.new_code_cell("build_outcome_map(launches)"),
        nbf.v4.new_markdown_cell(
            """## Proximity to geographic features
The KSC location shown is the reference point supplied in the IBM CSV. The measurements are straight-line distances from that coordinate to nearby mapped shoreline, railway and secondary road geometry and to the Census internal point for Titusville. They are approximate distances for geographic context and do not describe accessibility or explain the landing outcome. See the URLs and geographic extent in `data/ksc_landmarks.json`."""
        ),
        nbf.v4.new_code_cell(
            """landmarks = json.loads(LANDMARK_PATH.read_text(encoding="utf-8"))
distances = pd.DataFrame(landmarks["targets"])[["label", "distance_km"]]
distances.rename(columns={"label": "Mapped feature", "distance_km": "Approximate distance (km)"}).round(2)"""
        ),
        nbf.v4.new_code_cell("build_proximity_map(launches)"),
        nbf.v4.new_markdown_cell(
            f"""## Sources
- [IBM Skills Network geographic dataset]({BASE}/spacex_launch_geo.csv)
- [IBM Skills Network dashboard dataset]({BASE}/spacex_launch_dash.csv)
- [U.S. Census Bureau TIGERweb](https://tigerweb.geo.census.gov/)
- © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), Open Database License, for basemap and coastline data."""
        ),
    ],
)

path = ROOT / "Launch_Site_Maps.ipynb"
nbf.write(contents, path)
client = NotebookClient(contents, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
client.execute()
nbf.validate(contents)
nbf.write(contents, path)
print(path)

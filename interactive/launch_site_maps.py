"""Folium views of the IBM Module 3 Falcon 9 launch-site data."""

import csv
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import folium
from branca.element import Element
from folium.plugins import MarkerCluster, MousePosition


ROOT = Path(__file__).resolve().parent
GEO_PATH = ROOT / "data" / "spacex_launch_geo.csv"
LANDMARK_PATH = ROOT / "data" / "ksc_landmarks.json"
KSC = "KSC LC-39A"
SITE_COLORS = {
    "KSC LC-39A": "#007F83",
    "CCAFS LC-40": "#295B9B",
    "VAFB SLC-4E": "#D2792B",
    "CCAFS SLC-40": "#835AC1",
}
OUTCOME_COLORS = {1: "green", 0: "red"}


def read_launches(path=GEO_PATH):
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def summarize_sites(launches):
    by_site = defaultdict(list)
    for flight in launches:
        by_site[flight["Launch Site"]].append(flight)
    summary = {}
    for site, flights in by_site.items():
        counts = Counter(int(flight["class"]) for flight in flights)
        summary[site] = {
            "location": [float(flights[0]["Lat"]), float(flights[0]["Long"])],
            "successful": counts[1],
            "not_successful": counts[0],
            "total": len(flights),
        }
    return summary


def base_map(center, zoom):
    return folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)


def add_context_card(site_map, heading, lines):
    items = "".join(f"<div style='margin-top:5px'>{item}</div>" for item in lines)
    card = f"""
    <aside style='position:fixed;top:14px;right:14px;z-index:9999;background:#fff;
      color:#15304b;font:15px Segoe UI,Arial,sans-serif;margin:0;padding:13px 16px;
      border-radius:9px;border:1px solid #d8e0e9;box-shadow:0 2px 10px #8894a244'>
      <strong style='font-size:18px'>{heading}</strong>{items}</aside>"""
    site_map.get_root().html.add_child(Element(card))


def build_site_map(launches):
    summary = summarize_sites(launches)
    site_map = base_map([32, -99], 5)
    for site, item in summary.items():
        lat, lon = item["location"]
        color = SITE_COLORS[site]
        label = f"{site} · {item['successful']}/{item['total']} successful"
        folium.CircleMarker(
            location=(lat, lon), radius=8, color="white", weight=2,
            fill=True, fill_color=color, fill_opacity=1,
            tooltip=label, popup=folium.Popup(escape(label), max_width=250),
        ).add_to(site_map)
    site_map.fit_bounds([item["location"] for item in summary.values()], padding=(95, 70), max_zoom=6)
    lines = [f"<span style='color:{SITE_COLORS[site]}'>●</span> {site} · {item['successful']}/{item['total']} successful"
             for site, item in summary.items()]
    lines.append("Florida sites overlap at national scale.")
    add_context_card(site_map, "Launch sites · 56 records", lines)
    return site_map


def build_outcome_map(launches):
    summary = summarize_sites(launches)
    site_map = base_map([28.57, -80.61], 11)
    site_map.fit_bounds([[28.52, -80.71], [28.63, -80.51]], padding=(40, 40), max_zoom=12)
    cluster = MarkerCluster(name="Flight outcomes", maxClusterRadius=29, spiderfyOnEveryZoom=True).add_to(site_map)
    for flight in launches:
        color = OUTCOME_COLORS[int(flight["class"])]
        site = flight["Launch Site"]
        tooltip = f"Flight {flight['Flight Number']} · {flight['Date']}"
        detail = f"{site} | {tooltip} | {flight['Landing Outcome']}"
        folium.Marker(
            location=(float(flight["Lat"]), float(flight["Long"])),
            tooltip=tooltip, popup=folium.Popup(escape(detail), max_width=290),
            icon=folium.Icon(color=color, icon="ok" if int(flight["class"]) else "remove"),
        ).add_to(cluster)
    for site, item in summary.items():
        label = folium.DivIcon(
            icon_size=(145, 18), icon_anchor=(-18, 35 if site == "CCAFS SLC-40" else -8),
            html=f'<span style="background:white;color:#15304b;font:bold 13px Arial;padding:3px 5px;white-space:nowrap">{site}</span>',
        )
        folium.Marker(item["location"], icon=label, tooltip=site, z_index_offset=-10, interactive=False).add_to(site_map)
    add_context_card(site_map, "Explore flight outcomes", [
        "<span style='color:#25874d'>●</span> Successful landing",
        "<span style='color:#bb493d'>●</span> No successful landing",
        "Select a cluster to expand overlapping flights.",
    ])
    return site_map


def build_proximity_map(launches, path=LANDMARK_PATH):
    ksc_location = summarize_sites(launches)[KSC]["location"]
    details = json.loads(Path(path).read_text(encoding="utf-8"))
    site_map = base_map([28.57, -80.71], 12)
    folium.Marker(
        ksc_location, tooltip=KSC, popup=KSC, icon=folium.Icon(color="darkblue", icon="flag"),
    ).add_to(site_map)
    lines = []
    colors = ["#D2792B", "#835AC1", "#295B9B", "#007F83"]
    for i, target in enumerate(details["targets"]):
        location = [target["latitude"], target["longitude"]]
        distance = f"{target['distance_km']:.2f} km"
        color = colors[i]
        label = f"{target['label']} · {distance}"
        folium.PolyLine([ksc_location, location], weight=3, color=color, tooltip=label).add_to(site_map)
        folium.CircleMarker(
            location, radius=5, fill=True, fill_color=color, fill_opacity=1, color="white", weight=1.5,
            tooltip=label, popup=label,
        ).add_to(site_map)
        lines.append(f"<span style='color:{color}'>●</span> {label}")
    site_map.fit_bounds([[28.48, -80.87], [28.64, -80.59]], padding=(45, 45), max_zoom=12)
    lines.append("Straight-line distance · Census TIGERweb and OpenStreetMap")
    add_context_card(site_map, "LC-39A geographic context", lines)
    MousePosition(separator=" · ", position="bottomleft", num_digits=4).add_to(site_map)
    return site_map


def save_maps(output=ROOT / "maps"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    launches = read_launches()
    build_site_map(launches).save(output / "sites.html")
    build_outcome_map(launches).save(output / "outcomes.html")
    build_proximity_map(launches).save(output / "proximity.html")


if __name__ == "__main__":
    save_maps()

"""Cache source features and straight-line distances for the LC-39A context map."""

import json
from math import cos, radians
from pathlib import Path
from xml.etree import ElementTree

import requests
from shapely.geometry import LineString, Point, mapping, shape
from shapely.ops import nearest_points, transform, unary_union


BASE = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb"
ROOT = Path(__file__).resolve().parent
PAD = (-80.64689529, 28.57325457)
AREA = "-80.86,28.49,-80.52,28.66"
OSM_AREA = "-80.62,28.54,-80.56,28.64"
OSM_URL = "https://api.openstreetmap.org/api/0.6/map"
# Local equirectangular approximation used only over a small area around LC-39A.
LAT_KM = 111.195
LON_KM = LAT_KM * cos(radians(PAD[1]))


def fetch(layer, *, where="1=1", fields="NAME,MTFCC", bounding_box=True, geometry=True):
    url = f"{BASE}/{layer}/query"
    params = {"f": "geojson", "where": where, "outFields": fields, "outSR": 4326, "returnGeometry": str(geometry).lower()}
    if bounding_box:
        params.update({"geometry": AREA, "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"})
    response = requests.get(url, params=params, timeout=22)
    response.raise_for_status()
    data = response.json()
    if "error" in data or data.get("exceededTransferLimit"):
        raise ValueError(f"TIGERweb query failed or was truncated: {layer} {data.get('error')}")
    return data["features"], response.url


def project(x, y, z=None):
    return (x - PAD[0]) * LON_KM, (y - PAD[1]) * LAT_KM


def capture_feature(label, rows, source, *, polygon_boundary=False):
    if not rows:
        raise ValueError(f"No geometries found for {label}")
    geometry = unary_union([shape(row["geometry"]) for row in rows])
    if polygon_boundary:
        geometry = geometry.boundary
    nearest = nearest_points(Point(0, 0), transform(project, geometry))[1]
    return {"label": label, "latitude": nearest.y / LAT_KM + PAD[1], "longitude": nearest.x / LON_KM + PAD[0], "distance_km": nearest.distance(Point(0, 0)), "source": source}


def fetch_osm_coast():
    cache = ROOT / "data" / "osm_coast_ksc_cache.osm"
    url = f"{OSM_URL}?bbox={OSM_AREA}"
    if cache.exists():
        root = ElementTree.parse(cache).getroot()
    else:
        response = requests.get(OSM_URL, params={"bbox": OSM_AREA}, timeout=22)
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
    nodes = {node.attrib["id"]: (float(node.attrib["lon"]), float(node.attrib["lat"])) for node in root.findall("node")}
    coastline = [way for way in root.findall("way") if way.find("tag[@k='natural'][@v='coastline']") is not None]
    features = [{"geometry": mapping(LineString([nodes[nd.attrib["ref"]] for nd in way.findall("nd")]))} for way in coastline]
    return features, url


def main():
    coast, coast_url = fetch_osm_coast()
    rail, rail_url = fetch("Transportation_LargeScale/MapServer/3", fields="*")
    roads, road_url = fetch("Transportation_LargeScale/MapServer/1", fields="*")
    city, city_url = fetch("Places_CouSub_ConCity_SubMCD/MapServer/25", where="GEOID = '1271900'", fields="NAME,INTPTLAT,INTPTLON", bounding_box=False, geometry=False)
    print({"coast": len(coast), "rail": len(rail), "roads": len(roads), "city": len(city)}, flush=True)
    if len(city) != 1:
        raise ValueError("TIGERweb did not return Titusville's unique incorporated-place row")
    props = city[0]["properties"]
    city_lon, city_lat = float(props["INTPTLON"]), float(props["INTPTLAT"])
    output = {
        "source_attribution": "U.S. Census Bureau TIGERweb and © OpenStreetMap contributors (ODbL, https://www.openstreetmap.org/copyright), retrieved November 29, 2026",
        "site_coordinate_source": "IBM Skills Network spacex_launch_geo.csv",
        "study_area_lonlat": AREA,
        "method": "Approximate straight-line distances to the mapped feature geometry inside the query extent, and to the Census internal point for Titusville. Road and rail features do not indicate public access or operational state.",
        "targets": [
            capture_feature("Atlantic shoreline", coast, coast_url),
            capture_feature("Nearest mapped rail segment", rail, rail_url),
            capture_feature("Nearest mapped secondary road", roads, road_url),
            {"label": "Titusville Census internal point", "latitude": city_lat, "longitude": city_lon, "distance_km": Point(*project(city_lon, city_lat)).distance(Point(0, 0)), "source": city_url},
        ],
    }
    print(json.dumps(output, indent=2))
    (ROOT / "data" / "ksc_landmarks.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

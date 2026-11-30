"""Reproduce the collection, cleaning, visual EDA and SQL in the capstone."""

import json
from pathlib import Path
import sqlite3
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
IBM = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork"
ROCKETS = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/VbmjUw14jGPt8E8_Hb6lQA/rockets.json"
WIKI = "https://en.wikipedia.org/w/index.php?title=List_of_Falcon_9_and_Falcon_Heavy_launches&oldid=1027686922"
SOURCES = {
    "API_call_spacex_api.json": f"{IBM}/datasets/API_call_spacex_api.json",
    "rockets.json": ROCKETS,
    "dataset_part_1.csv": f"{IBM}/datasets/dataset_part_1.csv",
    "dataset_part_2.csv": f"{IBM}/datasets/dataset_part_2.csv",
    "Spacex.csv": f"{IBM}/labs/module_2/data/Spacex.csv",
    "falcon_history.html": WIKI,
}


def cached_source(name):
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        request = Request(SOURCES[name], headers={"User-Agent": "IBM-Data-Science-Capstone educational analysis/1.0"})
        with urlopen(request, timeout=40) as response:
            path.write_bytes(response.read())
    return path


def collect_api():
    launches = pd.json_normalize(json.loads(cached_source("API_call_spacex_api.json").read_text(encoding="utf-8")))
    rockets = json.loads(cached_source("rockets.json").read_text(encoding="utf-8"))
    launches["date"] = pd.to_datetime(launches["date_utc"], utc=True).dt.date
    eligible = launches[launches["cores"].map(len).eq(1) & launches["payloads"].map(len).eq(1)].copy()
    eligible = eligible[eligible["date"].le(pd.Timestamp("2020-11-13").date())]
    eligible["rocket_name"] = eligible["rocket"].map(lambda code: rockets[code]["name"])
    falcon = eligible[eligible["rocket_name"].eq("Falcon 9")].copy()
    falcon["LandingPad"] = falcon["cores"].map(lambda cores: cores[0]["landpad"])
    details = {
        "raw_records": len(launches),
        "first_static_fire_year": int(launches["static_fire_date_utc"].iat[0][:4]),
        "falcon9_rows": len(falcon),
        "missing_landing_pad": int(falcon["LandingPad"].isna().sum()),
    }
    return falcon[["flight_number", "date", "name", "rocket_name", "LandingPad"]], details


def collect_web():
    # The title and archived revision identify the exact HTML used by the lab.
    soup = BeautifulSoup(cached_source("falcon_history.html").read_bytes(), "lxml")
    columns = ["Flight", "Date (UTC)", "Booster", "Site", "Payload"]
    rows = []
    for table in soup.select("table.wikitable"):
        first_header = table.find("th")
        if first_header is None or "Flight No." not in first_header.get_text(" ", strip=True):
            continue
        for row in table.select("tr"):
            flight = row.find("th", recursive=False)
            cells = row.find_all("td", recursive=False)
            if flight is None or len(cells) < 4:
                continue
            for element in [flight, *cells[:4]]:
                for citation in element.select("sup.reference"):
                    citation.decompose()
            flight_number = flight.get_text(" ", strip=True)
            if not flight_number.isdecimal():
                continue
            rows.append([int(flight_number), *(cell.get_text(" ", strip=True) for cell in cells[:4])])
    return soup.title.get_text(" ", strip=True), pd.DataFrame(rows, columns=columns)


def prepare_data():
    normalized = pd.read_csv(cached_source("dataset_part_1.csv"), parse_dates=["Date"])
    if normalized["FlightNumber"].duplicated().any():
        raise ValueError("The modeling data contains duplicate flight numbers.")
    unsuccessful = {"False ASDS", "False Ocean", "False RTLS", "None ASDS", "None None"}
    normalized["Class"] = (~normalized["Outcome"].isin(unsuccessful)).astype(int)
    supplied = pd.read_csv(cached_source("dataset_part_2.csv"))
    assert normalized["Class"].tolist() == supplied["Class"].tolist()
    normalized["Year"] = normalized["Date"].dt.year
    return normalized


EDA = [
    ("Flight number and launch site", "01_flight_by_site.png", "FlightNumber", "LaunchSite", "CCAFS SLC 40 has 55 records and the broadest flight-number coverage."),
    ("Payload mass and launch site", "02_payload_by_site.png", "PayloadMass", "LaunchSite", "Successes and non-successes overlap in payload mass. Site and mission mix both matter."),
    ("Landing success rate by orbit", "03_orbit_success_rate.png", None, None, "VLEO achieved 12/14 versus 14/27 for GTO. Perfect rates on small samples are uncertain."),
    ("Flight number and orbit", "04_flight_by_orbit.png", "FlightNumber", "Orbit", "VLEO occurs late in this sample, so orbit and flight order are related."),
    ("Payload mass and orbit", "05_payload_by_orbit.png", "PayloadMass", "Orbit", "Heavy payloads cluster in VLEO. Compare mass within orbit before making a general claim."),
    ("Landing success rate by year", "06_annual_success_rate.png", None, None, "The rate rose from 0/3 in 2013 to 9/10 in 2019, with a dip to 11/18 in 2018."),
]


def save_figures(frame):
    FIGURES.mkdir(exist_ok=True)
    colors = {0: "#D87836", 1: "#126F81"}
    short_sites = {"CCAFS SLC 40": "CCAFS SLC-40", "KSC LC 39A": "KSC LC-39A", "VAFB SLC 4E": "VAFB SLC-4E"}
    output = []
    for title, filename, x, y, takeaway in EDA:
        fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
        ax.spines[["top", "right"]].set_visible(False)
        if x:
            categories = sorted(frame[y].unique())
            position = {label: i for i, label in enumerate(categories)}
            for status, label in [(0, "Not successful / no attempt"), (1, "Successful")]:
                selected = frame[frame["Class"].eq(status)]
                ax.scatter(selected[x], selected[y].map(position) + (status - 0.5) * 0.16, s=28,
                           c=colors[status], alpha=0.8, edgecolors="white", linewidths=0.3, label=label)
            ax.set_yticks(range(len(categories)), [short_sites.get(value, value) for value in categories])
            ax.set_xlabel("Sequential flight number" if x == "FlightNumber" else "Payload mass, kg")
            ax.set_ylabel("Launch site" if y == "LaunchSite" else "Orbit")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=2, frameon=False)
            ax.grid(axis="x", alpha=0.16)
        else:
            group = "Orbit" if "orbit" in title else "Year"
            stats = frame.groupby(group)["Class"].agg(["mean", "size", "sum"])
            rate = stats["mean"] * 100
            if group == "Orbit":
                stats = stats.assign(rate=rate).sort_values(["rate", "size"])
                ax.barh(stats.index, stats["rate"], color=colors[1], alpha=0.88)
                for orbit, row in stats.iterrows():
                    ax.text(row["rate"] + 2, orbit, f"{int(row['sum'])}/{int(row['size'])}", va="center", fontsize=9)
                ax.set_xlim(0, 114)
                ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
            else:
                ax.plot(stats.index, rate, "o-", color=colors[1], lw=2.5)
                for year, row in stats.iterrows():
                    ax.annotate(f"{int(row['sum'])}/{int(row['size'])}", (year, row["mean"] * 100),
                                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
                ax.set_xticks(stats.index)
                ax.set_ylim(-4, 104)
                ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
                ax.set_xlabel("Launch year")
                ax.set_ylabel("Landing success rate")
            ax.grid(alpha=0.16)
        destination = FIGURES / filename
        fig.savefig(destination, dpi=145, facecolor="white")
        plt.close(fig)
        output.append({"title": title, "image": f"figures/{filename}", "takeaway": takeaway})
    return output


SQL = [
    ("Which launch-site spellings occur in the source?", """SELECT DISTINCT Launch_Site AS Site FROM launches ORDER BY Site""", "The CSV uses both LC-40 and SLC-40 for the Cape location. These are source spellings."),
    ("What are the first five records at sites beginning with CCA?", """SELECT Date, Launch_Site AS Site, Booster_Version AS Booster FROM launches WHERE Launch_Site LIKE 'CCA%' ORDER BY Date LIMIT 5""", "The earliest Cape rows use the LC-40 spelling."),
    ("How much payload mass did NASA (CRS) launches carry?", """SELECT SUM(PAYLOAD_MASS__KG_) AS [Total mass (kg)] FROM launches WHERE TRIM(Customer) = 'NASA (CRS)'""", "Exact customer labels keep this total consistent with the lab filter."),
    ("What was the average payload mass of F9 v1.1 launches?", """SELECT ROUND(AVG(PAYLOAD_MASS__KG_), 2) AS [Mean mass (kg)] FROM launches WHERE Booster_Version LIKE 'F9 v1.1%'""", "The version prefix includes each associated booster serial."),
    ("When was the first recorded successful ground-pad landing?", """SELECT MIN(Date) AS [First successful ground-pad landing] FROM launches WHERE TRIM(Landing_Outcome) = 'Success (ground pad)'""", "The earliest qualifying landing is dated 2015-12-22 UTC."),
    ("Which boosters landed on a drone ship with 4,000–6,000 kg payloads?", """SELECT DISTINCT TRIM(Booster_Version) AS Booster, PAYLOAD_MASS__KG_ AS [Mass (kg)] FROM launches WHERE TRIM(Landing_Outcome) = 'Success (drone ship)' AND PAYLOAD_MASS__KG_ BETWEEN 4000 AND 6000 ORDER BY [Mass (kg)], Booster""", "This uses the explicitly labeled drone-ship successes and inclusive mass bounds."),
    ("How many records are in each mission outcome?", """SELECT TRIM(Mission_Outcome) AS Outcome, COUNT(*) AS Records FROM launches GROUP BY TRIM(Mission_Outcome) ORDER BY Records DESC, Outcome""", "Mission outcome and first-stage landing outcome are separate fields."),
    ("Which boosters carried the heaviest recorded payload?", """SELECT DISTINCT TRIM(Booster_Version) AS Booster, PAYLOAD_MASS__KG_ AS [Mass (kg)] FROM launches WHERE PAYLOAD_MASS__KG_ = (SELECT MAX(PAYLOAD_MASS__KG_) FROM launches) ORDER BY Booster""", "The query retains every tie at the maximum payload mass."),
    ("Which 2015 records show a failed drone-ship landing?", """SELECT SUBSTR(Date, 6, 2) AS Month, Date, TRIM(Booster_Version) AS Booster, Launch_Site AS Site FROM launches WHERE SUBSTR(Date, 1, 4) = '2015' AND TRIM(Landing_Outcome) = 'Failure (drone ship)' ORDER BY Date""", "The date filter operates on the four-digit ISO year."),
    ("How often did each landing outcome occur through 20 March 2017?", """SELECT TRIM(Landing_Outcome) AS Outcome, COUNT(*) AS Records FROM launches WHERE Date BETWEEN '2010-06-04' AND '2017-03-20' GROUP BY TRIM(Landing_Outcome) ORDER BY Records DESC, Outcome""", "No attempt is a separate source outcome in this historical period."),
]


def run_sql():
    source = pd.read_csv(cached_source("Spacex.csv"), skipinitialspace=True)
    with sqlite3.connect(":memory:") as connection:
        source.to_sql("launches", connection, index=False)
        results = []
        for question, query, takeaway in SQL:
            cursor = connection.execute(query)
            results.append({"question": question, "sql": query, "columns": [column[0] for column in cursor.description],
                            "rows": cursor.fetchall(), "takeaway": takeaway})
    details = {"rows": len(source), "first_date": source["Date"].min(), "last_date": source["Date"].max()}
    return results, details


def main():
    _, collection = collect_api()
    frame = prepare_data()
    eda = save_figures(frame)
    sql, sql_details = run_sql()
    summary = {"collection": collection, "eda": eda, "sql": sql, "sql_details": sql_details,
               "landing_successes": int(frame["Class"].sum()), "launches": len(frame),
               "source_urls": SOURCES}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

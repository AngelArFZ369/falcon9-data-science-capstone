"""Interactive Falcon 9 launch records dashboard for the IBM Module 3 dataset."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "spacex_launch_dash.csv"
SITE_COL = "Launch Site"
MASS_COL = "Payload Mass (kg)"
BOOSTER_COL = "Booster Version Category"
OUTCOME_COL = "class"
SUCCESS_COL = "Successful landing"
NO_SUCCESS_COL = "No successful landing"
ALL = "ALL"
SITE_COLORS = {
    "KSC LC-39A": "#007F83",
    "CCAFS LC-40": "#295B9B",
    "VAFB SLC-4E": "#D2792B",
    "CCAFS SLC-40": "#835AC1",
}
BOOSTER_COLORS = {
    "v1.0": "#687991",
    "v1.1": "#D2792B",
    "FT": "#087E8B",
    "B4": "#6944A8",
    "B5": "#295B9B",
}
OUTCOME_COLORS = {SUCCESS_COL: "#007F83", NO_SUCCESS_COL: "#BB644A"}

launches = pd.read_csv(DATA_PATH)
sites = sorted(launches[SITE_COL].unique())
minimum_mass = int(launches[MASS_COL].min())
maximum_mass = int(launches[MASS_COL].max())

app = Dash(__name__, title="Falcon 9 | Landing outcomes")
server = app.server


def style_figure(fig):
    fig.update_layout(
        template="plotly_white",
        font={"family": "Segoe UI, Arial, sans-serif", "color": "#172C46"},
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 65, "r": 24, "t": 65, "b": 62},
        title={"x": 0.02, "xanchor": "left", "font": {"size": 19}},
        legend={"orientation": "h", "yanchor": "top", "y": -0.20, "x": 0.0},
    )
    return fig


def subset_by_site(site):
    if site == ALL:
        return launches
    return launches.loc[launches[SITE_COL].eq(site)]


def success_breakdown(site):
    frame = subset_by_site(site)
    successful = int(frame[OUTCOME_COL].sum())
    if site == ALL:
        counts = frame.groupby(SITE_COL)[OUTCOME_COL].sum().sort_values(ascending=False)
        labels = counts.index.tolist()
        values = counts.tolist()
        colors = [SITE_COLORS[name] for name in labels]
        title = "Successful landings by site"
    else:
        labels = [SUCCESS_COL, NO_SUCCESS_COL]
        values = [successful, len(frame) - successful]
        colors = [OUTCOME_COLORS[label] for label in labels]
        title = "Landing outcome at " + site

    chart = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            marker={"colors": colors, "line": {"color": "white", "width": 2}},
            hole=0.52,
            sort=False,
            textinfo="value+percent",
            hovertemplate="%{label}<br>%{value} flights (%{percent})<extra></extra>",
        )
    )
    chart.update_layout(title=title)
    style_figure(chart)
    chart.update_layout(margin={"l": 25, "r": 25, "t": 70, "b": 65}, legend_y=-0.07)
    return chart


def payload_outcomes(site, mass_range):
    frame = subset_by_site(site)
    filtered = frame.loc[frame[MASS_COL].between(*mass_range)]
    chart = px.scatter(
        filtered,
        x=MASS_COL,
        y=OUTCOME_COL,
        color=BOOSTER_COL,
        color_discrete_map=BOOSTER_COLORS,
        category_orders={BOOSTER_COL: list(BOOSTER_COLORS)},
        hover_data={SITE_COL: True, "Flight Number": True},
        labels={OUTCOME_COL: "Landing outcome", BOOSTER_COL: "Booster"},
        title="Payload and landing outcome",
    )
    chart.update_traces(marker={"size": 11, "opacity": 0.74, "line": {"width": 0.8, "color": "white"}})
    chart.update_yaxes(
        tickvals=[0, 1], ticktext=["No success", "Success"], range=[-0.3, 1.3], fixedrange=True
    )
    chart.update_xaxes(tickformat=",d", gridcolor="#EBEFF4", fixedrange=True)
    style_figure(chart)
    chart.update_layout(margin={"l": 92, "r": 28, "t": 65, "b": 86})
    if filtered.empty:
        chart.add_annotation(x=0.5, y=0.55, xref="paper", yref="paper", text="No flights in this range", showarrow=False)
    return chart, filtered


app.layout = html.Main(
    [
        html.Header(
            [
                html.P("IBM APPLIED DATA SCIENCE CAPSTONE", className="eyebrow"),
                html.H1("Falcon 9 landing outcomes"),
                html.P("Historical launch records · June 2010 to June 2018", className="subtitle"),
            ]
        ),
        html.Section(
            [
                html.Div(
                    [
                        html.Label("Launch site", htmlFor="site-dropdown"),
                        dcc.Dropdown(
                            id="site-dropdown",
                            options=[{"label": "All sites", "value": ALL}]
                            + [{"label": site, "value": site} for site in sites],
                            value=ALL,
                            clearable=False,
                            searchable=True,
                        ),
                    ]
                ),
                html.Div(
                    [
                        html.Label("Payload range for scatter plot (kg)", htmlFor="payload-range"),
                        dcc.RangeSlider(
                            id="payload-range",
                            min=minimum_mass,
                            max=maximum_mass,
                            step=100,
                            marks={i: f"{i:,}" for i in [0, 2000, 4000, 6000, 8000, maximum_mass]},
                            value=[minimum_mass, maximum_mass],
                            updatemode="drag",
                            tooltip={"placement": "bottom"},
                        ),
                    ]
                ),
            ],
            className="filters",
            **{"aria-label": "Dashboard filters"},
        ),
        html.Div(id="sample-summary", className="sample-summary", role="status"),
        html.Section(
            [
                dcc.Graph(id="landing-pie", config={"displayModeBar": False}),
                dcc.Graph(id="payload-scatter", config={"displayModeBar": False}),
            ],
            className="charts",
        ),
        html.Footer(
            "Source: IBM Skills Network Module 3 (56 flights). Site labels follow the source. "
            "Class 0 includes unsuccessful landings and flights without a landing attempt. Zero mass is retained as recorded."
        ),
    ]
)


@app.callback(
    Output("landing-pie", "figure"),
    Output("payload-scatter", "figure"),
    Output("sample-summary", "children"),
    Input("site-dropdown", "value"),
    Input("payload-range", "value"),
)
def update_charts(site, mass_range):
    chosen_site = subset_by_site(site)
    successful = int(chosen_site[OUTCOME_COL].sum())
    scatter, filtered = payload_outcomes(site, mass_range)
    lo, hi = mass_range
    return success_breakdown(site), scatter, [
        html.Strong(f"{successful} / {len(chosen_site)} successful"),
        html.Span(f"Scatter · {len(filtered)} flights · {lo:,}–{hi:,} kg"),
    ]


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8061, debug=False)

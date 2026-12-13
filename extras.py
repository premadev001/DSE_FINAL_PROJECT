"""
THE AMERICAN WAGE LANDSCAPE
ADDITIONAL VISUALIZATIONS (16-19)

16. Range plot      - occupational pay spread (OEWS national)
17. Bubble chart    - concentration vs. pay across areas (OEWS areas)
18. Violin plot     - county wage distributions (QCEW)
19. Calendar heatmap - monthly labor indicators, missing Oct 2025 shown

Connected to app.py with a short block after TAB_BUILDERS
(see the README section "Additional visualizations").
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

import charts as ch
from insights import insight_box


DATA_DIR = ch.DATA_DIR
SOURCE_OEWS = "Source: BLS Occupational Employment and Wage Statistics (OEWS), May 2024"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

FAMILY_OPTIONS = [
    {"label": "Information - Computer & Mathematical (SOC 15)", "value": "Information"},
    {"label": "Finance - Financial Specialists (SOC 13-2)", "value": "Finance"},
    {"label": "Mining - Extraction Workers (SOC 47-5)", "value": "Mining"},
    {"label": "Manufacturing - Production (SOC 51)", "value": "Manufacturing"},
]

# Chart heights in pixels; the graph container uses the same value
# so charts never spill outside their card.
HEIGHTS = {16: 680, 17: 600, 18: 560, 19: 620}

HEATMAP_OPTIONS = [
    {"label": "Unemployment rate (%)", "value": "unemployment_rate"},
    {"label": "CPI inflation, year over year (%)", "value": "inflation_yoy"},
    {"label": "Real wage growth, year over year (%)", "value": "real_wage_growth_yoy"},
]


# ==========================================
# DATA
# ==========================================

def _load(name, **kwargs):
    path = DATA_DIR / name
    return pd.read_csv(path, **kwargs) if path.exists() else pd.DataFrame()


OEWS_NATIONAL = _load("oews_national.csv")
OEWS_AREAS = _load("oews_areas.csv", dtype={"area": str})
OEWS_LOG = _load("oews_cleaning_log.csv")


def money(value):
    return f"${value:,.0f}"


# ==========================================
# LAYOUT HELPERS (same classes as app.py)
# ==========================================

def graph_card(number, description, height):
    return html.Div([
        html.Div(f"VISUALIZATION {number:02d}", className="chart-number"),
        html.P(description, className="chart-description"),
        dcc.Loading(
            dcc.Graph(
                id=f"chart-{number:02d}",
                responsive=True,
                style={"height": f"{height}px", "width": "100%"},
                config={"displaylogo": False, "responsive": True},
            ),
            parent_style={"height": f"{height}px", "width": "100%"},
            type="circle",
        ),
        html.Div(id=f"insight-{number:02d}", className="chart-insight"),
    ], className="chart-card")


def dropdown_field(label, component_id, options, value):
    return html.Div([
        html.Label(label, className="filter-label", htmlFor=component_id),
        dcc.Dropdown(id=component_id, options=options, value=value, clearable=False),
    ], className="filter-field")


# ==========================================
# 16. RANGE PLOT
# ==========================================

def chart_16_range(industry, top_n):
    title = "Entry-level vs. senior pay by occupation"
    df = OEWS_NATIONAL[OEWS_NATIONAL["industry"].eq(industry)].dropna(
        subset=["a_pct10", "a_median", "a_pct90"])
    if df.empty:
        return ch.empty_chart(title, "Run fetch_oews.py and prepare_oews.py first.")

    df = df.nlargest(int(top_n), "tot_emp").sort_values("dollar_gap")
    labels = df["occ_title"].str.slice(0, 48)
    color = ch.INDUSTRY_COLORS.get(industry, ch.BLUE)

    fig = go.Figure()
    for label, low, high in zip(labels, df["a_pct10"], df["a_pct90"]):
        fig.add_trace(go.Scatter(
            x=[low, high], y=[label, label], mode="lines",
            line={"color": "#CBD5E1", "width": 6},
            showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=df["a_pct10"], y=labels, mode="markers", name="10th percentile",
        marker={"color": ch.SKY, "size": 10},
        hovertemplate="%{y}<br>10th percentile: $%{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=df["a_median"], y=labels, mode="markers", name="Median",
        marker={"color": ch.NAVY, "size": 8, "symbol": "line-ns-open",
                "line": {"width": 3}},
        hovertemplate="%{y}<br>Median: $%{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=df["a_pct90"], y=labels, mode="markers", name="90th percentile",
        marker={"color": color, "size": 10},
        customdata=df["spread_ratio"],
        hovertemplate=("%{y}<br>90th percentile: $%{x:,.0f}"
                       "<br>90/10 ratio: %{customdata:.2f}x<extra></extra>")))

    fig.update_xaxes(title="Annual wage (USD)", tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(title="")
    fig = ch.style_chart(fig, f"Pay range by occupation: {industry}",
                         SOURCE_OEWS, height=HEIGHTS[16])
    # legend on its own row under the title, so no text overlaps
    fig.update_layout(margin={"t": 120},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                              "xanchor": "left", "x": 0, "title": None})
    return fig


def insight_16(industry, top_n):
    df = OEWS_NATIONAL[OEWS_NATIONAL["industry"].eq(industry)].dropna(
        subset=["a_pct10", "a_pct90"])
    if df.empty:
        return ""
    df = df.nlargest(int(top_n), "tot_emp")
    wide = df.loc[df["dollar_gap"].idxmax()]
    flat = df.loc[df["spread_ratio"].idxmin()]
    top_coded = int(OEWS_NATIONAL.loc[
        OEWS_NATIONAL["industry"].eq(industry), "top_coded"].sum())
    text = (
        f"Among the {len(df)} largest {industry.lower()}-linked occupations, "
        f"{wide['occ_title']} has the largest dollar gap: the top 10% earn "
        f"{money(wide['a_pct90'])} vs. {money(wide['a_pct10'])} for the bottom 10% "
        f"(a {money(wide['a_pct90'] - wide['a_pct10'])} gap, "
        f"{wide['spread_ratio']:.1f}x)."
    )
    if flat["occ_title"] != wide["occ_title"]:
        lo, hi = flat["spread_ratio"], wide["spread_ratio"]
        if hi - lo < 0.5:
            text += (f" In ratio terms it is close to the flattest, "
                     f"{flat['occ_title']} ({lo:.1f}x), so the bigger gap mostly "
                     f"reflects higher pay levels, not a steeper career ladder.")
        else:
            text += (f" {flat['occ_title']} has the flattest range "
                     f"({flat['spread_ratio']:.1f}x), so experience raises pay "
                     f"less there.")
    if top_coded:
        text += (f" {top_coded} occupation(s) in this family hit the BLS top-coding "
                 "ceiling and are excluded, so the true upper range is even wider.")
    return insight_box(text)


# ==========================================
# 17. BUBBLE CHART
# ==========================================

def _areas(industry):
    return OEWS_AREAS[OEWS_AREAS["industry"].eq(industry) & OEWS_AREAS["meets_floor"]]


def occupation_options(industry):
    df = _areas(industry)
    counts = df.groupby("occ_title").size().sort_values(ascending=False)
    return [{"label": f"{name} ({count} areas)", "value": name}
            for name, count in counts.items() if count >= 5]


def chart_17_bubble(industry, occupation):
    title = "Does job concentration come with higher pay?"
    df = _areas(industry)
    df = df[df["occ_title"].eq(occupation)]
    if df.empty:
        return ch.empty_chart(title, "Not enough areas for this occupation.")

    fig = go.Figure()
    for label, color in [("Metropolitan", ch.BLUE), ("Nonmetropolitan", ch.ORANGE)]:
        part = df[df["area_type_label"].eq(label)]
        if part.empty:
            continue
        size = 8 + 32 * np.sqrt(part["tot_emp"] / df["tot_emp"].max())
        fig.add_trace(go.Scatter(
            x=part["loc_quotient"], y=part["a_median"], mode="markers",
            name=label,
            marker={"size": size, "color": color, "opacity": 0.65,
                    "line": {"width": 0.5, "color": "#FFFFFF"}},
            customdata=np.stack([part["area_label"], part["tot_emp"],
                                 part["metro_pay_premium"]], axis=-1),
            hovertemplate=("%{customdata[0]}<br>Location quotient: %{x:.2f}"
                           "<br>Median: $%{y:,.0f}<br>Employment: %{customdata[1]:,.0f}"
                           "<br>Pay premium vs. U.S.: %{customdata[2]:+.1f}%"
                           "<extra></extra>")))

    fig.update_layout(showlegend=True)
    national = df["a_median_nat"].iloc[0]
    fig.add_hline(y=national, line_dash="dot", line_color=ch.GRAY,
                  annotation_text=f"U.S. median {money(national)}",
                  annotation_position="top left")
    fig.add_vline(x=1, line_dash="dot", line_color=ch.GRAY)
    fig.update_xaxes(title="Location quotient (1.0 = U.S. average concentration, log scale)",
                     type="log", tickvals=[0.25, 0.5, 1, 2, 4, 8],
                     ticktext=["0.25", "0.5", "1", "2", "4", "8"])
    fig.update_yaxes(title="Annual median wage (USD)", tickprefix="$", tickformat=",.0f")
    fig = ch.style_chart(
        fig, f"Concentration vs. pay: {occupation[:40]}",
        SOURCE_OEWS + "; areas with at least 500 workers in the occupation",
        height=HEIGHTS[17])
    # legend on its own row under the title, so no text overlaps
    fig.update_layout(margin={"t": 120},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                              "xanchor": "left", "x": 0, "title": None})
    return fig


def insight_17(industry, occupation):
    df = _areas(industry)
    df = df[df["occ_title"].eq(occupation)]
    if len(df) < 5:
        return ""
    rho = df["loc_quotient"].corr(df["a_median"], method="spearman")
    strength = ("strong" if abs(rho) >= 0.5 else
                "moderate" if abs(rho) >= 0.3 else "weak")
    direction = "positive" if rho > 0 else "negative"
    best = df.loc[df["metro_pay_premium"].idxmax()]
    share_above = (df["metro_pay_premium"] > 0).mean() * 100
    return insight_box(
        f"Across {len(df)} areas, the link between concentration and pay for "
        f"{occupation.lower()} is {strength} and {direction} (Spearman rho = {rho:.2f}). "
        f"{share_above:.0f}% of areas pay above the U.S. median; {best['area_label']} has "
        f"the largest premium ({best['metro_pay_premium']:+.0f}%). A 500-worker floor "
        "removes tiny areas whose location quotients would distort the chart."
    )


# ==========================================
# 18. VIOLIN PLOT
# ==========================================

def chart_18_violin(split):
    title = "County weekly wage distributions by industry"
    county = ch.load_data()["county"]
    df = county.dropna(subset=[ch.WAGE])
    cap = df[ch.WAGE].quantile(0.99)
    df = df[df[ch.WAGE] <= cap]

    fig = go.Figure()
    if split == "metro":
        for label, color, side in [("Metropolitan", ch.BLUE, "negative"),
                                   ("Nonmetropolitan", ch.ORANGE, "positive")]:
            part = df[df["metro_status"].eq(label)]
            fig.add_trace(go.Violin(
                x=part["industry"], y=part[ch.WAGE], name=label, side=side,
                line_color=color, fillcolor=color, opacity=0.55,
                box_visible=True, meanline_visible=True, points=False,
                hovertemplate="%{x}<br>$%{y:,.0f} per week<extra>" + label + "</extra>"))
        fig.update_layout(violingap=0.1, violinmode="overlay")
    else:
        for industry in ch.INDUSTRIES:
            part = df[df["industry"].eq(industry)]
            color = ch.INDUSTRY_COLORS[industry]
            fig.add_trace(go.Violin(
                x=part["industry"], y=part[ch.WAGE], name=industry,
                line_color=color, fillcolor=color, opacity=0.55,
                box_visible=True, meanline_visible=True, points="outliers",
                hovertemplate="%{x}<br>$%{y:,.0f} per week<extra></extra>"))
        fig.update_layout(showlegend=False)

    fig.update_xaxes(title="", categoryorder="array", categoryarray=ch.INDUSTRIES)
    fig.update_yaxes(title="Average weekly wage per county (USD)",
                     tickprefix="$", tickformat=",.0f")
    fig = ch.style_chart(
        fig, title,
        ch.SOURCE_QCEW + "; top 1% of county wages trimmed for readability",
        height=HEIGHTS[18])
    # legend on its own row under the title, so no text overlaps
    fig.update_layout(margin={"t": 120},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                              "xanchor": "left", "x": 0, "title": None})
    return fig


def insight_18(split):
    df = ch.load_data()["county"].dropna(subset=[ch.WAGE])
    stats = df.groupby("industry")[ch.WAGE].agg(
        q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75), median="median")
    stats["iqr"] = stats["q3"] - stats["q1"]
    widest = stats["iqr"].idxmax()
    if split == "metro":
        med = df.groupby(["industry", "metro_status"])[ch.WAGE].median().unstack()
        gap = (med["Metropolitan"] - med["Nonmetropolitan"])
        biggest, smallest = gap.idxmax(), gap.idxmin()
        lead = ("Metro counties pay more in every industry, but the gap varies"
                if (gap > 0).all() else "The metro wage gap differs by industry")
        return insight_box(
            f"{lead}: "
            f"{biggest} shows the largest metro premium ({money(gap[biggest])}/week at the "
            f"median), while {smallest} has the smallest ({money(gap[smallest])}/week), "
            "consistent with rural energy and factory counties paying competitive wages."
        )
    return insight_box(
        f"{widest} has the widest middle 50% of county wages "
        f"({money(stats.loc[widest, 'q1'])}-{money(stats.loc[widest, 'q3'])} per week), "
        "and the long upper tails show a few high-wage counties that a single average "
        "would hide. The box inside each violin marks the median and quartiles."
    )


# ==========================================
# 19. CALENDAR HEATMAP
# ==========================================

def chart_19_heatmap(measure):
    labels = {o["value"]: o["label"] for o in HEATMAP_OPTIONS}
    title = f"Month-by-month view: {labels[measure]}"
    monthly = ch.load_data()["monthly"].copy()
    monthly["year"] = monthly["date"].dt.year
    monthly["month"] = monthly["date"].dt.month
    grid = (monthly.pivot_table(index="year", columns="month", values=measure,
                                aggfunc="first", dropna=False)
            .reindex(columns=range(1, 13)))  # numeric month order, not alphabetical

    text = grid.map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
    scale = "Blues" if measure == "unemployment_rate" else "RdBu_r"
    zmid = None if measure == "unemployment_rate" else 0

    fig = go.Figure(go.Heatmap(
        z=grid.values.astype(float), x=MONTHS, y=list(grid.index),
        text=text.values, texttemplate="%{text}", textfont={"size": 10},
        colorscale=scale, zmid=zmid, hoverongaps=False,
        colorbar={"title": "%"},
        hovertemplate="%{x} %{y}: %{z:.1f}%<extra></extra>"))

    for year in grid.index:
        for month in grid.columns:
            if pd.isna(grid.loc[year, month]) and pd.Timestamp(year, month, 1) <= monthly["date"].max():
                fig.add_annotation(
                    x=MONTHS[month - 1], y=year, text="No data",
                    showarrow=False, font={"size": 9, "color": ch.RED},
                    bgcolor="#FFFFFF", bordercolor=ch.RED, borderwidth=1)

    fig.update_yaxes(title="", autorange="reversed", dtick=1, tickformat="d")
    fig.update_xaxes(title="", side="top")
    return ch.style_chart(
        fig, title,
        ch.SOURCE_LABOR + "; October 2025 not published due to the 2025 lapse in appropriations",
        height=HEIGHTS[19])


def insight_19(measure):
    monthly = ch.load_data()["monthly"]
    series = monthly.set_index("date")[measure].dropna()
    peak_date, peak = series.idxmax(), series.max()
    low_date, low = series.idxmin(), series.min()
    return insight_box(
        f"The highest value is {peak:.1f}% in {peak_date:%B %Y} and the lowest is "
        f"{low:.1f}% in {low_date:%B %Y}. Each row shows how one year unfolded, so shocks "
        "such as the April 2020 pandemic spike stand out. The October 2025 cell is "
        "left empty on purpose: BLS did not publish it, and we do not fill it in."
    )


# ==========================================
# SECTIONS AND TABS
# ==========================================

def oews_log_table():
    if OEWS_LOG.empty:
        return html.Div()
    cell = {"padding": "6px 14px", "textAlign": "left", "verticalAlign": "top"}
    rows = [html.Tr([html.Th(c.replace("_", " ").title(), style=cell)
                     for c in OEWS_LOG.columns])]
    for _, row in OEWS_LOG.iterrows():
        rows.append(html.Tr([html.Td(f"{v:,}" if isinstance(v, (int, np.integer)) else v,
                                     style=cell)
                             for v in row]))
    return html.Div([
        html.H4("OEWS data preparation steps"),
        html.Table(rows, className="table table-sm table-striped"),
    ], className="chart-card")


def tab_occupations():
    default_options = occupation_options("Manufacturing")
    default_value = default_options[0]["value"] if default_options else None
    return html.Div([
        html.Div([
            html.Div("OCCUPATIONS (OEWS)", className="section-eyebrow"),
            html.H2("Career Pay Ranges & Occupational Concentration"),
            html.P(
                "Within each industry's core occupations, how wide is the gap between "
                "entry-level and senior pay, and do places where these jobs are concentrated "
                "pay more?", className="research-question"),
        ], className="section-heading"),

        html.Div([
            dropdown_field("Occupation family - range plot", "occ-family",
                           FAMILY_OPTIONS, "Information"),
            html.Div([
                html.Label("Number of occupations (largest by employment)",
                           className="filter-label"),
                dcc.Slider(id="occ-top", min=5, max=20, step=5, value=10,
                           marks={n: str(n) for n in (5, 10, 15, 20)}),
            ], className="filter-field"),
        ], className="filter-panel"),
        graph_card(16, "Each bar runs from the 10th to the 90th percentile annual wage; "
                       "the dark tick is the median.", HEIGHTS[16]),

        html.Div([
            dropdown_field("Occupation family - bubble chart", "bubble-family",
                           FAMILY_OPTIONS, "Manufacturing"),
            dropdown_field("Occupation", "bubble-occupation",
                           default_options, default_value),
        ], className="filter-panel"),
        graph_card(17, "Each bubble is a metro or nonmetro area; bubble size shows "
                       "employment in the occupation.", HEIGHTS[17]),

        oews_log_table(),
    ])


def violin_section():
    return html.Div([
        html.Div([
            html.Label("Compare county wages", className="filter-label"),
            dcc.RadioItems(
                id="violin-split",
                options=[{"label": " By industry", "value": "industry"},
                         {"label": " Metro vs. nonmetro", "value": "metro"}],
                value="industry", inline=True,
                inputStyle={"margin-left": "14px"}),
        ], className="filter-panel"),
        graph_card(18, "Violin width shows how many counties pay each wage level; "
                       "the box marks the median and quartiles.", HEIGHTS[18]),
    ])


def heatmap_section():
    return html.Div([
        html.Div([
            dropdown_field("Calendar heatmap measure", "heatmap-measure",
                           HEATMAP_OPTIONS, "unemployment_rate"),
        ], className="filter-panel"),
        graph_card(19, "Years run down the rows and months across the columns.", HEIGHTS[19]),
    ])


def extend(builder, section):
    """Append a new section below an existing tab."""
    return lambda: html.Div([builder(), section()])


# ==========================================
# CALLBACKS
# ==========================================

def register_callbacks(app):

    @app.callback(Output("chart-16", "figure"), Output("insight-16", "children"),
                  Input("occ-family", "value"), Input("occ-top", "value"))
    def update_range(industry, top_n):
        return chart_16_range(industry, top_n), insight_16(industry, top_n)

    @app.callback(Output("bubble-occupation", "options"),
                  Output("bubble-occupation", "value"),
                  Input("bubble-family", "value"))
    def update_occupations(industry):
        options = occupation_options(industry)
        return options, (options[0]["value"] if options else None)

    @app.callback(Output("chart-17", "figure"), Output("insight-17", "children"),
                  Input("bubble-family", "value"), Input("bubble-occupation", "value"))
    def update_bubble(industry, occupation):
        return chart_17_bubble(industry, occupation), insight_17(industry, occupation)

    @app.callback(Output("chart-18", "figure"), Output("insight-18", "children"),
                  Input("violin-split", "value"))
    def update_violin(split):
        return chart_18_violin(split), insight_18(split)

    @app.callback(Output("chart-19", "figure"), Output("insight-19", "children"),
                  Input("heatmap-measure", "value"))
    def update_heatmap(measure):
        return chart_19_heatmap(measure), insight_19(measure)

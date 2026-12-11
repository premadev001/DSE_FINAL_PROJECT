
from dash import (
    Dash,
    html,
    dcc,
    Input,
    Output
)

import dash_bootstrap_components as dbc

from charts import (
    CHART_FUNCTIONS,
    CHART_TITLES
)


app = Dash(

    __name__,

    external_stylesheets=[
        dbc.themes.FLATLY
    ]

)

app.title = (

    "The American Wage Landscape"

    " — Chart Preview"

)


CHART_DESCRIPTIONS = {

    1: "RQ1: Examining geographic wage disparities.",

    2: "RQ1: Comparing metro and nonmetro wages.",

    3: "RQ1: Examining wage distributions and outliers.",

    4: "RQ2: Comparing weighted and unweighted wages.",

    5: "RQ2: Examining geographic job concentration.",

    6: "RQ2: Measuring cumulative employment shares.",

    7: "RQ3: Evaluating predictions on unseen counties.",

    8: "RQ3: Examining prediction errors and bias.",

    9: "RQ3: Identifying important model predictors.",

    10: "RQ4: Comparing nominal wages, real wages and CPI.",

    11: "RQ4: Identifying purchasing power gains and losses.",

    12: "RQ4: Comparing changes across economic periods.",

    13: "RQ5: Measuring economic correlations.",

    14: "RQ5: Examining tightness and real earnings.",

    15: "RQ5: Interpreting regression results."

}


app.layout = dbc.Container(

    [

        html.H1(

            "The American Wage Landscape",

            className="text-center mt-4",

            style={
                "color": "#17324D"
            }

        ),

        html.H5(

            "Phase 7 — Interactive Visualization Preview",

            className="text-center text-muted mb-4"

        ),

        dbc.Alert(

            "Select any of the 15 charts below. "
            "This preview uses your actual datasets "
            "and trained model results.",

            color="info"

        ),

        dbc.Card(

            dbc.CardBody([

                html.Label(

                    "Select visualization",

                    className="fw-bold mb-2"

                ),

                dcc.Dropdown(

                    id="chart-selector",

                    options=[

                        {

                            "label":

                                f"{number:02d}. {title}",

                            "value": number

                        }

                        for number, title

                        in CHART_TITLES.items()

                    ],

                    value=1,

                    clearable=False

                ),

                html.Div(

                    id="chart-description",

                    className="mt-3 mb-2 text-muted"

                ),

                dcc.Loading(

                    dcc.Graph(

                        id="chart-preview",

                        config={

                            "displaylogo": False,

                            "scrollZoom": True,

                            "responsive": True,

                            "toImageButtonOptions": {

                                "format": "png",

                                "filename":
                                    "american-wage-landscape",

                                "scale": 2

                            }

                        }

                    )

                )

            ]),

            className="shadow-sm"

        ),

        html.Footer(

            "Data sources: BLS, USDA and U.S. Census Bureau",

            className="text-center text-muted my-4"

        )

    ],

    fluid=True,

    style={

        "backgroundColor": "#F5F7FA",

        "minHeight": "100vh",

        "paddingBottom": "25px"

    }

)


@app.callback(

    Output(
        "chart-preview",
        "figure"
    ),

    Output(
        "chart-description",
        "children"
    ),

    Input(
        "chart-selector",
        "value"
    )

)
def update_chart(number):

    figure = CHART_FUNCTIONS[number]()

    description = CHART_DESCRIPTIONS[number]

    return figure, description


if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=8080,

        debug=False

    )

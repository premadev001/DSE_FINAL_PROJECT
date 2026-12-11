
from dash import Dash, html

import dash_bootstrap_components as dbc

from prediction import (
    prediction_layout,
    register_prediction_callbacks
)


# ==========================================
# 1. INITIALIZE DASH APPLICATION
# ==========================================

app = Dash(

    __name__,

    external_stylesheets=[
        dbc.themes.FLATLY
    ]

)

server = app.server

app.title = (
    "The American Wage Landscape"
    " - Prediction Preview"
)


# ==========================================
# 2. APPLICATION LAYOUT
# ==========================================

app.layout = dbc.Container(

    [

        html.Div(

            [

                html.H1(

                    "The American Wage Landscape",

                    className="text-white"

                ),

                html.P(

                    "Industry Wages, Labor Markets "
                    "and Purchasing Power",

                    className="text-light mb-0"

                )

            ],

            style={

                "backgroundColor": "#17324D",

                "padding": "30px",

                "borderRadius": "12px"

            },

            className="mb-4"

        ),

        dbc.Alert(

            "Phase 8: Interactive Machine Learning "
            "Prediction Preview",

            color="info"

        ),

        prediction_layout(),

        html.Hr(),

        html.Footer(

            [

                html.P(

                    "The American Wage Landscape",

                    className="fw-bold mb-1"

                ),

                html.Small(

                    "Data sources: BLS QCEW 2024 "
                    "and USDA RUCC 2023"

                )

            ],

            className="text-center text-muted my-4"

        )

    ],

    fluid=True,

    style={

        "backgroundColor": "#F5F7FA",

        "minHeight": "100vh",

        "padding": "25px"

    }

)


# ==========================================
# 3. REGISTER PREDICTION CALLBACKS
# ==========================================

register_prediction_callbacks(app)


# ==========================================
# 4. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=8080,

        debug=False

    )

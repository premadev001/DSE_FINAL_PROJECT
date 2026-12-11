
from dash import Dash, html
import dash_bootstrap_components as dbc

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY]
)

server = app.server

app.title = "The American Wage Landscape"

app.layout = dbc.Container(
    [
        html.H1(
            "The American Wage Landscape",
            className="text-center mt-5"
        ),

        html.H4(
            "Industry Wages, Labor Markets "
            "and Purchasing Power",
            className="text-center text-muted"
        ),

        html.Hr(),

        dbc.Alert(
            "Project environment setup successful!",
            color="success",
            className="text-center"
        ),

        dbc.Card(
            dbc.CardBody([
                html.H4("Project Overview"),

                html.P("5 Research Questions"),
                html.P("15 Interactive Visualizations"),
                html.P("3 Machine Learning Models"),
                html.P("2015-2025 Economic Analysis"),
                html.P("2024 County-Level Wage Analysis")
            ]),
            className="mt-4"
        )
    ],
    fluid=True
)

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=8080,
        debug=True
    )

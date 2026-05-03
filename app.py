import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

from data.datasets import load_dataset
from models.arima_model import run_arima
from models.prophet_model import run_prophet
from models.lstm_model import run_lstm

app = dash.Dash(
    __name__,
    title="TimeSeries Forecaster",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server  # for deployment (gunicorn)

DATASETS = {
    "stock": {"label": "Stock Price (AAPL)", "unit": "$", "color": "#378ADD"},
    "weather": {"label": "Temperature (°C)", "unit": "°C", "color": "#3B6D11"},
    "energy": {"label": "Energy Consumption (MWh)", "unit": "MWh", "color": "#BA7517"},
}

MODELS = {
    "arima": "ARIMA",
    "prophet": "Prophet",
    "lstm": "LSTM (PyTorch)",
}

app.layout = html.Div(
    className="app-wrapper",
    children=[
        # Header
        html.Div(className="header", children=[
            html.Div(className="header-left", children=[
                html.Span("◈", className="brand-icon"),
                html.H1("TimeSeries Forecaster", className="brand-title"),
            ]),
            html.Div("ARIMA · Prophet · LSTM", className="header-subtitle"),
        ]),

        # Controls row
        html.Div(className="controls-row", children=[
            html.Div(className="ctrl-group", children=[
                html.Label("Dataset", className="ctrl-label"),
                dcc.Dropdown(
                    id="dataset-select",
                    options=[{"label": v["label"], "value": k} for k, v in DATASETS.items()],
                    value="stock",
                    clearable=False,
                    className="ctrl-dropdown",
                ),
            ]),
            html.Div(className="ctrl-group", children=[
                html.Label("Model", className="ctrl-label"),
                dcc.Dropdown(
                    id="model-select",
                    options=[{"label": v, "value": k} for k, v in MODELS.items()],
                    value="arima",
                    clearable=False,
                    className="ctrl-dropdown",
                ),
            ]),
            html.Div(className="ctrl-group", children=[
                html.Label("History (days)", className="ctrl-label"),
                dcc.Dropdown(
                    id="history-select",
                    options=[{"label": f"{n} days", "value": n} for n in [60, 90, 180]],
                    value=90,
                    clearable=False,
                    className="ctrl-dropdown",
                ),
            ]),
            html.Div(className="ctrl-group", children=[
                html.Label("Forecast (days)", className="ctrl-label"),
                dcc.Dropdown(
                    id="horizon-select",
                    options=[{"label": f"{n} days", "value": n} for n in [7, 14, 30]],
                    value=14,
                    clearable=False,
                    className="ctrl-dropdown",
                ),
            ]),
            html.Div(className="ctrl-group", children=[
                html.Label("Confidence Level", className="ctrl-label"),
                dcc.Dropdown(
                    id="ci-select",
                    options=[
                        {"label": "80%", "value": 0.80},
                        {"label": "90%", "value": 0.90},
                        {"label": "95%", "value": 0.95},
                    ],
                    value=0.90,
                    clearable=False,
                    className="ctrl-dropdown",
                ),
            ]),
        ]),

        # Metric cards
        html.Div(className="metrics-row", children=[
            html.Div(className="metric-card", children=[
                html.Div("Last Value", className="metric-label"),
                html.Div(id="m-last", className="metric-value"),
            ]),
            html.Div(className="metric-card", children=[
                html.Div("Forecast End", className="metric-label"),
                html.Div(id="m-end", className="metric-value"),
            ]),
            html.Div(className="metric-card", children=[
                html.Div("Change", className="metric-label"),
                html.Div(id="m-chg", className="metric-value"),
                html.Div(id="m-chg-pct", className="metric-delta"),
            ]),
            html.Div(className="metric-card", children=[
                html.Div("RMSE", className="metric-label"),
                html.Div(id="m-rmse", className="metric-value"),
            ]),
            html.Div(className="metric-card", children=[
                html.Div("MAE", className="metric-label"),
                html.Div(id="m-mae", className="metric-value"),
            ]),
        ]),

        # Chart
        html.Div(className="chart-section", children=[
            html.Div(className="chart-toolbar", children=[
                html.Div(className="legend-row", children=[
                    html.Span(className="legend-item", children=[
                        html.Span(className="legend-dot", style={"background": "#378ADD"}),
                        " Historical",
                    ]),
                    html.Span(className="legend-item", children=[
                        html.Span(className="legend-dash"),
                        " Forecast",
                    ]),
                    html.Span(className="legend-item", children=[
                        html.Span(className="legend-band"),
                        " Confidence interval",
                    ]),
                ]),
                html.Div(className="toolbar-right", children=[
                    dcc.Checklist(
                        id="show-ci",
                        options=[{"label": " Show CI", "value": "show"}],
                        value=["show"],
                        className="ci-check",
                    ),
                    html.Button("Run Forecast", id="run-btn", className="run-btn", n_clicks=0),
                ]),
            ]),
            dcc.Loading(
                id="chart-loading",
                type="circle",
                color="#378ADD",
                children=dcc.Graph(
                    id="forecast-chart",
                    config={"displayModeBar": True, "displaylogo": False,
                            "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
                    className="forecast-graph",
                ),
            ),
        ]),

        # Status bar
        html.Div(className="status-bar", children=[
            html.Span(id="status-text", className="status-text", children="Ready — configure and click Run Forecast"),
            html.Span(id="run-time", className="run-time"),
        ]),

        # Hidden store for caching
        dcc.Store(id="forecast-store"),
    ]
)


@app.callback(
    Output("forecast-chart", "figure"),
    Output("m-last", "children"),
    Output("m-end", "children"),
    Output("m-chg", "children"),
    Output("m-chg-pct", "children"),
    Output("m-chg-pct", "className"),
    Output("m-rmse", "children"),
    Output("m-mae", "children"),
    Output("status-text", "children"),
    Input("run-btn", "n_clicks"),
    State("dataset-select", "value"),
    State("model-select", "value"),
    State("history-select", "value"),
    State("horizon-select", "value"),
    State("ci-select", "value"),
    State("show-ci", "value"),
    prevent_initial_call=False,
)
def run_forecast(n_clicks, dataset, model, history, horizon, ci_level, show_ci):
    import time
    t0 = time.time()

    ds_config = DATASETS[dataset]
    unit = ds_config["unit"]
    hist_color = ds_config["color"]

    # Load data
    df = load_dataset(dataset, history)
    hist_values = df["value"].values
    hist_dates = df["date"].values

    # Run selected model
    try:
        if model == "arima":
            fc, lo, hi = run_arima(hist_values, horizon, ci_level)
        elif model == "prophet":
            fc, lo, hi = run_prophet(df, horizon, ci_level)
        elif model == "lstm":
            fc, lo, hi = run_lstm(hist_values, horizon, ci_level)
        else:
            raise ValueError(f"Unknown model: {model}")
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Model error: {str(e)}", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False, font=dict(size=14, color="red"))
        return fig, "—", "—", "—", "—", "metric-delta", "—", "—", f"Error: {e}"

    # Build forecast dates
    last_hist_date = pd.Timestamp(hist_dates[-1])
    fc_dates = [last_hist_date + timedelta(days=i + 1) for i in range(horizon)]

    show_band = "show" in (show_ci or [])

    # Build figure
    fig = go.Figure()

    # Confidence band
    if show_band:
        fig.add_trace(go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=list(hi) + list(lo[::-1]),
            fill="toself",
            fillcolor="rgba(226,75,74,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name=f"{int(ci_level*100)}% Confidence Interval",
            showlegend=False,
        ))

    # Historical line
    fig.add_trace(go.Scatter(
        x=list(hist_dates),
        y=list(hist_values),
        mode="lines",
        line=dict(color=hist_color, width=2),
        name="Historical",
        hovertemplate=f"<b>%{{x|%b %d, %Y}}</b><br>{unit}%{{y:.2f}}<extra></extra>",
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=fc_dates,
        y=fc,
        mode="lines+markers",
        line=dict(color="#E24B4A", width=2, dash="dash"),
        marker=dict(size=5, color="#E24B4A"),
        name="Forecast",
        hovertemplate=f"<b>%{{x|%b %d, %Y}}</b><br>Forecast: {unit}%{{y:.2f}}<extra></extra>",
    ))

    # Vertical divider at forecast start
    fig.add_vline(
        x=last_hist_date.timestamp() * 1000,
        line_width=1,
        line_dash="dot",
        line_color="rgba(136,135,128,0.4)",
        annotation_text="Forecast start",
        annotation_position="top left",
        annotation_font_size=11,
        annotation_font_color="rgba(136,135,128,0.8)",
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=20, b=12),
        showlegend=False,
        hovermode="x unified",
        font=dict(family="system-ui, -apple-system, sans-serif", size=12),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(136,135,128,0.15)",
            zeroline=False,
            tickformat="%b %d",
            tickfont=dict(size=11, color="#888780"),
            linecolor="rgba(136,135,128,0.2)",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(136,135,128,0.15)",
            zeroline=False,
            tickprefix=unit if unit in ["$"] else "",
            ticksuffix=unit if unit not in ["$"] else "",
            tickfont=dict(size=11, color="#888780"),
            linecolor="rgba(136,135,128,0.2)",
        ),
    )

    # Metrics
    last_val = float(hist_values[-1])
    end_val = float(fc[-1])
    chg = end_val - last_val
    chg_pct = (chg / last_val) * 100

    # Compute RMSE / MAE on in-sample tail vs naive forecast
    tail = hist_values[-horizon:] if len(hist_values) >= horizon else hist_values
    naive = np.full(len(tail), hist_values[-len(tail) - 1] if len(hist_values) > len(tail) else hist_values[0])
    rmse_val = float(np.sqrt(np.mean((tail - naive) ** 2)))
    mae_val = float(np.mean(np.abs(tail - naive)))

    chg_str = f"{'+'if chg >= 0 else ''}{unit}{abs(chg):.2f}" if unit == "$" else f"{'+'if chg >= 0 else ''}{chg:.2f}{unit}"
    pct_str = f"{'▲ +' if chg >= 0 else '▼ '}{chg_pct:.1f}%"
    pct_cls = "metric-delta up" if chg >= 0 else "metric-delta dn"

    elapsed = time.time() - t0
    status = f"{MODELS[model]} · {history}d history · {horizon}d forecast · {int(ci_level*100)}% CI · ran in {elapsed:.1f}s"

    return (
        fig,
        f"{unit}{last_val:.2f}" if unit == "$" else f"{last_val:.2f}{unit}",
        f"{unit}{end_val:.2f}" if unit == "$" else f"{end_val:.2f}{unit}",
        chg_str,
        pct_str,
        pct_cls,
        f"{rmse_val:.2f}",
        f"{mae_val:.2f}",
        status,
    )


if __name__ == "__main__":
    app.run(debug=True, port=8050)

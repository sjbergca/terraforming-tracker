import os
from functools import lru_cache

import pandas as pd
import numpy as np
from dash import Dash, dcc, html, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio

pio.templates.default = "plotly_dark"

# ── Color palette ──────────────────────────────────────────────
SB_COLOR = "#4C9BE8"
AV_COLOR = "#F5A623"
BG_COLOR = "#1a1a2e"
CARD_BG  = "#16213e"

# ── Data loading (cached) ──────────────────────────────────────

@lru_cache(maxsize=1)
def load_raw_df():
    """Read the raw CSV once and cache it."""
    path = "games/games.csv"
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.replace('.', '', regex=False)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df = df.dropna(subset=['Game #', 'SB Score', 'AV Score'])
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    return df


def load_game_data():
    """Long-form DataFrame: one row per player per game."""
    df = load_raw_df()
    records = []
    for _, row in df.iterrows():
        records.append({
            'Game': row['Game #'], 'Date': row['Date'], 'Map': row['Map'],
            'Player': 'SB', 'Corporation': row['SB Corp'], 'Score': row['SB Score'],
            'Winner': row['Winner'] == 'SB'
        })
        records.append({
            'Game': row['Game #'], 'Date': row['Date'], 'Map': row['Map'],
            'Player': 'AV', 'Corporation': row['AV Corp'], 'Score': row['AV Score'],
            'Winner': row['Winner'] == 'AV'
        })
    return pd.DataFrame(records)


def compute_pdf_cdf(series, bins=30):
    counts, bin_edges = np.histogram(series, bins=bins, density=True)
    cdf = np.cumsum(counts) * np.diff(bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, counts, cdf


def compute_elo(df_raw, k=32, start=1500):
    """Compute Elo ratings for players over time."""
    df = df_raw.sort_values('Game #').copy()
    player_elo = {'SB': start, 'AV': start}
    rows = []
    for _, r in df.iterrows():
        sb_win = 1.0 if r['Winner'] == 'SB' else 0.0
        exp_sb = 1 / (1 + 10 ** ((player_elo['AV'] - player_elo['SB']) / 400))
        player_elo['SB'] += k * (sb_win - exp_sb)
        player_elo['AV'] += k * ((1 - sb_win) - (1 - exp_sb))
        rows.append({
            'Game': r['Game #'], 'Date': r['Date'],
            'SB Elo': round(player_elo['SB'], 1), 'AV Elo': round(player_elo['AV'], 1),
        })
    return pd.DataFrame(rows), player_elo


# ── App ────────────────────────────────────────────────────────

app = Dash(__name__, external_stylesheets=[dbc.themes.DARKLY], suppress_callback_exceptions=True)
app.title = "Terraforming Mars Tracker"
server = app.server  # for gunicorn


def card(children, **kwargs):
    return dbc.Card(children, body=True, className="mb-3",
                    style={"backgroundColor": CARD_BG, **kwargs})


def graph_card(graph_id):
    return card(dcc.Graph(id=graph_id, config={"displayModeBar": "hover"}))


# ── Layout ─────────────────────────────────────────────────────

_raw = load_raw_df()
_all_maps = sorted(_raw['Map'].dropna().unique().tolist())
_all_corps = sorted(set(_raw['SB Corp'].dropna().unique()) | set(_raw['AV Corp'].dropna().unique()))
_min_date = _raw['Date'].min()
_max_date = _raw['Date'].max()

filter_bar = dbc.Card([
    dbc.CardBody([
        dbc.Row([
            dbc.Col([
                html.Label("Date Range", className="form-label mb-1"),
                dcc.DatePickerRange(
                    id='date-filter',
                    min_date_allowed=_min_date,
                    max_date_allowed=_max_date,
                    start_date=_min_date,
                    end_date=_max_date,
                ),
            ], md=4),
            dbc.Col([
                html.Label("Map", className="form-label mb-1"),
                dcc.Dropdown(
                    id='map-filter',
                    options=[{'label': m, 'value': m} for m in _all_maps],
                    value=_all_maps, multi=True, placeholder="All maps",
                ),
            ], md=3),
            dbc.Col([
                html.Label("Corporation", className="form-label mb-1"),
                dcc.Dropdown(
                    id='corp-filter',
                    options=[{'label': c, 'value': c} for c in _all_corps],
                    value=[], multi=True, placeholder="All corps",
                ),
            ], md=5),
        ], className="g-3"),
    ])
], className="mb-4", style={"backgroundColor": CARD_BG})

app.layout = dbc.Container([
    dcc.Store(id='data-refresh-flag', data=True),

    dbc.Row([dbc.Col(html.H1("Terraforming Mars Tracker", className="text-center my-3"), width=12)]),
    dbc.Row([dbc.Col(html.Div(id='latest-date-display', className="text-center mb-2"), width=12)]),

    filter_bar,
    html.Hr(),

    dcc.Tabs(id='main-tabs', value='tab-summary', children=[
        dcc.Tab(label='Player Summary', value='tab-summary', children=[
            dbc.Row([
                dbc.Col(graph_card('cumulative-winrate-graph'), md=6),
                dbc.Col(graph_card('elo-chart'), md=6),
            ]),
            dbc.Row([
                dbc.Col([
                    html.Label("Rolling Average Window (Games)", className="mt-3"),
                    dcc.Slider(id='rolling-window-slider', min=1, max=20, step=1, value=7,
                               marks={i: str(i) for i in range(1, 21)}),
                    graph_card('score-trend-line'),
                ], md=6),
                dbc.Col(graph_card('cumulative-win-margin'), md=6),
            ]),
            html.Div(id='summary-stats', className="mt-3"),
        ]),

        dcc.Tab(label='Score Distributions', value='tab-distributions', children=[
            html.Label("Number of bins:"),
            dcc.Slider(id='bin-slider', min=10, max=100, step=5, value=30, className="mb-3"),
            dbc.Row([
                dbc.Col(graph_card('score-distribution'), md=6),
                dbc.Col(graph_card('score-cdf'), md=6),
            ]),
            dbc.Row([
                dbc.Col(graph_card('score-diff-pdf'), md=6),
                dbc.Col(graph_card('score-diff-cdf'), md=6),
            ]),
            dbc.Row([
                dbc.Col(graph_card('combined-total-pdf'), md=6),
                dbc.Col(graph_card('combined-total-cdf'), md=6),
            ]),
        ]),

        dcc.Tab(label='Corp vs Corp', value='tab-matchups', children=[
            dbc.Row([
                dbc.Col(graph_card('corp-matchup-count'), md=6),
                dbc.Col(graph_card('corp-matchup-winrate'), md=6),
            ]),
            dbc.Row([dbc.Col(graph_card('corp-boxplot'), md=12)]),
        ]),

        dcc.Tab(label='Corp Summary', value='tab-corp-summary', children=[
            dbc.Row([
                dbc.Col(graph_card('corp-play-count-diverging'), md=7),
                dbc.Col(graph_card('corp-tier-list'), md=5),
            ]),
            dbc.Row([
                dbc.Col([
                    html.Label("Sort corporations by:"),
                    dcc.Dropdown(
                        id='corp-sort-dropdown',
                        options=[
                            {'label': 'SB Games', 'value': 'SB'},
                            {'label': 'AV Games', 'value': 'AV'},
                            {'label': 'Alphabetical', 'value': 'alpha'},
                        ],
                        value='SB', clearable=False, style={'width': '200px'},
                    ),
                    html.Div(id='corp-summary-table', className="mt-3"),
                ], md=12),
            ]),
        ]),

        dcc.Tab(label='Map Insights', value='tab-maps', children=[
            html.H4("Map Summary Table", className="mt-3"),
            dash_table.DataTable(
                id='map-summary-table', columns=[], data=[],
                style_table={'overflowX': 'auto'}, sort_action='native',
                style_cell={'textAlign': 'center', 'backgroundColor': CARD_BG, 'color': 'white'},
                style_header={'fontWeight': 'bold', 'backgroundColor': '#0f3460'},
            ),
            dbc.Row([dbc.Col(graph_card('map-avg-score'), md=12)]),
            html.Div(id='corp-map-summary-table'),
        ]),

        dcc.Tab(label='Game Results', value='tab-results', children=[
            html.Div(id='raw-data-table', className="mt-3"),
        ]),
    ]),
], fluid=True, style={"backgroundColor": BG_COLOR, "minHeight": "100vh", "paddingBottom": "40px"})


# ── Filter helpers ─────────────────────────────────────────────

FILTER_INPUTS = [
    Input('data-refresh-flag', 'data'),
    Input('date-filter', 'start_date'),
    Input('date-filter', 'end_date'),
    Input('map-filter', 'value'),
    Input('corp-filter', 'value'),
]


def filter_long_df(start_date, end_date, maps, corps):
    df = load_game_data()
    if start_date:
        df = df[df['Date'] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df['Date'] <= pd.to_datetime(end_date)]
    if maps:
        df = df[df['Map'].isin(maps)]
    if corps:
        df = df[df['Corporation'].isin(corps)]
    return df


def filter_raw_df(start_date, end_date, maps, corps):
    df = load_raw_df().copy()
    if start_date:
        df = df[df['Date'] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df['Date'] <= pd.to_datetime(end_date)]
    if maps:
        df = df[df['Map'].isin(maps)]
    if corps:
        df = df[df['SB Corp'].isin(corps) | df['AV Corp'].isin(corps)]
    return df


# ── Callbacks ──────────────────────────────────────────────────

@app.callback(Output('latest-date-display', 'children'), Input('data-refresh-flag', 'data'))
def display_latest_game_date(_):
    try:
        df = load_raw_df()
        latest = df['Date'].max()
        return html.Div(html.Span(f"Most Recent Game: {latest.strftime('%B %d, %Y')}",
                                  style={'fontSize': '16px', 'color': '#aaa'}))
    except Exception as e:
        return html.Div(f"Error loading data: {e}", className="text-danger")


@app.callback(Output('raw-data-table', 'children'),
              Input('data-refresh-flag', 'data'),
              Input('date-filter', 'start_date'), Input('date-filter', 'end_date'),
              Input('map-filter', 'value'), Input('corp-filter', 'value'))
def update_raw_data_table(_, start_date, end_date, maps, corps):
    df = filter_raw_df(start_date, end_date, maps, corps)
    df['Date'] = df['Date'].dt.date
    df['Score Diff (SB-AV)'] = df['SB Score'] - df['AV Score']
    cols = ['Date', 'Map', 'SB Corp', 'AV Corp', 'SB Score', 'AV Score', 'Score Diff (SB-AV)']
    col_map = {}
    for c in cols:
        for actual in df.columns:
            if actual.replace('.', '').strip() == c.replace('.', '').replace(' ', ''):
                col_map[c] = actual
                break
    display_cols = [c for c in cols if c in col_map]
    df_d = df[[col_map[c] for c in display_cols]]
    df_d.columns = display_cols
    return dash_table.DataTable(
        columns=[{"name": i, "id": i} for i in df_d.columns],
        data=df_d.to_dict('records'),
        sort_action="native", filter_action="native", page_size=50,
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'center', 'minWidth': '80px', 'backgroundColor': CARD_BG, 'color': 'white'},
        style_header={'backgroundColor': '#0f3460', 'fontWeight': 'bold'},
    )


@app.callback(
    Output('cumulative-winrate-graph', 'figure'),
    Output('elo-chart', 'figure'),
    Output('summary-stats', 'children'),
    *FILTER_INPUTS,
)
def update_summary_panel(_, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps).sort_values('Game')
    df_raw = filter_raw_df(start_date, end_date, maps, corps)

    fig_data, summary = [], []
    df_sb = df[df['Player'] == 'SB'].sort_values('Game')
    df_av = df[df['Player'] == 'AV'].sort_values('Game')
    margins = df_sb['Score'].values - df_av['Score'].values

    for player in ['SB', 'AV']:
        p = df[df['Player'] == player].sort_values('Game').copy()
        p['Win Count'] = p['Winner'].astype(int).cumsum()
        p['Cum Win %'] = p['Win Count'] / range(1, len(p) + 1)
        color = SB_COLOR if player == 'SB' else AV_COLOR
        fig_data.append(go.Scatter(x=p['Game'], y=p['Cum Win %'], mode='lines+markers',
                                   name=player, line=dict(color=color)))

        total = len(p)
        wins = int(p['Winner'].sum())
        wr = round(wins / total * 100, 1) if total else 0
        avg = round(p['Score'].mean(), 2) if total else 0
        med = round(p['Score'].median(), 2) if total else 0
        mn = round(p['Score'].min(), 2) if total else 0
        mx = round(p['Score'].max(), 2) if total else 0

        res = p['Winner'].values[::-1]
        stype = 'Win' if len(res) and res[0] else 'Loss'
        scount = 0
        for r in res:
            if r == res[0]:
                scount += 1
            else:
                break

        last5 = p['Winner'].tail(5)
        form = round(last5.sum() / len(last5) * 100, 0) if len(last5) else 0

        wm = margins[df_sb['Winner'].values] if player == 'SB' else -margins[df_av['Winner'].values]
        max_win = round(wm.max(), 2) if len(wm) else None

        summary.append(dbc.Card(dbc.CardBody([
            html.H4(player, style={'color': color}),
            html.P(f"Games: {total}  |  Wins: {wins} ({wr}%)"),
            html.P(f"Avg: {avg}  |  Median: {med}  |  Range: {mn}-{mx}"),
            html.P(f"Largest Win Margin: {max_win}"),
            html.P(f"Streak: {scount} {stype}{'s' if scount > 1 else ''}"),
            html.P(f"Form (last 5): {form:.0f}%", style={'fontWeight': 'bold'}),
        ]), style={"backgroundColor": CARD_BG, "display": "inline-block",
                    "marginRight": "20px", "minWidth": "280px"}))

    wr_fig = go.Figure(fig_data)
    wr_fig.update_layout(title='Cumulative Win % Over Time',
                         yaxis={'tickformat': '.0%', 'range': [0, 1]}, xaxis_title='Game Number',
                         template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    elo_df, p_elo = compute_elo(df_raw)
    elo_fig = go.Figure()
    elo_fig.add_trace(go.Scatter(x=elo_df['Game'], y=elo_df['SB Elo'], mode='lines+markers',
                                 name='SB Elo', line=dict(color=SB_COLOR)))
    elo_fig.add_trace(go.Scatter(x=elo_df['Game'], y=elo_df['AV Elo'], mode='lines+markers',
                                 name='AV Elo', line=dict(color=AV_COLOR)))
    elo_fig.update_layout(
        title=f'Elo Ratings (SB: {p_elo["SB"]:.0f} | AV: {p_elo["AV"]:.0f})',
        xaxis_title='Game Number', yaxis_title='Elo',
        template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    return wr_fig, elo_fig, summary


@app.callback(
    Output('score-trend-line', 'figure'),
    Input('data-refresh-flag', 'data'),
    Input('rolling-window-slider', 'value'),
    Input('date-filter', 'start_date'), Input('date-filter', 'end_date'),
    Input('map-filter', 'value'), Input('corp-filter', 'value'),
)
def update_score_trend(_, window, start_date, end_date, maps, corps):
    df = filter_raw_df(start_date, end_date, maps, corps)
    df = df.dropna(subset=["Date", "SB Score", "AV Score"]).sort_values("Date")
    trend = df[['SB Score', 'AV Score']].rolling(window=window, min_periods=1).mean()
    trend['Date'] = df['Date'].values
    trend = trend.rename(columns={"SB Score": "SB (rolling)", "AV Score": "AV (rolling)"})

    fig = px.line(trend, x='Date', y=["SB (rolling)", "AV (rolling)"],
                  title=f"{window}-Game Rolling Avg Score")
    fig.for_each_trace(lambda t: t.update(line=dict(color=SB_COLOR)) if t.name == "SB (rolling)"
                       else t.update(line=dict(color=AV_COLOR)))
    fig.add_scatter(x=df['Date'], y=df['SB Score'], mode='markers', name='SB Raw',
                    marker=dict(color=SB_COLOR, size=6, opacity=0.5))
    fig.add_scatter(x=df['Date'], y=df['AV Score'], mode='markers', name='AV Raw',
                    marker=dict(color=AV_COLOR, size=6, opacity=0.5))
    fig.update_layout(xaxis_title="Date", yaxis_title="Score",
                      template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    return fig


@app.callback(Output('cumulative-win-margin', 'figure'), *FILTER_INPUTS)
def update_cum_margin(_, start_date, end_date, maps, corps):
    df = filter_raw_df(start_date, end_date, maps, corps)
    df = df.dropna(subset=["Date", "SB Score", "AV Score"]).sort_values("Date")
    df['Net'] = df['SB Score'] - df['AV Score']
    df['Cum'] = df['Net'].cumsum()
    fig = px.line(df, x='Date', y='Cum', title='Cumulative Win Margin (SB - AV)', markers=True)
    fig.update_layout(xaxis_title="Date", yaxis_title="Cumulative Net Points",
                      template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    return fig


@app.callback(
    Output('score-distribution', 'figure'), Output('score-cdf', 'figure'),
    Output('score-diff-pdf', 'figure'), Output('score-diff-cdf', 'figure'),
    Output('combined-total-pdf', 'figure'), Output('combined-total-cdf', 'figure'),
    Input('bin-slider', 'value'), Input('data-refresh-flag', 'data'),
    Input('date-filter', 'start_date'), Input('date-filter', 'end_date'),
    Input('map-filter', 'value'), Input('corp-filter', 'value'),
)
def update_score_graphs(bins, _, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    sb = df[df['Player'] == 'SB']; av = df[df['Player'] == 'AV']

    sc, sp, scdf = compute_pdf_cdf(sb['Score'], bins)
    ac, ap, acdf = compute_pdf_cdf(av['Score'], bins)

    pdf_f = go.Figure()
    pdf_f.add_trace(go.Scatter(x=sc, y=sp, mode='lines', name='SB', line=dict(color=SB_COLOR)))
    pdf_f.add_trace(go.Scatter(x=ac, y=ap, mode='lines', name='AV', line=dict(color=AV_COLOR)))
    pdf_f.update_layout(title='PDF of Player Scores', template='plotly_dark',
                        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    cdf_f = go.Figure()
    cdf_f.add_trace(go.Scatter(x=sc, y=scdf, mode='lines', name='SB', line=dict(color=SB_COLOR)))
    cdf_f.add_trace(go.Scatter(x=ac, y=acdf, mode='lines', name='AV', line=dict(color=AV_COLOR)))
    cdf_f.update_layout(title='CDF of Player Scores', template='plotly_dark',
                        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    diffs = sb['Score'].values - av['Score'].values
    dc, dp, dcdf = compute_pdf_cdf(diffs, bins)
    dpf = go.Figure([go.Scatter(x=dc, y=dp, mode='lines', name='Diff', line=dict(color='#e74c3c'))])
    dpf.update_layout(title='PDF of Score Diff (SB-AV)', template='plotly_dark',
                      paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    dcf = go.Figure([go.Scatter(x=dc, y=dcdf, mode='lines', name='Diff', line=dict(color='#e74c3c'))])
    dcf.update_layout(title='CDF of Score Diff (SB-AV)', template='plotly_dark',
                      paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    totals = sb['Score'].values + av['Score'].values
    tc, tp, tcdf = compute_pdf_cdf(totals, bins)
    tpf = go.Figure([go.Scatter(x=tc, y=tp, mode='lines', name='Total', line=dict(color='#2ecc71'))])
    tpf.update_layout(title='PDF of Combined Total', template='plotly_dark',
                      paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    tcf = go.Figure([go.Scatter(x=tc, y=tcdf, mode='lines', name='Total', line=dict(color='#2ecc71'))])
    tcf.update_layout(title='CDF of Combined Total', template='plotly_dark',
                      paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    return pdf_f, cdf_f, dpf, dcf, tpf, tcf


@app.callback(
    Output('corp-matchup-count', 'figure'), Output('corp-matchup-winrate', 'figure'),
    *FILTER_INPUTS,
)
def update_corp_vs_corp(_, start_date, end_date, maps, corps):
    df = filter_raw_df(start_date, end_date, maps, corps)
    df = df.dropna(subset=['SB Corp', 'AV Corp', 'Winner'])

    cm = df.groupby(['SB Corp', 'AV Corp']).size().unstack(fill_value=0)
    fc = px.imshow(cm, labels=dict(x="AV Corp", y="SB Corp", color="Count"),
                   title="Corp vs Corp Count", width=600, height=600, color_continuous_scale='Blues')
    fc.update_layout(template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    df['SB Win'] = (df['Winner'] == 'SB').astype(int)
    wm = df.pivot_table(index='SB Corp', columns='AV Corp', values='SB Win', aggfunc='mean')
    fw = px.imshow(wm, labels=dict(x="AV Corp", y="SB Corp", color="Win Rate"),
                   title="Corp vs Corp Win Rate (SB)", color_continuous_scale='RdYlGn',
                   zmin=0, zmax=1, width=600, height=600)
    fw.update_layout(template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    return fc, fw


@app.callback(Output('corp-boxplot', 'figure'), *FILTER_INPUTS)
def update_corp_boxplot(_, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    order = sorted(df['Corporation'].dropna().unique())
    fig = px.box(df, x='Corporation', y='Score', color='Player', title='Score by Corporation',
                 points="all", category_orders={'Corporation': order},
                 color_discrete_map={'SB': SB_COLOR, 'AV': AV_COLOR})
    fig.update_layout(xaxis_tickangle=-45, template='plotly_dark',
                      paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    return fig


@app.callback(
    Output('corp-play-count-diverging', 'figure'),
    Input('data-refresh-flag', 'data'), Input('corp-sort-dropdown', 'value'),
    Input('date-filter', 'start_date'), Input('date-filter', 'end_date'),
    Input('map-filter', 'value'), Input('corp-filter', 'value'),
)
def update_corp_play_count(_, sort_by, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    cc = df.groupby(['Corporation', 'Player']).size().unstack(fill_value=0)
    if sort_by == 'SB':
        cc = cc.sort_values('SB', ascending=True)
    elif sort_by == 'AV':
        cc = cc.sort_values('AV', ascending=True)
    else:
        cc = cc.sort_index(ascending=False)

    fig = go.Figure()
    fig.add_trace(go.Bar(y=cc.index, x=-cc['SB'], name='SB', orientation='h',
                         marker=dict(color=SB_COLOR), text=cc['SB'], textposition='auto'))
    fig.add_trace(go.Bar(y=cc.index, x=cc['AV'], name='AV', orientation='h',
                         marker=dict(color=AV_COLOR), text=cc['AV'], textposition='auto'))
    ms = max(cc['SB']) if len(cc) else 1
    ma = max(cc['AV']) if len(cc) else 1
    fig.update_layout(
        title='Corp Play Count by Player',
        xaxis=dict(title='Games', tickvals=list(range(-ms, ma + 1, 2)),
                   ticktext=[str(abs(x)) for x in range(-ms, ma + 1, 2)]),
        yaxis=dict(title='Corporation'), barmode='overlay',
        height=max(400, len(cc) * 25), template='plotly_dark',
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    return fig


@app.callback(Output('corp-tier-list', 'figure'), *FILTER_INPUTS)
def update_corp_tier_list(_, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    MIN_G = 5
    rows = []
    for corp in sorted(df['Corporation'].dropna().unique()):
        c = df[df['Corporation'] == corp]
        g = len(c)
        if g < MIN_G:
            continue
        w = c['Winner'].sum()
        rows.append({'Corporation': corp, 'Games': g,
                     'Win %': round(w / g * 100, 1), 'Avg Score': round(c['Score'].mean(), 1)})
    td = pd.DataFrame(rows).sort_values('Win %', ascending=True)
    fig = go.Figure(go.Bar(
        y=td['Corporation'], x=td['Win %'], orientation='h',
        marker=dict(color=td['Win %'], colorscale='RdYlGn', cmin=0, cmax=100,
                    colorbar=dict(title='Win %')),
        text=td['Win %'].astype(str) + '% (' + td['Games'].astype(str) + 'g)',
        textposition='auto'))
    fig.update_layout(title=f'Corp Tier List (min {MIN_G} games)', xaxis_title='Win %',
                      template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
                      height=max(400, len(td) * 28))
    return fig


@app.callback(Output('corp-summary-table', 'children'), *FILTER_INPUTS)
def update_corp_summary_table(_, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    rows = []
    for corp in sorted(df['Corporation'].unique()):
        row = {'Corporation': corp}
        sg = ag = 0
        for player in ['SB', 'AV']:
            p = df[(df['Corporation'] == corp) & (df['Player'] == player)]
            g = len(p); w = int(p['Winner'].sum())
            row[f'{player} Games'] = g; row[f'{player} Wins'] = w
            row[f'{player} Win %'] = round(w / g * 100, 1) if g else 0
            if player == 'SB': sg = g
            else: ag = g
        b = df[df['Corporation'] == corp]
        tg = len(b); tw = int(b['Winner'].sum())
        row['Total Games'] = tg; row['Total Wins'] = tw
        row['Total Win %'] = round(tw / tg * 100, 1) if tg else 0
        row['Play Diff'] = sg - ag
        rows.append(row)

    cols = [{"name": c, "id": c, "type": "numeric"} if c == "Play Diff" else {"name": c, "id": c}
            for c in rows[0].keys()] if rows else []
    return dash_table.DataTable(
        columns=cols, data=rows, sort_action='native', sort_mode='multi',
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'center', 'backgroundColor': CARD_BG, 'color': 'white'},
        style_header={'backgroundColor': '#0f3460', 'fontWeight': 'bold'},
        style_data_conditional=[
            {'if': {'filter_query': '{Play Diff} > 4', 'column_id': 'Play Diff'},
             'color': SB_COLOR, 'fontWeight': 'bold'},
            {'if': {'filter_query': '{Play Diff} < -4', 'column_id': 'Play Diff'},
             'color': AV_COLOR, 'fontWeight': 'bold'},
        ])


@app.callback(Output('map-avg-score', 'figure'), *FILTER_INPUTS)
def update_map_avg_score(_, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    fig = px.box(df, x='Map', y='Score', color='Player', points='all',
                 title='Score by Map and Player',
                 color_discrete_map={'SB': SB_COLOR, 'AV': AV_COLOR})
    fig.update_layout(template='plotly_dark', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)
    return fig


@app.callback(
    Output('map-summary-table', 'data'), Output('map-summary-table', 'columns'),
    *FILTER_INPUTS,
)
def update_map_summary_table(_, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    summary = []
    for m in sorted(df['Map'].unique()):
        md = df[df['Map'] == m]
        sb = md[md['Player'] == 'SB']; av = md[md['Player'] == 'AV']
        summary.append({
            'Map': m, 'Games': md['Game'].nunique(),
            'SB Wins': int(sb['Winner'].sum()), 'AV Wins': int(av['Winner'].sum()),
            'SB Win %': round(100 * sb['Winner'].sum() / len(sb), 1) if len(sb) else 0,
            'AV Win %': round(100 * av['Winner'].sum() / len(av), 1) if len(av) else 0,
            'SB Avg': round(sb['Score'].mean(), 1) if len(sb) else 0,
            'AV Avg': round(av['Score'].mean(), 1) if len(av) else 0,
            'Avg Combined': round(md['Score'].mean() * 2, 1),
        })
    cols = [{"name": c, "id": c} for c in summary[0].keys()] if summary else []
    return summary, cols


@app.callback(Output('corp-map-summary-table', 'children'), *FILTER_INPUTS)
def update_corp_map_summary(_, start_date, end_date, maps, corps):
    df = filter_long_df(start_date, end_date, maps, corps)
    g = (df.groupby(['Map', 'Corporation'])
         .agg(Games=('Score', 'count'), Wins=('Winner', 'sum'))
         .reset_index())
    g['Win %'] = (g['Wins'] / g['Games'] * 100).round(1)
    pivot = g.pivot(index='Corporation', columns='Map', values='Win %').fillna('-').sort_index().reset_index()
    return html.Div([
        html.H4("Corp Performance by Map (Win %)", className="mt-4"),
        dash_table.DataTable(
            columns=[{'name': c, 'id': c} for c in pivot.columns],
            data=pivot.to_dict('records'), page_size=30,
            style_table={'overflowX': 'auto'}, sort_action='native',
            style_cell={'textAlign': 'center', 'backgroundColor': CARD_BG, 'color': 'white'},
            style_header={'fontWeight': 'bold', 'backgroundColor': '#0f3460'})
    ])


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8050))
    debug_mode = os.environ.get("DEBUG", "False") == "True"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)

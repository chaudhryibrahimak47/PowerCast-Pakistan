import warnings
warnings.filterwarnings('ignore')

import base64
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Pakistan Electricity Generation',
    page_icon='⚡',
    layout='wide'
)

# ── Dark theme CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
[data-testid="stAppViewContainer"] { background-color: #0e1117; }
[data-testid="stSidebar"]          { background-color: #161b22; border-right: 1px solid #30363d; }
[data-testid="stHeader"]           { background-color: #0e1117; }

/* Sidebar text */
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* Sidebar nav buttons — flat row style, no outlines */
[data-testid="stSidebar"] .stButton > button {
    background-color: transparent;
    color: #8b949e !important;
    border: none !important;
    border-radius: 0px !important;
    text-align: left !important;
    font-size: 13px !important;
    padding: 9px 16px !important;
    margin: 0 !important;
    width: 100% !important;
    box-shadow: none !important;
    border-left: 3px solid transparent !important;
    transition: all 0.15s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: rgba(88,166,255,0.08) !important;
    color: #c9d1d9 !important;
    border-left: 3px solid #30363d !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: rgba(31,111,235,0.15) !important;
    color: #58a6ff !important;
    border-left: 3px solid #58a6ff !important;
    font-weight: 600 !important;
}

/* KPI metric cards */
[data-testid="metric-container"] {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px;
}
[data-testid="stMetricValue"]  { color: #58a6ff !important; font-size: 1.6rem !important; }
[data-testid="stMetricLabel"]  { color: #8b949e !important; }
[data-testid="stMetricDelta"]  { color: #3fb950 !important; }

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background-color: #161b22;
    color: #8b949e;
    border-radius: 6px 6px 0 0;
    padding: 8px 16px;
}
.stTabs [aria-selected="true"] {
    background-color: #1f6feb !important;
    color: #ffffff !important;
}

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #30363d; border-radius: 6px; }

/* Title */
h1 { color: #e6edf3 !important; }
h2, h3 { color: #c9d1d9 !important; }
p, li  { color: #8b949e; }

/* Divider */
hr { border-color: #30363d; }

/* Info box */
[data-testid="stInfo"] { background-color: #161b22; border-left: 4px solid #1f6feb; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
SOURCE_COLS = ['Hydel', 'Coal', 'Gas', 'RLNG', 'Nuclear', 'Solar', 'Wind',
               'RFO', 'HSD', 'Bagasse', 'Mixed', 'Iran_Import']
RENEWABLE   = ['Hydel', 'Solar', 'Wind', 'Bagasse']
THERMAL     = ['Coal', 'Gas', 'RLNG', 'RFO', 'HSD']

COLORS = {
    'Hydel': '#58a6ff', 'Coal': '#f85149', 'Gas': '#3fb950',
    'RLNG': '#d29922',  'Nuclear': '#bc8cff', 'Solar': '#ff7b72',
    'Wind': '#39d353',  'RFO': '#db6d28', 'HSD': '#e3b341',
    'Bagasse': '#8b949e', 'Mixed': '#6e7681', 'Iran_Import': '#79c0ff',
}

PLOT_LAYOUT = dict(
    paper_bgcolor='#161b22',
    plot_bgcolor='#0d1117',
    font=dict(color='#c9d1d9'),
    xaxis=dict(gridcolor='#21262d', linecolor='#30363d'),
    yaxis=dict(gridcolor='#21262d', linecolor='#30363d'),
)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    core = pd.read_csv('core_electricity_data.csv', index_col='date', parse_dates=True)
    feat = pd.read_csv('featured_electricity_data.csv', index_col='date', parse_dates=True)
    feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    return core, feat

core, feat = load_data()

# ── Logo helper ───────────────────────────────────────────────────────────────
def get_logo_b64():
    try:
        with open('au_logo.png', 'rb') as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return None

logo_b64 = get_logo_b64()

# ── Sidebar ───────────────────────────────────────────────────────────────────
if logo_b64:
    st.sidebar.markdown(
        f'<img src="data:image/png;base64,{logo_b64}" width="100" '
        f'style="display:block;margin:0 auto 10px;border-radius:10px;padding:6px;background:#ffffff;">',
        unsafe_allow_html=True
    )

st.sidebar.markdown(
    '<p style="text-align:center;font-size:15px;font-weight:700;color:#e6edf3;margin:0;">⚡ Pakistan Electricity</p>'
    '<p style="text-align:center;font-size:11px;color:#8b949e;margin:2px 0 12px;">Jul 2012 – Feb 2026</p>',
    unsafe_allow_html=True
)
st.sidebar.markdown('<hr style="border-color:#30363d;margin:8px 0;">', unsafe_allow_html=True)

# Button navigation
PAGES = ['Overview', 'EDA', 'SARIMA', 'Prophet', 'XGBoost', 'Model Comparison']
ICONS = ['🏠', '📊', '📉', '🔮', '🌲', '📈']

if 'page' not in st.session_state:
    st.session_state.page = 'Overview'

st.sidebar.markdown(
    '<p style="font-size:10px;color:#8b949e;letter-spacing:1.5px;'
    'text-transform:uppercase;margin:4px 0 2px 16px;">Navigation</p>',
    unsafe_allow_html=True
)
for icon, p in zip(ICONS, PAGES):
    if st.sidebar.button(
        f'{icon}  {p}', use_container_width=True,
        type='primary' if st.session_state.page == p else 'secondary',
        key=f'nav_{p}'
    ):
        st.session_state.page = p

page = st.session_state.page

st.sidebar.markdown('<hr style="border-color:#30363d;margin:12px 0;">', unsafe_allow_html=True)
st.sidebar.markdown(
    f'<p style="font-size:11px;color:#8b949e;">'
    f'<b style="color:#c9d1d9;">Data</b><br>'
    f'<code>{len(core)}</code> months · <code>{len(SOURCE_COLS)}</code> sources<br>'
    f'Source: NEPRA</p>',
    unsafe_allow_html=True
)
st.sidebar.markdown('<hr style="border-color:#30363d;margin:8px 0;">', unsafe_allow_html=True)
st.sidebar.markdown(
    '<p style="font-size:11px;color:#8b949e;line-height:1.8;">'
    '<b style="color:#c9d1d9;">Made by:</b><br>'
    'Chaudhry Ibrahim Asad Khan &nbsp;<code>242879</code><br>'
    'M Abubakar &nbsp;<code>242005</code><br>'
    'Ali Asghar &nbsp;<code>242861</code>'
    '</p>',
    unsafe_allow_html=True
)

# ══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == 'Overview':
    st.markdown(
        '<h1 style="font-size:2rem;font-weight:700;color:#e6edf3;"> Pakistan Electricity Generation</h1>'
        '<p style="color:#8b949e;margin-top:-8px;">Interactive analysis of monthly GWh by source · Jul 2012 – Feb 2026 · 3 ML models</p>',
        unsafe_allow_html=True
    )

    # Tab bar (mimicking the reference app)
    tab_overview, tab_raw = st.tabs(['📋 Overview', '📊 Quick Stats'])

    with tab_overview:
        # KPI row
        latest       = core.index.max()
        total_latest = core.loc[latest, 'Total']
        avg_2013     = core[core.index.year == 2013]['Total'].mean()
        avg_2025     = core[core.index.year == 2025]['Total'].mean()
        growth       = (avg_2025 / avg_2013 - 1) * 100
        renew_latest = core.loc[latest, RENEWABLE].sum() / core.loc[latest, 'Total'] * 100
        peak_month   = core['Total'].idxmax().strftime('%b %Y')
        peak_val     = core['Total'].max()

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric('Latest Total',     f"{total_latest:,.0f} GWh", latest.strftime('%b %Y'))
        c2.metric('2013 Monthly Avg', f"{avg_2013:,.0f} GWh")
        c3.metric('2025 Monthly Avg', f"{avg_2025:,.0f} GWh",     f"+{growth:.1f}%")
        c4.metric('Renewable Share',  f"{renew_latest:.1f}%",      latest.strftime('%b %Y'))
        c5.metric('All-Time Peak',    f"{peak_val:,.0f} GWh",      peak_month)

        st.markdown('<br>', unsafe_allow_html=True)

        col_left, col_right = st.columns(2)

        with col_left:
            # Total trend
            roll12 = core['Total'].rolling(12, min_periods=1).mean()
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=core.index, y=core['Total'], mode='lines', name='Monthly',
                line=dict(color='#1f6feb', width=1), opacity=0.35,
                fill='tozeroy', fillcolor='rgba(31,111,235,0.06)'
            ))
            fig.add_trace(go.Scatter(
                x=core.index, y=roll12, mode='lines', name='12M Avg',
                line=dict(color='#58a6ff', width=2.2)
            ))
            fig.update_layout(**PLOT_LAYOUT,
                              title=dict(text='Total Generation Trend', font=dict(color='#e6edf3', size=13)),
                              yaxis_title='GWh', hovermode='x unified',
                              height=300, margin=dict(t=40, b=20, l=10, r=10),
                              legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=10)))
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            # Renewable vs Thermal donut (latest year avg)
            latest_yr = core[core.index.year == core.index.max().year]
            mix_vals  = [latest_yr[RENEWABLE].sum(axis=1).mean(),
                         latest_yr[THERMAL].sum(axis=1).mean(),
                         latest_yr[['Nuclear','Mixed','Iran_Import']].sum(axis=1).mean()]
            fig2 = go.Figure(go.Pie(
                labels=['Renewable', 'Thermal', 'Other'],
                values=mix_vals,
                hole=0.55,
                marker=dict(colors=['#3fb950', '#f85149', '#8b949e']),
                textfont=dict(color='#e6edf3')
            ))
            fig2.update_layout(**PLOT_LAYOUT,
                               title=dict(text=f'Generation Mix ({core.index.max().year} avg)',
                                          font=dict(color='#e6edf3', size=13)),
                               height=300, margin=dict(t=40, b=20, l=10, r=10),
                               legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=10)))
            st.plotly_chart(fig2, use_container_width=True)

        # Stacked area
        smooth = core[SOURCE_COLS].rolling(12, min_periods=1).mean()
        fig3 = go.Figure()
        for col in SOURCE_COLS:
            fig3.add_trace(go.Scatter(
                x=core.index, y=smooth[col], name=col,
                stackgroup='one', mode='lines',
                line=dict(width=0.5, color=COLORS[col]),
                fillcolor=COLORS[col]
            ))
        fig3.update_layout(**PLOT_LAYOUT,
                           title=dict(text='Electricity Generation Mix Over Time (12M rolling)',
                                      font=dict(color='#e6edf3', size=13)),
                           yaxis_title='GWh', hovermode='x unified',
                           height=360, margin=dict(t=40, b=20, l=10, r=10),
                           legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=10), orientation='h', y=-0.2))
        st.plotly_chart(fig3, use_container_width=True)

    with tab_raw:
        st.markdown('#### Dataset Preview')
        st.dataframe(
            core.tail(24).style.format('{:,.1f}').background_gradient(cmap='Blues', axis=0),
            use_container_width=True
        )
        st.caption(f'Showing latest 24 months of {len(core)} total rows')

# ══════════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'EDA':
    st.markdown('<h1>📊 Exploratory Data Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<hr style="border-color:#30363d;">', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        '📈 Source Trends', '🌿 Renewable vs Thermal',
        '🗓️ Heatmap', '🔄 Decomposition', '🔗 Correlations'
    ])

    with tab1:
        selected = st.multiselect('Select sources',
                                  SOURCE_COLS, default=['Hydel', 'Coal', 'Gas', 'RLNG', 'Solar'])
        show_avg = st.checkbox('Show 12M rolling average', value=True)
        fig = go.Figure()
        for col in selected:
            fig.add_trace(go.Scatter(x=core.index, y=core[col], name=col, mode='lines',
                                     line=dict(color=COLORS[col], width=1.3), opacity=0.8))
            if show_avg:
                fig.add_trace(go.Scatter(
                    x=core.index, y=core[col].rolling(12, min_periods=1).mean(),
                    name=f'{col} avg', line=dict(color=COLORS[col], width=2, dash='dash'),
                    showlegend=False))
        fig.update_layout(**PLOT_LAYOUT, yaxis_title='GWh',
                          hovermode='x unified', height=450,
                          margin=dict(t=20, b=20), legend=dict(bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        renewable_pct = (core[RENEWABLE].sum(axis=1) / core['Total'] * 100).rolling(12, min_periods=1).mean()
        thermal_pct   = (core[THERMAL].sum(axis=1)   / core['Total'] * 100).rolling(12, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=core.index, y=renewable_pct, name='Renewable %',
                                 fill='tozeroy', line=dict(color='#3fb950', width=2),
                                 fillcolor='rgba(63,185,80,0.15)'))
        fig.add_trace(go.Scatter(x=core.index, y=thermal_pct, name='Thermal %',
                                 fill='tozeroy', line=dict(color='#f85149', width=2),
                                 fillcolor='rgba(248,81,73,0.15)'))
        fig.add_hline(y=50, line_dash='dash', line_color='#8b949e', opacity=0.5)
        fig.update_layout(**PLOT_LAYOUT, yaxis_title='Share (%)', yaxis_range=[0, 100],
                          hovermode='x unified', height=400,
                          margin=dict(t=20, b=20), legend=dict(bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.metric('Renewable Share 2013', f"{(core[core.index.year==2013][RENEWABLE].sum(axis=1)/core[core.index.year==2013]['Total']*100).mean():.1f}%")
        c2.metric('Renewable Share 2025', f"{(core[core.index.year==2025][RENEWABLE].sum(axis=1)/core[core.index.year==2025]['Total']*100).mean():.1f}%")

    with tab3:
        heatmap_df = pd.DataFrame({
            'year': core.index.year, 'month': core.index.month, 'value': core['Total'].values
        }).pivot(index='year', columns='month', values='value')
        heatmap_df.columns = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        fig = px.imshow(heatmap_df, color_continuous_scale='Blues',
                        labels=dict(color='GWh'), text_auto='.0f', aspect='auto')
        fig.update_layout(**PLOT_LAYOUT,
                          title=dict(text='Total Generation — Year vs Month (GWh)',
                                     font=dict(color='#e6edf3')),
                          height=500, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        decomp_source = st.selectbox('Select source', ['Total'] + SOURCE_COLS)
        decomp = seasonal_decompose(core[decomp_source], model='additive', period=12)
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                            subplot_titles=['Observed','Trend','Seasonal','Residual'],
                            vertical_spacing=0.07)
        for i, (name, data, color) in enumerate([
            ('Observed', decomp.observed, '#58a6ff'),
            ('Trend',    decomp.trend,    '#3fb950'),
            ('Seasonal', decomp.seasonal, '#d29922'),
            ('Residual', decomp.resid,    '#f85149')
        ], start=1):
            fig.add_trace(go.Scatter(x=core.index, y=data, name=name,
                                     line=dict(color=color, width=1.2)), row=i, col=1)
        fig.update_layout(**PLOT_LAYOUT, height=600, showlegend=False,
                          margin=dict(t=40, b=20), hovermode='x unified')
        for i in range(1, 5):
            fig.update_xaxes(gridcolor='#21262d', row=i, col=1)
            fig.update_yaxes(gridcolor='#21262d', row=i, col=1)
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        corr = core[SOURCE_COLS].corr().round(2)
        fig  = px.imshow(corr, color_continuous_scale='RdBu_r',
                         zmin=-1, zmax=1, text_auto=True, aspect='auto')
        fig.update_layout(**PLOT_LAYOUT,
                          title=dict(text='Correlation Matrix', font=dict(color='#e6edf3')),
                          height=550, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
        rows_c = []
        for i in range(len(SOURCE_COLS)):
            for j in range(i+1, len(SOURCE_COLS)):
                v = corr.values[i, j]
                if abs(v) > 0.5:
                    rows_c.append({'Source A': SOURCE_COLS[i], 'Source B': SOURCE_COLS[j],
                                   'Correlation': v, 'Relationship': 'Move together' if v > 0 else 'Substitute'})
        if rows_c:
            st.dataframe(pd.DataFrame(rows_c).sort_values('Correlation', key=abs, ascending=False),
                         use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# SARIMA
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'SARIMA':
    st.markdown('<h1>📉 SARIMA Forecast</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8b949e;">Forecasting <b>Total generation</b> using SARIMAX(1,1,1)(1,1,1,12)</p>', unsafe_allow_html=True)
    st.markdown('<hr style="border-color:#30363d;">', unsafe_allow_html=True)

    forecast_months = st.slider('Forecast horizon (months)', 6, 24, 12)

    with st.spinner('Fitting SARIMA model...'):
        series = core['Total'].copy()
        train, test = series.iloc[:-24], series.iloc[-24:]
        sarima_fit = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12),
                             enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        sarima_pred = sarima_fit.predict(start=test.index[0], end=test.index[-1])
        mae  = mean_absolute_error(test, sarima_pred)
        rmse = np.sqrt(mean_squared_error(test, sarima_pred))
        mape = (np.abs((test.values - sarima_pred.values) / test.values) * 100).mean()
        sarima_full = SARIMAX(series, order=(1,1,1), seasonal_order=(1,1,1,12),
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fc_result = sarima_full.get_forecast(steps=forecast_months)
        fc_mean   = fc_result.predicted_mean
        fc_ci     = fc_result.conf_int(alpha=0.2)
        fc_index  = pd.date_range(start=series.index[-1], periods=forecast_months+1, freq='ME')[1:]

    c1, c2, c3 = st.columns(3)
    c1.metric('MAE',  f'{mae:,.0f} GWh')
    c2.metric('RMSE', f'{rmse:,.0f} GWh')
    c3.metric('MAPE', f'{mape:.1f}%')

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, name='Actual',
                             line=dict(color='#58a6ff', width=1.2), opacity=0.6))
    fig.add_trace(go.Scatter(x=test.index, y=sarima_pred, name='Test fit',
                             line=dict(color='#d29922', width=1.5, dash='dash')))
    fig.add_trace(go.Scatter(x=fc_index, y=fc_mean, name='Forecast',
                             line=dict(color='#f85149', width=2)))
    fig.add_trace(go.Scatter(
        x=list(fc_index) + list(fc_index[::-1]),
        y=list(fc_ci.iloc[:,1]) + list(fc_ci.iloc[:,0][::-1]),
        fill='toself', fillcolor='rgba(248,81,73,0.12)',
        line=dict(color='rgba(0,0,0,0)'), name='80% CI'))
    fig.add_vline(x=series.index[-1], line_dash='dot', line_color='#8b949e')
    fig.update_layout(**PLOT_LAYOUT, yaxis_title='GWh', hovermode='x unified',
                      height=420, margin=dict(t=20, b=20),
                      legend=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('**Forecast table:**')
    fc_table = pd.DataFrame({
        'Forecast (GWh)': fc_mean.round(0),
        'Lower 80% CI':   fc_ci.iloc[:,0].round(0),
        'Upper 80% CI':   fc_ci.iloc[:,1].round(0)
    })
    fc_table.index = fc_index.strftime('%b %Y')
    st.dataframe(fc_table, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PROPHET
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'Prophet':
    st.markdown('<h1>🔮 Prophet Forecast</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8b949e;">Per-source forecast · yearly seasonality + is_summer regressor</p>', unsafe_allow_html=True)
    st.markdown('<hr style="border-color:#30363d;">', unsafe_allow_html=True)

    source    = st.selectbox('Select source', SOURCE_COLS, index=0)
    fc_months = st.slider('Forecast horizon (months)', 6, 24, 12)

    with st.spinner(f'Fitting Prophet for {source}...'):
        prophet_df = core[[source]].reset_index()
        prophet_df.columns = ['ds', 'y']
        prophet_df['is_summer'] = prophet_df['ds'].dt.month.isin([4,5,6,7,8,9]).astype(int)
        p_train, p_test = prophet_df.iloc[:-24], prophet_df.iloc[-24:]
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                    daily_seasonality=False, seasonality_mode='multiplicative')
        m.add_regressor('is_summer')
        m.fit(p_train)
        future = m.make_future_dataframe(periods=24+fc_months, freq='ME')
        future['is_summer'] = future['ds'].dt.month.isin([4,5,6,7,8,9]).astype(int)
        forecast = m.predict(future)
        test_preds   = forecast[forecast['ds'].isin(p_test['ds'])]['yhat'].values
        future_preds = forecast[forecast['ds'] > prophet_df['ds'].max()]
        actual = p_test['y'].values
        mae_p  = mean_absolute_error(actual, test_preds)
        rmse_p = np.sqrt(mean_squared_error(actual, test_preds))
        mape_p = (np.abs((actual - test_preds) / (actual + 1)) * 100).mean()

    c1, c2, c3 = st.columns(3)
    c1.metric('MAE',  f'{mae_p:,.0f} GWh')
    c2.metric('RMSE', f'{rmse_p:,.0f} GWh')
    c3.metric('MAPE', f'{mape_p:.1f}%')

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prophet_df['ds'], y=prophet_df['y'], name='Actual',
                             line=dict(color='#58a6ff', width=1.2), opacity=0.6))
    fig.add_trace(go.Scatter(x=p_test['ds'], y=test_preds, name='Test fit',
                             line=dict(color='#d29922', width=1.5, dash='dash')))
    fig.add_trace(go.Scatter(x=future_preds['ds'], y=future_preds['yhat'], name='Forecast',
                             line=dict(color='#3fb950', width=2)))
    fig.add_trace(go.Scatter(
        x=list(future_preds['ds']) + list(future_preds['ds'][::-1]),
        y=list(future_preds['yhat_upper']) + list(future_preds['yhat_lower'][::-1]),
        fill='toself', fillcolor='rgba(63,185,80,0.12)',
        line=dict(color='rgba(0,0,0,0)'), name='Uncertainty'))
    fig.add_vline(x=prophet_df['ds'].max(), line_dash='dot', line_color='#8b949e')
    fig.update_layout(**PLOT_LAYOUT, title=dict(text=f'Prophet — {source}', font=dict(color='#e6edf3')),
                      yaxis_title='GWh', hovermode='x unified',
                      height=420, margin=dict(t=40, b=20),
                      legend=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('**Forecast table:**')
    fc_tbl = future_preds[['ds','yhat','yhat_lower','yhat_upper']].copy()
    fc_tbl.columns = ['Month','Forecast (GWh)','Lower CI','Upper CI']
    fc_tbl['Month'] = fc_tbl['Month'].dt.strftime('%b %Y')
    st.dataframe(fc_tbl.set_index('Month').round(0), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# XGBOOST
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'XGBoost':
    st.markdown('<h1>🌲 XGBoost Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8b949e;">Per-source prediction using lag, rolling, calendar, and share features</p>', unsafe_allow_html=True)
    st.markdown('<hr style="border-color:#30363d;">', unsafe_allow_html=True)

    source = st.selectbox('Select source', SOURCE_COLS, index=0)

    CALENDAR   = ['year', 'month_sin', 'month_cos', 'is_summer']
    TOTAL_LAGS = ['Total_lag1', 'Total_lag3', 'Total_lag6', 'Total_lag12']
    GROUPS     = ['Renewable_GWh', 'Thermal_GWh']

    with st.spinner(f'Fitting XGBoost for {source}...'):
        src_features = ([f'{source}_lag1', f'{source}_lag3', f'{source}_lag6', f'{source}_lag12',
                         f'{source}_roll3', f'{source}_roll12', f'{source}_yoy', f'{source}_share']
                        + CALENDAR + TOTAL_LAGS + GROUPS)
        src_features = [f for f in src_features if f in feat.columns]
        X, y = feat[src_features], feat[source]
        X_train, X_test = X.iloc[:-24], X.iloc[-24:]
        y_train, y_test = y.iloc[:-24], y.iloc[-24:]
        model = XGBRegressor(n_estimators=200, learning_rate=0.05,
                             max_depth=4, random_state=42, verbosity=0)
        model.fit(X_train, y_train)
        preds  = np.clip(model.predict(X_test), 0, None)
        mae_x  = mean_absolute_error(y_test, preds)
        rmse_x = np.sqrt(mean_squared_error(y_test, preds))
        mape_x = (np.abs((y_test.values - preds) / (y_test.values + 1)) * 100).mean()

    c1, c2, c3 = st.columns(3)
    c1.metric('MAE',  f'{mae_x:,.0f} GWh')
    c2.metric('RMSE', f'{rmse_x:,.0f} GWh')
    c3.metric('MAPE', f'{mape_x:.1f}%')

    context = core[source].iloc[-24-12:-24]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=context.index, y=context.values, name='Train context',
                             line=dict(color='#58a6ff', width=1, dash='dot'), opacity=0.4))
    fig.add_trace(go.Scatter(x=y_test.index, y=y_test.values, name='Actual',
                             line=dict(color='#58a6ff', width=1.8)))
    fig.add_trace(go.Scatter(x=y_test.index, y=preds, name='Predicted',
                             line=dict(color='#d29922', width=1.8, dash='dash')))
    fig.update_layout(**PLOT_LAYOUT,
                      title=dict(text=f'XGBoost — {source} (24-month test)', font=dict(color='#e6edf3')),
                      yaxis_title='GWh', hovermode='x unified',
                      height=380, margin=dict(t=40, b=20),
                      legend=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig, use_container_width=True)

    importance = pd.Series(model.feature_importances_, index=src_features).sort_values(ascending=True).tail(15)
    fig2 = go.Figure(go.Bar(x=importance.values, y=importance.index,
                            orientation='h', marker_color='#1f6feb'))
    fig2.update_layout(**PLOT_LAYOUT,
                       title=dict(text=f'Feature Importance — {source}', font=dict(color='#e6edf3')),
                       xaxis_title='Importance Score',
                       height=420, margin=dict(t=40, b=20))
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'Model Comparison':
    st.markdown('<h1>📈 Model Comparison</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8b949e;">SARIMA · Prophet · XGBoost — side by side across all sources</p>', unsafe_allow_html=True)
    st.markdown('<hr style="border-color:#30363d;">', unsafe_allow_html=True)

    st.info('Running all models — this may take a minute...')

    @st.cache_data
    def run_all_models():
        results = {}
        series  = core['Total'].copy()
        train, test = series.iloc[:-24], series.iloc[-24:]
        sf = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12),
                     enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        sp = sf.predict(start=test.index[0], end=test.index[-1])
        results['SARIMA'] = {'Total': {
            'mae':  mean_absolute_error(test, sp),
            'rmse': np.sqrt(mean_squared_error(test, sp)),
            'mape': (np.abs((test.values - sp.values) / test.values) * 100).mean()
        }}
        CALENDAR   = ['year','month_sin','month_cos','is_summer']
        TOTAL_LAGS = ['Total_lag1','Total_lag3','Total_lag6','Total_lag12']
        GROUPS     = ['Renewable_GWh','Thermal_GWh']
        prophet_res, xgb_res = {}, {}
        for source in SOURCE_COLS:
            pdf = core[[source]].reset_index()
            pdf.columns = ['ds','y']
            pdf['is_summer'] = pdf['ds'].dt.month.isin([4,5,6,7,8,9]).astype(int)
            pt, pte = pdf.iloc[:-24], pdf.iloc[-24:]
            pm = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                         daily_seasonality=False, seasonality_mode='multiplicative')
            pm.add_regressor('is_summer')
            pm.fit(pt)
            fut = pm.make_future_dataframe(periods=48, freq='ME')
            fut['is_summer'] = fut['ds'].dt.month.isin([4,5,6,7,8,9]).astype(int)
            fc  = pm.predict(fut)
            tp  = fc[fc['ds'].isin(pte['ds'])]['yhat'].values
            act = pte['y'].values
            prophet_res[source] = {
                'mae':  mean_absolute_error(act, tp),
                'rmse': np.sqrt(mean_squared_error(act, tp)),
                'mape': (np.abs((act - tp) / (act + 1)) * 100).mean()
            }
            feats = ([f'{source}_lag1',f'{source}_lag3',f'{source}_lag6',f'{source}_lag12',
                      f'{source}_roll3',f'{source}_roll12',f'{source}_yoy',f'{source}_share']
                     + CALENDAR + TOTAL_LAGS + GROUPS)
            feats = [f for f in feats if f in feat.columns]
            X, y  = feat[feats], feat[source]
            m = XGBRegressor(n_estimators=200, learning_rate=0.05,
                             max_depth=4, random_state=42, verbosity=0)
            m.fit(X.iloc[:-24], y.iloc[:-24])
            p = np.clip(m.predict(X.iloc[-24:]), 0, None)
            xgb_res[source] = {
                'mae':  mean_absolute_error(y.iloc[-24:], p),
                'rmse': np.sqrt(mean_squared_error(y.iloc[-24:], p)),
                'mape': (np.abs((y.iloc[-24:].values - p) / (y.iloc[-24:].values + 1)) * 100).mean()
            }
        results['Prophet'] = prophet_res
        results['XGBoost'] = xgb_res
        return results

    all_results = run_all_models()

    rows = []
    for src in SOURCE_COLS:
        rows.append({
            'Source':       src,
            'Prophet MAE':  all_results['Prophet'][src]['mae'],
            'Prophet MAPE': all_results['Prophet'][src]['mape'],
            'XGBoost MAE':  all_results['XGBoost'][src]['mae'],
            'XGBoost MAPE': all_results['XGBoost'][src]['mape'],
        })
    comp_df = pd.DataFrame(rows).set_index('Source')

    metric = st.radio('Compare by', ['MAPE (%)', 'MAE (GWh)'], horizontal=True)
    y_prophet = comp_df['Prophet MAPE'] if metric == 'MAPE (%)' else comp_df['Prophet MAE']
    y_xgb     = comp_df['XGBoost MAPE'] if metric == 'MAPE (%)' else comp_df['XGBoost MAE']
    y_label   = 'MAPE (%)' if metric == 'MAPE (%)' else 'MAE (GWh)'

    fig = go.Figure()
    fig.add_trace(go.Bar(name='Prophet', x=comp_df.index, y=y_prophet, marker_color='#d29922'))
    fig.add_trace(go.Bar(name='XGBoost', x=comp_df.index, y=y_xgb,     marker_color='#1f6feb'))
    fig.update_layout(**PLOT_LAYOUT, barmode='group', yaxis_title=y_label,
                      title=dict(text=f'Prophet vs XGBoost — {y_label} by Source',
                                 font=dict(color='#e6edf3')),
                      height=420, margin=dict(t=40, b=20),
                      legend=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig, use_container_width=True)

    sarima_m = all_results['SARIMA']['Total']
    st.markdown('**SARIMA — Total Generation (24-month test):**')
    c1, c2, c3 = st.columns(3)
    c1.metric('MAE',  f"{sarima_m['mae']:,.0f} GWh")
    c2.metric('RMSE', f"{sarima_m['rmse']:,.0f} GWh")
    c3.metric('MAPE', f"{sarima_m['mape']:.1f}%")

    st.markdown('<hr style="border-color:#30363d;">', unsafe_allow_html=True)
    st.markdown('**Full results table:**')
    disp = comp_df.copy()
    for col in disp.columns:
        disp[col] = disp[col].round(1 if 'MAPE' in col else 0)
    st.dataframe(disp, use_container_width=True)

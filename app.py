import warnings
warnings.filterwarnings('ignore')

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

# ── Constants ─────────────────────────────────────────────────────────────────
SOURCE_COLS = ['Hydel', 'Coal', 'Gas', 'RLNG', 'Nuclear', 'Solar', 'Wind',
               'RFO', 'HSD', 'Bagasse', 'Mixed', 'Iran_Import']
RENEWABLE   = ['Hydel', 'Solar', 'Wind', 'Bagasse']
THERMAL     = ['Coal', 'Gas', 'RLNG', 'RFO', 'HSD']

COLORS = {
    'Hydel'      : '#1f77b4', 'Coal'       : '#d62728',
    'Gas'        : '#2ca02c', 'RLNG'       : '#ff7f0e',
    'Nuclear'    : '#9467bd', 'Solar'      : '#e377c2',
    'Wind'       : '#17becf', 'RFO'        : '#8c564b',
    'HSD'        : '#bcbd22', 'Bagasse'    : '#7f7f7f',
    'Mixed'      : '#aec7e8', 'Iran_Import': '#ffbb78',
}

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    core = pd.read_csv('core_electricity_data.csv', index_col='date', parse_dates=True)
    feat = pd.read_csv('featured_electricity_data.csv', index_col='date', parse_dates=True)
    feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    return core, feat

core, feat = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title('⚡ Pakistan Electricity')
st.sidebar.markdown('**Jul 2012 – Feb 2026**')
st.sidebar.markdown('---')

page = st.sidebar.radio(
    'Navigate',
    ['Overview', 'EDA', 'SARIMA', 'Prophet', 'XGBoost', 'Model Comparison']
)

st.sidebar.markdown('---')
st.sidebar.markdown('**Data**')
st.sidebar.markdown(f'`{len(core)}` months · `{len(SOURCE_COLS)}` sources')
st.sidebar.markdown('Source: NEPRA')

# ══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == 'Overview':
    st.title('⚡ Pakistan Electricity Generation Dashboard')
    st.markdown('Monthly GWh by source · Jul 2012 – Feb 2026 · 4 ML models')
    st.markdown('---')

    # KPI cards
    col1, col2, col3, col4, col5 = st.columns(5)
    latest  = core.index.max()
    total_latest = core.loc[latest, 'Total']
    avg_2013 = core[core.index.year == 2013]['Total'].mean()
    avg_2025 = core[core.index.year == 2025]['Total'].mean()
    growth   = (avg_2025 / avg_2013 - 1) * 100
    renew_latest = core.loc[latest, RENEWABLE].sum() / core.loc[latest, 'Total'] * 100

    col1.metric('Latest Total', f"{total_latest:,.0f} GWh", f"{latest.strftime('%b %Y')}")
    col2.metric('2013 Monthly Avg', f"{avg_2013:,.0f} GWh")
    col3.metric('2025 Monthly Avg', f"{avg_2025:,.0f} GWh")
    col4.metric('13-Year Growth', f"{growth:.1f}%")
    col5.metric('Renewable Share', f"{renew_latest:.1f}%", f"{latest.strftime('%b %Y')}")

    st.markdown('---')

    # Total trend
    roll12 = core['Total'].rolling(12, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=core.index, y=core['Total'],
                             mode='lines', name='Monthly',
                             line=dict(color='steelblue', width=1), opacity=0.4))
    fig.add_trace(go.Scatter(x=core.index, y=roll12,
                             mode='lines', name='12M Rolling Avg',
                             line=dict(color='navy', width=2.5)))
    fig.update_layout(title='Total Electricity Generation — Pakistan',
                      yaxis_title='GWh', hovermode='x unified',
                      height=350, margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Stacked area
    smooth = core[SOURCE_COLS].rolling(12, min_periods=1).mean()
    fig2 = go.Figure()
    for col in SOURCE_COLS:
        fig2.add_trace(go.Scatter(
            x=core.index, y=smooth[col], name=col,
            stackgroup='one', mode='lines',
            line=dict(width=0.5),
            fillcolor=COLORS[col]
        ))
    fig2.update_layout(title='Electricity Generation Mix Over Time (12M rolling)',
                       yaxis_title='GWh', hovermode='x unified',
                       height=380, margin=dict(t=40, b=20))
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'EDA':
    st.title('📊 Exploratory Data Analysis')
    st.markdown('---')

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        '📈 Source Trends', '🌿 Renewable vs Thermal',
        '🗓️ Seasonality Heatmap', '🔄 Decomposition', '🔗 Correlations'
    ])

    with tab1:
        selected = st.multiselect('Select sources to compare',
                                  SOURCE_COLS, default=['Hydel', 'Coal', 'Gas', 'RLNG', 'Solar'])
        show_avg = st.checkbox('Show 12M rolling average', value=True)

        fig = go.Figure()
        for col in selected:
            fig.add_trace(go.Scatter(x=core.index, y=core[col],
                                     name=col, mode='lines',
                                     line=dict(color=COLORS[col], width=1.2), opacity=0.7))
            if show_avg:
                fig.add_trace(go.Scatter(
                    x=core.index,
                    y=core[col].rolling(12, min_periods=1).mean(),
                    name=f'{col} (12M avg)',
                    line=dict(color=COLORS[col], width=2, dash='dash'),
                    showlegend=False
                ))
        fig.update_layout(yaxis_title='GWh', hovermode='x unified',
                          height=450, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        renewable_pct = (core[RENEWABLE].sum(axis=1) / core['Total'] * 100).rolling(12, min_periods=1).mean()
        thermal_pct   = (core[THERMAL].sum(axis=1)   / core['Total'] * 100).rolling(12, min_periods=1).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=core.index, y=renewable_pct,
                                 name='Renewable %', fill='tozeroy',
                                 line=dict(color='green', width=2)))
        fig.add_trace(go.Scatter(x=core.index, y=thermal_pct,
                                 name='Thermal %', fill='tozeroy',
                                 line=dict(color='firebrick', width=2)))
        fig.add_hline(y=50, line_dash='dash', line_color='grey', opacity=0.5)
        fig.update_layout(yaxis_title='Share (%)', yaxis_range=[0, 100],
                          hovermode='x unified', height=400, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        c1.metric('Renewable Share 2013', f"{(core[core.index.year==2013][RENEWABLE].sum(axis=1)/core[core.index.year==2013]['Total']*100).mean():.1f}%")
        c2.metric('Renewable Share 2025', f"{(core[core.index.year==2025][RENEWABLE].sum(axis=1)/core[core.index.year==2025]['Total']*100).mean():.1f}%")

    with tab3:
        heatmap_df = pd.DataFrame({
            'year': core.index.year,
            'month': core.index.month,
            'value': core['Total'].values
        }).pivot(index='year', columns='month', values='value')
        heatmap_df.columns = ['Jan','Feb','Mar','Apr','May','Jun',
                               'Jul','Aug','Sep','Oct','Nov','Dec']

        fig = px.imshow(heatmap_df, color_continuous_scale='YlOrRd',
                        labels=dict(color='GWh'),
                        text_auto='.0f', aspect='auto')
        fig.update_layout(title='Total Generation — Year vs Month (GWh)',
                          height=500, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        decomp_source = st.selectbox('Select source for decomposition',
                                     ['Total'] + SOURCE_COLS)
        series_d = core[decomp_source]
        decomp   = seasonal_decompose(series_d, model='additive', period=12)

        fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                            subplot_titles=['Observed', 'Trend', 'Seasonal', 'Residual'],
                            vertical_spacing=0.07)
        for i, (name, data, color) in enumerate([
            ('Observed', decomp.observed, 'steelblue'),
            ('Trend',    decomp.trend,    'navy'),
            ('Seasonal', decomp.seasonal, 'green'),
            ('Residual', decomp.resid,    'orange')
        ], start=1):
            fig.add_trace(go.Scatter(x=core.index, y=data,
                                     name=name, line=dict(color=color, width=1.2)),
                          row=i, col=1)
        fig.update_layout(height=600, showlegend=False,
                          margin=dict(t=40, b=20), hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        corr = core[SOURCE_COLS].corr().round(2)
        fig  = px.imshow(corr, color_continuous_scale='RdYlGn',
                         zmin=-1, zmax=1, text_auto=True, aspect='auto')
        fig.update_layout(title='Correlation Matrix — Electricity Sources',
                          height=550, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('**Notable correlations (|r| > 0.5):**')
        rows = []
        for i in range(len(SOURCE_COLS)):
            for j in range(i+1, len(SOURCE_COLS)):
                v = corr.values[i, j]
                if abs(v) > 0.5:
                    rows.append({
                        'Source A': SOURCE_COLS[i],
                        'Source B': SOURCE_COLS[j],
                        'Correlation': v,
                        'Relationship': 'Move together' if v > 0 else 'Substitute'
                    })
        st.dataframe(pd.DataFrame(rows).sort_values('Correlation', key=abs, ascending=False),
                     use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# SARIMA
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'SARIMA':
    st.title('📉 SARIMA Forecast')
    st.markdown('Forecasting **Total generation** using SARIMAX(1,1,1)(1,1,1,12)')
    st.markdown('---')

    forecast_months = st.slider('Forecast horizon (months)', 6, 24, 12)

    with st.spinner('Fitting SARIMA model...'):
        series = core['Total'].copy()
        train  = series.iloc[:-24]
        test   = series.iloc[-24:]

        sarima_fit = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12),
                             enforce_stationarity=False,
                             enforce_invertibility=False).fit(disp=False)
        sarima_pred = sarima_fit.predict(start=test.index[0], end=test.index[-1])

        mae  = mean_absolute_error(test, sarima_pred)
        rmse = np.sqrt(mean_squared_error(test, sarima_pred))
        mape = (np.abs((test.values - sarima_pred.values) / test.values) * 100).mean()

        sarima_full = SARIMAX(series, order=(1,1,1), seasonal_order=(1,1,1,12),
                              enforce_stationarity=False,
                              enforce_invertibility=False).fit(disp=False)
        fc_result  = sarima_full.get_forecast(steps=forecast_months)
        fc_mean    = fc_result.predicted_mean
        fc_ci      = fc_result.conf_int(alpha=0.2)
        fc_index   = pd.date_range(start=series.index[-1], periods=forecast_months+1, freq='ME')[1:]

    c1, c2, c3 = st.columns(3)
    c1.metric('MAE',  f'{mae:,.0f} GWh')
    c2.metric('RMSE', f'{rmse:,.0f} GWh')
    c3.metric('MAPE', f'{mape:.1f}%')

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series,
                             name='Actual', line=dict(color='steelblue', width=1.2), opacity=0.6))
    fig.add_trace(go.Scatter(x=test.index, y=sarima_pred,
                             name='Test fit', line=dict(color='orange', width=1.5, dash='dash')))
    fig.add_trace(go.Scatter(x=fc_index, y=fc_mean,
                             name='Forecast', line=dict(color='red', width=2)))
    fig.add_trace(go.Scatter(
        x=list(fc_index) + list(fc_index[::-1]),
        y=list(fc_ci.iloc[:, 1]) + list(fc_ci.iloc[:, 0][::-1]),
        fill='toself', fillcolor='rgba(255,0,0,0.1)',
        line=dict(color='rgba(255,255,255,0)'), name='80% CI'
    ))
    fig.add_vline(x=series.index[-1], line_dash='dot', line_color='grey')
    fig.update_layout(yaxis_title='GWh', hovermode='x unified',
                      height=420, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('**Forecast table:**')
    fc_table = pd.DataFrame({
        'Forecast (GWh)': fc_mean.round(0),
        'Lower 80% CI':   fc_ci.iloc[:, 0].round(0),
        'Upper 80% CI':   fc_ci.iloc[:, 1].round(0)
    })
    fc_table.index = fc_index.strftime('%b %Y')
    st.dataframe(fc_table, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PROPHET
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'Prophet':
    st.title('🔮 Prophet Forecast')
    st.markdown('Per-source forecast with yearly seasonality + `is_summer` regressor')
    st.markdown('---')

    source   = st.selectbox('Select source', SOURCE_COLS, index=0)
    fc_months = st.slider('Forecast horizon (months)', 6, 24, 12)

    with st.spinner(f'Fitting Prophet for {source}...'):
        prophet_df = core[[source]].reset_index()
        prophet_df.columns = ['ds', 'y']
        prophet_df['is_summer'] = prophet_df['ds'].dt.month.isin([4,5,6,7,8,9]).astype(int)

        p_train = prophet_df.iloc[:-24]
        p_test  = prophet_df.iloc[-24:]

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
    fig.add_trace(go.Scatter(x=prophet_df['ds'], y=prophet_df['y'],
                             name='Actual', line=dict(color='steelblue', width=1.2), opacity=0.6))
    fig.add_trace(go.Scatter(x=p_test['ds'], y=test_preds,
                             name='Test fit', line=dict(color='orange', width=1.5, dash='dash')))
    fig.add_trace(go.Scatter(x=future_preds['ds'], y=future_preds['yhat'],
                             name='Forecast', line=dict(color='green', width=2)))
    fig.add_trace(go.Scatter(
        x=list(future_preds['ds']) + list(future_preds['ds'][::-1]),
        y=list(future_preds['yhat_upper']) + list(future_preds['yhat_lower'][::-1]),
        fill='toself', fillcolor='rgba(0,200,0,0.1)',
        line=dict(color='rgba(255,255,255,0)'), name='Uncertainty'
    ))
    fig.add_vline(x=prophet_df['ds'].max(), line_dash='dot', line_color='grey')
    fig.update_layout(title=f'Prophet — {source}', yaxis_title='GWh',
                      hovermode='x unified', height=420, margin=dict(t=40, b=20))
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
    st.title('🌲 XGBoost Prediction')
    st.markdown('Per-source prediction using lag, rolling, calendar, and share features')
    st.markdown('---')

    source = st.selectbox('Select source', SOURCE_COLS, index=0)

    CALENDAR   = ['year', 'month_sin', 'month_cos', 'is_summer']
    TOTAL_LAGS = ['Total_lag1', 'Total_lag3', 'Total_lag6', 'Total_lag12']
    GROUPS     = ['Renewable_GWh', 'Thermal_GWh']

    with st.spinner(f'Fitting XGBoost for {source}...'):
        src_features = (
            [f'{source}_lag1', f'{source}_lag3', f'{source}_lag6', f'{source}_lag12',
             f'{source}_roll3', f'{source}_roll12', f'{source}_yoy', f'{source}_share']
            + CALENDAR + TOTAL_LAGS + GROUPS
        )
        src_features = [f for f in src_features if f in feat.columns]

        X = feat[src_features]
        y = feat[source]

        X_train, X_test = X.iloc[:-24], X.iloc[-24:]
        y_train, y_test = y.iloc[:-24], y.iloc[-24:]

        model = XGBRegressor(n_estimators=200, learning_rate=0.05,
                             max_depth=4, random_state=42, verbosity=0)
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0, None)

        mae_x  = mean_absolute_error(y_test, preds)
        rmse_x = np.sqrt(mean_squared_error(y_test, preds))
        mape_x = (np.abs((y_test.values - preds) / (y_test.values + 1)) * 100).mean()

    c1, c2, c3 = st.columns(3)
    c1.metric('MAE',  f'{mae_x:,.0f} GWh')
    c2.metric('RMSE', f'{rmse_x:,.0f} GWh')
    c3.metric('MAPE', f'{mape_x:.1f}%')

    # Actual vs Predicted
    context = core[source].iloc[-24-12:-24]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=context.index, y=context.values,
                             name='Train (last 12M)', line=dict(color='steelblue', width=1.2, dash='dot'), opacity=0.5))
    fig.add_trace(go.Scatter(x=y_test.index, y=y_test.values,
                             name='Actual', line=dict(color='steelblue', width=1.8)))
    fig.add_trace(go.Scatter(x=y_test.index, y=preds,
                             name='Predicted', line=dict(color='orange', width=1.8, dash='dash')))
    fig.update_layout(title=f'XGBoost — {source} (24-month test)', yaxis_title='GWh',
                      hovermode='x unified', height=380, margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    importance = pd.Series(model.feature_importances_, index=src_features).sort_values(ascending=True).tail(15)
    fig2 = go.Figure(go.Bar(x=importance.values, y=importance.index,
                            orientation='h', marker_color='steelblue'))
    fig2.update_layout(title=f'Feature Importance — {source}',
                       xaxis_title='Importance Score', height=420, margin=dict(t=40, b=20))
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'Model Comparison':
    st.title('📊 Model Comparison')
    st.markdown('Compare SARIMA, Prophet, and XGBoost across all sources')
    st.markdown('---')

    st.info('Running all models — this may take a minute...')

    @st.cache_data
    def run_all_models():
        results = {}
        series  = core['Total'].copy()
        train, test = series.iloc[:-24], series.iloc[-24:]

        # SARIMA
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

        prophet_res = {}
        xgb_res     = {}

        for source in SOURCE_COLS:
            # Prophet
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

            # XGBoost
            feats = ([f'{source}_lag1',f'{source}_lag3',f'{source}_lag6',f'{source}_lag12',
                      f'{source}_roll3',f'{source}_roll12',f'{source}_yoy',f'{source}_share']
                     + CALENDAR + TOTAL_LAGS + GROUPS)
            feats = [f for f in feats if f in feat.columns]
            X, y  = feat[feats], feat[source]
            Xtr, Xte, ytr, yte = X.iloc[:-24], X.iloc[-24:], y.iloc[:-24], y.iloc[-24:]
            m = XGBRegressor(n_estimators=200, learning_rate=0.05,
                             max_depth=4, random_state=42, verbosity=0)
            m.fit(Xtr, ytr)
            p = np.clip(m.predict(Xte), 0, None)
            xgb_res[source] = {
                'mae':  mean_absolute_error(yte, p),
                'rmse': np.sqrt(mean_squared_error(yte, p)),
                'mape': (np.abs((yte.values - p) / (yte.values + 1)) * 100).mean()
            }

        results['Prophet'] = prophet_res
        results['XGBoost'] = xgb_res
        return results

    all_results = run_all_models()

    # Build comparison dataframe
    rows = []
    for src in SOURCE_COLS:
        rows.append({
            'Source' : src,
            'Prophet MAE':  all_results['Prophet'][src]['mae'],
            'Prophet MAPE': all_results['Prophet'][src]['mape'],
            'XGBoost MAE':  all_results['XGBoost'][src]['mae'],
            'XGBoost MAPE': all_results['XGBoost'][src]['mape'],
        })
    comp_df = pd.DataFrame(rows).set_index('Source')

    metric = st.radio('Compare by', ['MAPE (%)', 'MAE (GWh)'], horizontal=True)

    if metric == 'MAPE (%)':
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Prophet', x=comp_df.index,
                             y=comp_df['Prophet MAPE'], marker_color='#ff7f0e'))
        fig.add_trace(go.Bar(name='XGBoost', x=comp_df.index,
                             y=comp_df['XGBoost MAPE'], marker_color='#1f77b4'))
        fig.update_layout(barmode='group', yaxis_title='MAPE (%)',
                          title='Prophet vs XGBoost — MAPE by Source',
                          height=400, margin=dict(t=40, b=20))
    else:
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Prophet', x=comp_df.index,
                             y=comp_df['Prophet MAE'], marker_color='#ff7f0e'))
        fig.add_trace(go.Bar(name='XGBoost', x=comp_df.index,
                             y=comp_df['XGBoost MAE'], marker_color='#1f77b4'))
        fig.update_layout(barmode='group', yaxis_title='MAE (GWh)',
                          title='Prophet vs XGBoost — MAE by Source',
                          height=400, margin=dict(t=40, b=20))

    st.plotly_chart(fig, use_container_width=True)

    # SARIMA
    sarima_m = all_results['SARIMA']['Total']
    st.markdown('**SARIMA — Total Generation:**')
    c1, c2, c3 = st.columns(3)
    c1.metric('MAE',  f"{sarima_m['mae']:,.0f} GWh")
    c2.metric('RMSE', f"{sarima_m['rmse']:,.0f} GWh")
    c3.metric('MAPE', f"{sarima_m['mape']:.1f}%")

    st.markdown('---')
    st.markdown('**Full results table:**')
    display_df = comp_df.copy()
    display_df['Prophet MAE']  = display_df['Prophet MAE'].round(0)
    display_df['Prophet MAPE'] = display_df['Prophet MAPE'].round(1)
    display_df['XGBoost MAE']  = display_df['XGBoost MAE'].round(0)
    display_df['XGBoost MAPE'] = display_df['XGBoost MAPE'].round(1)
    st.dataframe(display_df, use_container_width=True)

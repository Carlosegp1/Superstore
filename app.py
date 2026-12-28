import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(
    page_title="Superstore ERP & SCM - Pronóstico ML",
    page_icon="📦",
    layout="wide"
)

@st.cache_resource(show_spinner="Entrenando modelos y preparando tablero...")
def cargar_y_entrenar():
    df = pd.read_csv('train.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='mixed', dayfirst=True)
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='mixed', dayfirst=True)
    df = df.drop_duplicates()

    df['Processing Time'] = (df['Ship Date'] - df['Order Date']).dt.days
    df['Order Month'] = df['Order Date'].dt.month
    df['Order Year'] = df['Order Date'].dt.year
    df['Order DayOfWeek'] = df['Order Date'].dt.dayofweek
    df['Is_Weekend'] = (df['Order DayOfWeek'] >= 5).astype(int)

    features = [
        'Ship Mode', 'Segment', 'Region', 'State',
        'Category', 'Sub-Category', 'Processing Time',
        'Order Month', 'Order Year', 'Order DayOfWeek', 'Is_Weekend'
    ]
    target = 'Sales'

    X = df[features].copy()
    y = df[target].copy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    num_cols = ['Processing Time', 'Order Month', 'Order Year', 'Order DayOfWeek', 'Is_Weekend']
    cat_cols = ['Ship Mode', 'Segment', 'Region', 'State', 'Category', 'Sub-Category']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols)
        ]
    )

    modelos_def = {
        '1. Regresión Ridge (Lineal)': Ridge(alpha=10.0, random_state=42),
        '2. Gradient Boosting Regressor (Ensamble)': GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, random_state=42
        ),
        '3. Red Neuronal MLP (Deep Learning)': MLPRegressor(
            hidden_layer_sizes=(128, 64, 32), activation='relu', solver='adam',
            alpha=0.01, max_iter=300, early_stopping=True, validation_fraction=0.15, random_state=42
        )
    }

    resultados = []
    pipelines_entrenados = {}
    for nombre, modelo in modelos_def.items():
        pipe = Pipeline([('preprocessor', preprocessor), ('regressor', modelo)])
        pipe.fit(X_train, y_train)
        y_pred = np.maximum(0, pipe.predict(X_test))
        resultados.append({
            'Modelo': nombre,
            'RMSE (USD)': round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2),
            'MAE (USD)': round(float(mean_absolute_error(y_test, y_pred)), 2),
            'R2 (%)': round(float(r2_score(y_test, y_pred) * 100), 2)
        })
        pipelines_entrenados[nombre] = pipe

    return {
        'modelos': pipelines_entrenados,
        'metricas': pd.DataFrame(resultados),
        'categorias': sorted(df['Category'].unique().tolist()),
        'subcategorias_por_cat': df.groupby('Category')['Sub-Category'].unique().apply(list).to_dict(),
        'regiones': sorted(df['Region'].unique().tolist()),
        'estados_por_region': df.groupby('Region')['State'].unique().apply(list).to_dict(),
        'ship_modes': sorted(df['Ship Mode'].unique().tolist()),
        'segmentos': sorted(df['Segment'].unique().tolist()),
        'datos_eda': df[['Order Date', 'Order Year', 'Order Month', 'Region', 'State', 'Category', 'Sub-Category', 'Ship Mode', 'Processing Time', 'Sales']]
    }

data = cargar_y_entrenar()
df_eda = data['datos_eda']
df_metricas = data['metricas']
modelos = data['modelos']

st.title("📦 Pronóstico de Demanda Empresarial (Retail Superstore)")
st.markdown("*CUN | Especialización en Inteligencia Artificial — Proyecto Integrador ACA N° 1*")
st.caption("Integrantes: Diana Paola Salazar · Cesar Alberto Ochoa · Jeison Andres Coronado · Carlos Eduardo Gomez · Deimer Perez")

tab1, tab2, tab3 = st.tabs([
    "📊 1. Exploración ERP & Ventas (EDA)",
    "⚖️ 2. Comparativa de los 3 Modelos",
    "🔮 3. Simulador Predictivo en Tiempo Real"
])

with tab1:
    st.subheader("Panorama Histórico de Ventas (2015–2018)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros Procesados", f"{len(df_eda):,}")
    c2.metric("Ventas Totales", f"${df_eda['Sales'].sum():,.2f}")
    c3.metric("Ticket Promedio", f"${df_eda['Sales'].mean():,.2f}")
    c4.metric("Tiempo Envío Promedio", f"{df_eda['Processing Time'].mean():.2f} días")

    col_a, col_b = st.columns(2)
    with col_a:
        ventas_cat = df_eda.groupby('Category', as_index=False)['Sales'].sum()
        fig_cat = px.bar(ventas_cat, x='Category', y='Sales', color='Category', title="Ventas Totales por Categoría", text_auto='.2s')
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_b:
        ventas_reg = df_eda.groupby('Region', as_index=False)['Sales'].sum()
        fig_reg = px.pie(ventas_reg, names='Region', values='Sales', title="Distribución de Ventas por Región", hole=0.4)
        st.plotly_chart(fig_reg, use_container_width=True)

    ventas_tiempo = df_eda.groupby(['Order Year', 'Order Month'], as_index=False)['Sales'].sum()
    ventas_tiempo['Periodo'] = ventas_tiempo['Order Year'].astype(str) + '-' + ventas_tiempo['Order Month'].astype(str).str.zfill(2)
    fig_line = px.line(ventas_tiempo, x='Periodo', y='Sales', markers=True, title="Evolución Mensual de Ventas (Estacionalidad Q4)")
    st.plotly_chart(fig_line, use_container_width=True)

with tab2:
    st.subheader("Evaluación Cuantitativa: Algoritmos Clásicos vs. Red Neuronal")
    st.dataframe(df_metricas, use_container_width=True, hide_index=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig_err = go.Figure(data=[
            go.Bar(name='RMSE (USD)', x=df_metricas['Modelo'], y=df_metricas['RMSE (USD)']),
            go.Bar(name='MAE (USD)', x=df_metricas['Modelo'], y=df_metricas['MAE (USD)'])
        ])
        fig_err.update_layout(barmode='group', title="Comparación de Errores (Menor es mejor)")
        st.plotly_chart(fig_err, use_container_width=True)

    with col_m2:
        fig_r2 = px.bar(df_metricas, x='Modelo', y='R2 (%)', color='Modelo', title="Varianza Explicada R² (%) (Mayor es mejor)", text='R2 (%)')
        st.plotly_chart(fig_r2, use_container_width=True)

    st.info(
        "*Hallazgo Técnico y Auditoría:* La *Red Neuronal MLP* logra el menor error absoluto medio (*MAE ≈ $237.61*) "
        "y la *Regresión Ridge* el menor *RMSE (≈ $743.01)* y mayor *R² (≈ 17.41%)*. La auditoría por región revela que "
        "*South* (región con menor cobertura: 16.31% de órdenes) presenta el mayor error medio ($328.86), evidenciando un sesgo de subrepresentación."
    )

with tab3:
    st.subheader("Simulador de Orden Comercial y Pronóstico Comparativo")
    with st.form("form_prediccion"):
        col1, col2, col3 = st.columns(3)
        with col1:
            categoria = st.selectbox("Categoría de Producto", data['categorias'])
            subcategoria = st.selectbox("Subcategoría", data['subcategorias_por_cat'][categoria])
            segmento = st.selectbox("Segmento de Cliente", data['segmentos'])
        with col2:
            region = st.selectbox("Región", data['regiones'])
            estado = st.selectbox("Estado", sorted(data['estados_por_region'][region]))
            ship_mode = st.selectbox("Modo de Envío", data['ship_modes'])
        with col3:
            proc_time = st.slider("Tiempo de Procesamiento / Envío (días)", 0, 10, 4)
            mes = st.slider("Mes de la Orden", 1, 12, 11)
            anio = st.selectbox("Año de Proyección", [2018, 2019, 2020])
            dia_semana = st.selectbox(
                "Día de la Semana",
                options=[0, 1, 2, 3, 4, 5, 6],
                format_func=lambda x: ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][x]
            )

        submit = st.form_submit_button("Calcular Pronóstico con los 3 Modelos", use_container_width=True)

    if submit:
        entrada = pd.DataFrame([{
            'Ship Mode': ship_mode,
            'Segment': segmento,
            'Region': region,
            'State': estado,
            'Category': categoria,
            'Sub-Category': subcategoria,
            'Processing Time': proc_time,
            'Order Month': mes,
            'Order Year': anio,
            'Order DayOfWeek': dia_semana,
            'Is_Weekend': 1 if dia_semana >= 5 else 0
        }])

        st.markdown("### Resultados Estimados de Venta por Línea de Orden")
        cols_res = st.columns(3)
        for idx, (nombre, modelo) in enumerate(modelos.items()):
            pred = max(0.0, float(modelo.predict(entrada)[0]))
            cols_res[idx].metric(label=nombre, value=f"${pred:,.2f} USD")
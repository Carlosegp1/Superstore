import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Superstore ERP & SCM - Pronóstico ML",
    page_icon="📦",
    layout="wide"
)

@st.cache_resource
def cargar_artefactos():
    return joblib.load('modelo_superstore.joblib')

data = cargar_artefactos()
df_eda = data['datos_eda']
df_metricas = data['metricas']
modelos = data['modelos']

st.title("📦 Pronóstico de Demanda Empresarial (Retail Superstore)")
st.markdown("**CUN | Especialización en Inteligencia Artificial — Proyecto Integrador ACA N° 1**")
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
        fig_cat = px.bar(
            ventas_cat, x='Category', y='Sales', color='Category',
            title="Ventas Totales por Categoría", text_auto='.2s'
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_b:
        ventas_reg = df_eda.groupby('Region', as_index=False)['Sales'].sum()
        fig_reg = px.pie(
            ventas_reg, names='Region', values='Sales',
            title="Distribución de Ventas por Región", hole=0.4
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    ventas_tiempo = df_eda.groupby(['Order Year', 'Order Month'], as_index=False)['Sales'].sum()
    ventas_tiempo['Periodo'] = ventas_tiempo['Order Year'].astype(str) + '-' + ventas_tiempo['Order Month'].astype(str).str.zfill(2)
    fig_line = px.line(
        ventas_tiempo, x='Periodo', y='Sales', markers=True,
        title="Evolución Mensual de Ventas (Estacionalidad Q4)"
    )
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
        fig_r2 = px.bar(
            df_metricas, x='Modelo', y='R2 (%)', color='Modelo',
            title="Varianza Explicada R² (%) (Mayor es mejor)", text='R2 (%)'
        )
        st.plotly_chart(fig_r2, use_container_width=True)

    st.info(
        "**Hallazgo Técnico y Auditoría:** La **Red Neuronal MLP** logra el menor error absoluto medio (**MAE = $237.61**) "
        "y la **Regresión Ridge** el menor **RMSE ($743.01)** y mayor **R² (17.41%)**. La auditoría por región revela que "
        "**South** (región con menor cobertura: 16.31% de órdenes) presenta el mayor error medio ($328.86), evidenciando un sesgo de subrepresentación."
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

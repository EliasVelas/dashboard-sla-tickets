import streamlit as st
import pandas as pd
import plotly.express as px

# Configuración general de la página web
st.set_page_config(
    page_title="Dashboard SLA & Predicción ML",
    page_icon="📊",
    layout="wide"
)

# ID de tu Google Sheets
SHEET_ID = "1yMJ14d6wKHfRqaAs82GgvIrJfZZvD6rTgg3OyUIExNI"

@st.cache_data(ttl=60)
def cargar_datos():
    url_base = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet="
    fact = pd.read_csv(url_base + "Fact_Tickets")
    dim_cal = pd.read_csv(url_base + "Dim_Calendario")
    dim_cat = pd.read_csv(url_base + "Dim_Categoria")
    dim_srv = pd.read_csv(url_base + "Dim_Servicio")
    dim_pri = pd.read_csv(url_base + "Dim_Prioridad")
    dim_res = pd.read_csv(url_base + "Dim_Responsable")
    dim_can = pd.read_csv(url_base + "Dim_Canal")
    pred = pd.read_csv(url_base + "Predicciones_ML")

    # Unir el Modelo Estrella (Fact + 6 Dimensiones)
    df = (
        fact
        .merge(dim_cal[['Fecha_Key', 'Mes_Num', 'Mes_Nombre', 'Trimestre']], on='Fecha_Key', how='left')
        .merge(dim_cat[['ID_Categoria', 'Categoria', 'Area_Soporte']], on='ID_Categoria', how='left')
        .merge(dim_srv[['ID_Servicio', 'Servicio']], on='ID_Servicio', how='left')
        .merge(dim_pri[['ID_Prioridad', 'Prioridad', 'Orden_Prioridad']], on='ID_Prioridad', how='left')
        .merge(dim_res[['ID_Responsable', 'Responsable', 'Turno']], on='ID_Responsable', how='left')
        .merge(dim_can[['ID_Canal', 'Canal']], on='ID_Canal', how='left')
    )

    # Convertir columnas numéricas (de coma decimal a punto flotante)
    for col in ['SLA_Horas', 'Horas_Respuesta', 'Horas_Resolucion', 'Satisfaccion']:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

    for col in ['SLA_Horas', 'Horas_Respuesta', 'Probabilidad_Incumplimiento']:
        pred[col] = pd.to_numeric(pred[col].astype(str).str.replace(',', '.'), errors='coerce')

    return df, pred

df, df_pred = cargar_datos()

# Título principal
st.title("📊 Sistema Inteligente de Gestión de Tickets y Predicción de SLA")
st.caption("Arquitectura Cloud (Google Sheets) + Modelo Estrella (7 Tablas) + Machine Learning (Python)")

# Barra lateral de filtros (Segmentadores)
st.sidebar.header("🔍 Filtros Interactivos")
trimestres = st.sidebar.multiselect("Trimestre:", sorted(df['Trimestre'].dropna().unique()), default=sorted(df['Trimestre'].dropna().unique()))
prioridades = st.sidebar.multiselect("Prioridad:", ['Crítica', 'Alta', 'Media', 'Baja'], default=['Crítica', 'Alta', 'Media', 'Baja'])
canales = st.sidebar.multiselect("Canal:", sorted(df['Canal'].dropna().unique()), default=sorted(df['Canal'].dropna().unique()))

df_filt = df[
    (df['Trimestre'].isin(trimestres)) &
    (df['Prioridad'].isin(prioridades)) &
    (df['Canal'].isin(canales))
]

# Pestañas del Dashboard (Equivalentes a las 3 páginas)
tab1, tab2, tab3 = st.tabs([
    "📈 1. Resumen Ejecutivo SLA",
    "👥 2. Desempeño Operativo",
    "🤖 3. Alertas Predictivas ML"
])

# ==============================================================================
# PESTAÑA 1: RESUMEN EJECUTIVO SLA
# ==============================================================================
with tab1:
    cerrados = df_filt[df_filt['Cumple_SLA'].isin(['Cumple', 'No cumple'])]
    cumplen = (cerrados['Cumple_SLA'] == 'Cumple').sum()
    pct_sla = (cumplen / len(cerrados) * 100) if len(cerrados) > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tickets", f"{len(df_filt):,}")
    c2.metric("% Cumplimiento SLA", f"{pct_sla:.1f}%")
    c3.metric("Tiempo Prom. Respuesta", f"{df_filt['Horas_Respuesta'].mean():.2f} h")
    c4.metric("Satisfacción Promedio", f"{df_filt['Satisfaccion'].mean():.2f} / 5.0")

    st.divider()
    col_izq, col_der = st.columns(2)

    with col_izq:
        st.subheader("Evolución Mensual de Tickets")
        mensual = df_filt.groupby(['Mes_Num', 'Mes_Nombre']).size().reset_index(name='Tickets').sort_values('Mes_Num')
        fig_mes = px.line(mensual, x='Mes_Nombre', y='Tickets', markers=True, template="plotly_white")
        st.plotly_chart(fig_mes, use_container_width=True)

    with col_der:
        st.subheader("% Cumplimiento SLA por Prioridad")
        sla_pri = cerrados.groupby('Prioridad').apply(lambda g: (g['Cumple_SLA'] == 'Cumple').mean() * 100).reset_index(name='Cumplimiento_Pct')
        fig_pri = px.bar(sla_pri, x='Prioridad', y='Cumplimiento_Pct', color='Prioridad', text_auto='.1f', template="plotly_white")
        st.plotly_chart(fig_pri, use_container_width=True)

    st.subheader("Volumen y Cumplimiento por Categoría")
    cat_resumen = cerrados.groupby('Categoria').agg(
        Total=('ID_Ticket', 'count'),
        Cumplimiento_Pct=('Cumple_SLA', lambda s: (s == 'Cumple').mean() * 100)
    ).reset_index().sort_values('Total', ascending=False)
    fig_cat = px.bar(cat_resumen, x='Categoria', y='Total', color='Cumplimiento_Pct',
                     color_continuous_scale='RdYlGn', text_auto=True, template="plotly_white")
    st.plotly_chart(fig_cat, use_container_width=True)

# ==============================================================================
# PESTAÑA 2: DESEMPEÑO OPERATIVO Y ANALISTAS
# ==============================================================================
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("% Cumplimiento SLA por Analista")
        resp_df = cerrados.groupby('Responsable').agg(
            Tickets=('ID_Ticket', 'count'),
            Cumplimiento_Pct=('Cumple_SLA', lambda s: (s == 'Cumple').mean() * 100),
            Horas_Res_Prom=('Horas_Resolucion', 'mean')
        ).reset_index().sort_values('Cumplimiento_Pct', ascending=True)
        fig_resp = px.bar(resp_df, x='Cumplimiento_Pct', y='Responsable', orientation='h',
                          text_auto='.1f', color='Cumplimiento_Pct', color_continuous_scale='Blues', template="plotly_white")
        st.plotly_chart(fig_resp, use_container_width=True)

    with col2:
        st.subheader("Tiempo Promedio de Resolución por Servicio (Horas)")
        srv_df = cerrados.groupby('Servicio')['Horas_Resolucion'].mean().reset_index().sort_values('Horas_Resolucion', ascending=False)
        fig_srv = px.bar(srv_df, x='Servicio', y='Horas_Resolucion', text_auto='.1f', template="plotly_white")
        st.plotly_chart(fig_srv, use_container_width=True)

    st.subheader("Matriz de Desempeño por Servicio y Canal")
    tabla_op = cerrados.groupby(['Servicio', 'Canal']).agg(
        Tickets=('ID_Ticket', 'count'),
        Tiempo_Resp_h=('Horas_Respuesta', 'mean'),
        Tiempo_Res_h=('Horas_Resolucion', 'mean'),
        Satisfaccion=('Satisfaccion', 'mean')
    ).round(2).reset_index()
    st.dataframe(tabla_op, use_container_width=True, hide_index=True)

# ==============================================================================
# PESTAÑA 3: PREDICCIÓN DE RIESGO SLA (MACHINE LEARNING)
# ==============================================================================
with tab3:
    st.subheader("Alertas Tempranas sobre Tickets Abiertos (Modelo: Regresión Logística)")
    alto = (df_pred['Riesgo_SLA'] == 'Alto').sum()
    medio = (df_pred['Riesgo_SLA'] == 'Medio').sum()
    bajo = (df_pred['Riesgo_SLA'] == 'Bajo').sum()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tickets Abiertos Analizados", len(df_pred))
    k2.metric("🔴 Riesgo Alto (≥65%)", alto)
    k3.metric("🟡 Riesgo Medio (40–64%)", medio)
    k4.metric("🟢 Riesgo Bajo (<40%)", bajo)

    st.divider()
    g1, g2 = st.columns(2)

    with g1:
        st.subheader("Distribución de Riesgo SLA")
        fig_donut = px.pie(df_pred, names='Riesgo_SLA', hole=0.45, color='Riesgo_SLA',
                           color_discrete_map={'Alto': '#EF4444', 'Medio': '#F59E0B', 'Bajo': '#10B981'})
        st.plotly_chart(fig_donut, use_container_width=True)

    with g2:
        st.subheader("Tickets en Riesgo Alto por Responsable")
        riesgo_resp = df_pred[df_pred['Riesgo_SLA'] == 'Alto'].groupby('Responsable').size().reset_index(name='Tickets_Riesgo_Alto')
        fig_r_resp = px.bar(riesgo_resp, x='Responsable', y='Tickets_Riesgo_Alto', text_auto=True,
                            color_discrete_sequence=['#EF4444'], template="plotly_white")
        st.plotly_chart(fig_r_resp, use_container_width=True)

    st.subheader("📋 Cola Priorizada de Acción Inmediata (Ordenada por Probabilidad de Incumplimiento)")
    filtro_riesgo = st.multiselect("Filtrar por Nivel de Riesgo:", ['Alto', 'Medio', 'Bajo'], default=['Alto', 'Medio'])
    st.dataframe(
        df_pred[df_pred['Riesgo_SLA'].isin(filtro_riesgo)],
        use_container_width=True,
        hide_index=True
    )
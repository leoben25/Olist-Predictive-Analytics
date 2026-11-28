import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from prediccion import predecir_pedidos

RUTA = Path(__file__).resolve().parent

# Configuración de la página
st.set_page_config(
    page_title="Olist Predictive Analytics",
    page_icon="📦",
    layout="wide"
)

# Encabezado
st.title("Olist Predictive Analytics")
st.subheader("Sistema de predicción de entregas tardías")

st.write(
    "Herramienta de apoyo a la gestión logística "
    "mediante Machine Learning."
)

st.divider()


# Cargar datos históricos
@st.cache_data
def cargar_datos():

    df = pd.read_pickle(
        RUTA / "datos/df_final_olist.pkl"
    )

    return df[df["particion"] == "prueba"]


demo = cargar_datos()

# Variables de entrada
excluidas = [
    "order_id",
    "fecha_compra",
    "atraso",
    "particion",
    "valor_pago",
    "volumen_total_cm3"
]

requeridas = [
    c for c in demo.columns
    if c not in excluidas
]

# Menú lateral
st.sidebar.title("Panel de control")

opcion = st.sidebar.radio(
    "Origen de los datos",
    [
        "Datos de demostración",
        "Cargar archivo CSV"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Modelo: Regresión logística optimizada\n\n"
    "Capacidad de seguimiento: 20 %"
)

# Selección de datos
if opcion == "Datos de demostración":

    datos = demo.copy()

    st.info(
        "Se utilizan los 32,150 pedidos históricos "
        "del conjunto de prueba."
    )

else:

    # Plantilla para nuevos pedidos
    plantilla = demo[
        ["order_id"] + requeridas
    ].head(10)

    st.download_button(
        "Descargar plantilla CSV",
        plantilla.to_csv(index=False),
        "plantilla_pedidos.csv",
        "text/csv"
    )

    archivo = st.file_uploader(
        "Cargar pedidos",
        type=["csv"]
    )

    if archivo is None:
        st.stop()

    try:
        datos = pd.read_csv(archivo)
    except Exception as error:
        st.error(f"Error al leer el archivo: {error}")
        st.stop()

    faltantes = [
        c for c in requeridas
        if c not in datos.columns
    ]

    if faltantes:
        st.error(
            "Faltan las siguientes columnas: "
            + ", ".join(faltantes)
        )
        st.stop()

    if datos.empty:
        st.error("El archivo no contiene pedidos.")
        st.stop()

    if datos[requeridas].isnull().any().any():
        st.error("Existen valores nulos en los pedidos.")
        st.stop()

    # Validar variables numéricas
    numericas = demo[requeridas].select_dtypes(
        include="number"
    ).columns

    for col in numericas:
        datos[col] = pd.to_numeric(
            datos[col], errors="coerce"
        )

        if not np.isfinite(datos[col]).all():
            st.error(f"Valores incorrectos en: {col}")
            st.stop()

    if "order_id" not in datos.columns:
        datos["order_id"] = [
            f"PED-{i+1:05d}"
            for i in range(len(datos))
        ]

    if datos["order_id"].duplicated().any():
        st.error("Existen identificadores duplicados.")
        st.stop()

    datos = datos[["order_id"] + requeridas]


# Ejecutar predicciones
@st.cache_data
def ejecutar_prediccion(datos):
    return predecir_pedidos(datos)


try:
    resultado = ejecutar_prediccion(datos)
except Exception as error:
    st.error(f"Error durante la predicción: {error}")
    st.stop()


# Indicadores
total = len(resultado)

alto = (resultado["nivel_riesgo"] == "Alto").sum()

medio = (resultado["nivel_riesgo"] == "Medio").sum()

bajo = (resultado["nivel_riesgo"] == "Bajo").sum()

prioritarios = resultado[
    "seguimiento_prioritario"
].sum()

st.header("Resumen de resultados")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Pedidos evaluados", f"{total:,}")
c2.metric("Riesgo alto", f"{alto:,}")
c3.metric("Riesgo medio", f"{medio:,}")
c4.metric("Seguimiento prioritario", f"{prioritarios:,}")

st.divider()


# Gráficos
st.header("Análisis de riesgo")

col1, col2 = st.columns(2)

with col1:

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.pie(
        [alto, medio, bajo],
        labels=["Alto", "Medio", "Bajo"],
        colors=["#dc3545", "#ffc107", "#28a745"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Distribución de niveles de riesgo")

    st.pyplot(fig)
    plt.close(fig)

with col2:

    fig, ax = plt.subplots(figsize=(5, 4))

    barras = ax.bar(
        ["Prioritarios", "Habituales"],
        [prioritarios, total - prioritarios],
        color=["#dc3545", "#3776ab"]
    )

    ax.bar_label(barras, padding=3)
    ax.set_title("Prioridad de seguimiento")
    ax.set_ylabel("Cantidad de pedidos")
    ax.set_ylim(0, max(total - prioritarios,
                       prioritarios) * 1.15)

    st.pyplot(fig)
    plt.close(fig)


# Filtros
st.divider()
st.header("Detalle de pedidos")

f1, f2 = st.columns(2)

with f1:

    filtro_riesgo = st.selectbox(
        "Nivel de riesgo",
        ["Todos", "Alto", "Medio", "Bajo"]
    )

with f2:

    filtro_prioridad = st.checkbox(
        "Mostrar solo pedidos prioritarios"
    )

filtrado = resultado.copy()

if filtro_riesgo != "Todos":

    filtrado = filtrado[
        filtrado["nivel_riesgo"] == filtro_riesgo
    ]

if filtro_prioridad:

    filtrado = filtrado[
        filtrado["seguimiento_prioritario"] == 1
    ]


# Tabla de resultados
tabla = filtrado[[
    "order_id",
    "estado_vendedor",
    "estado_cliente",
    "distancia_km",
    "plazo_estimado_dias",
    "riesgo_atraso",
    "nivel_riesgo",
    "seguimiento_prioritario"
]].copy()

tabla["riesgo_atraso"] = tabla[
    "riesgo_atraso"
].round(4)

tabla["seguimiento_prioritario"] = tabla[
    "seguimiento_prioritario"
].map({
    1: "Sí",
    0: "No"
})

tabla.columns = [
    "Pedido",
    "Origen",
    "Destino",
    "Distancia (km)",
    "Plazo estimado (días)",
    "Puntaje de riesgo",
    "Nivel de riesgo",
    "Prioritario"
]

st.write(f"Pedidos encontrados: {len(tabla):,}")

st.dataframe(
    tabla,
    use_container_width=True,
    hide_index=True
)


# Descargar resultados
st.download_button(
    label="Descargar resultados",
    data=tabla.to_csv(index=False).encode("utf-8-sig"),
    file_name="predicciones_olist.csv",
    mime="text/csv"
)


# Recomendaciones de negocio
st.divider()
st.header("Acciones recomendadas")

st.markdown("""
- **Riesgo alto:** reforzar el seguimiento del pedido.
- **Riesgo medio:** realizar seguimiento preventivo.
- **Riesgo bajo:** mantener el seguimiento habitual.
""")

st.caption(
    "El puntaje de riesgo permite ordenar los pedidos. "
    "No representa una probabilidad calibrada de atraso. "
    "Los niveles son relativos al lote evaluado."
)

st.divider()

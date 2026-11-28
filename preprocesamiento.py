import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Ruta del proyecto
RUTA = Path(__file__).resolve().parent

# Cargar las reglas del preprocesamiento
prep = joblib.load(
    RUTA / "modelos/preprocesamiento_olist.joblib"
)


def transformar_pedidos(datos):

    datos = datos.copy()

    # 1. Eliminar variables redundantes
    datos = datos.drop(
        columns=prep["redundantes"],
        errors="ignore"
    )

    # 2. Agrupar categorías poco frecuentes
    frecuentes = prep["frecuentes"]
    region = prep["region"]

    datos["categoria"] = datos["categoria"].where(
        datos["categoria"].isin(frecuentes["categoria"]),
        "otras_categorias"
    )

    # Agrupar estados por región
    for col in ["estado_cliente", "estado_vendedor"]:

        es_rara = ~datos[col].isin(frecuentes[col])

        datos.loc[es_rara, col] = (
            "otros_" +
            datos.loc[es_rara, col]
            .map(region)
            .fillna("sin_region")
        )

    # 3. Corregir cuotas iguales a cero
    datos.loc[datos["cuotas"] == 0, "cuotas"] = 1

    # 4. Recortar valores extremos
    limites = prep["limites_p99"]
    continuas = limites.index.tolist()

    datos[continuas] = datos[continuas].clip(
        upper=limites,
        axis=1
    )

    # 5. Transformación logarítmica
    for col in prep["variables_log"]:
        datos[col] = np.log1p(datos[col])

    # 6. Transformación de variables cíclicas
    for col, periodo in prep["ciclicas"].items():

        datos[col + "_sin"] = np.sin(
            2 * np.pi * datos[col] / periodo
        )

        datos[col + "_cos"] = np.cos(
            2 * np.pi * datos[col] / periodo
        )

    datos = datos.drop(
        columns=list(prep["ciclicas"])
    )

    # 7. Estandarización y One-Hot Encoding
    matriz = prep["preprocesador"].transform(datos)

    resultado = pd.DataFrame(
        matriz,
        columns=prep["columnas_modelo"],
        index=datos.index
    )

    return resultado

    # Prueba del preprocesamiento
if __name__ == "__main__":

    df = pd.read_pickle(
        RUTA / "datos/df_final_olist.pkl"
    )

    df_test = pd.read_pickle(
        RUTA / "datos/test_transformado.pkl"
    )

    # Seleccionar los pedidos de prueba
    pedidos = df[df["particion"] == "prueba"]

    # Transformar los pedidos
    resultado = transformar_pedidos(pedidos)

    # Matriz original generada en Colab
    original = df_test[prep["columnas_modelo"]]

    # Comparar ambas matrices
    coinciden = (
        resultado.index.equals(original.index)
        and np.allclose(resultado, original)
    )

    print("Preprocesamiento realizado correctamente")
    print("Pedidos procesados:", len(resultado))
    print("Columnas generadas:", resultado.shape[1])
    print("Valores nulos:", resultado.isnull().sum().sum())
    print("Coincide con Google Colab:", coinciden)

    print("\nPrimeros cinco pedidos:")
    print(resultado.head())
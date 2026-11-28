import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from preprocesamiento import transformar_pedidos

RUTA = Path(__file__).resolve().parent

# Cargar el modelo final
artefacto = joblib.load(
    RUTA / "modelos/modelo_final_olist.joblib"
)

modelo = artefacto["modelo"]
columnas = artefacto["columnas"]
capacidad = artefacto["capacidad"]
niveles = artefacto["niveles"]


def predecir_pedidos(datos):

    # Transformar los pedidos
    X = transformar_pedidos(datos)

    # Seleccionar las 71 columnas del modelo
    X = X[columnas]

    # Calcular el riesgo de atraso
    probabilidades = modelo.predict_proba(X)[:, 1]

    resultado = datos.copy()
    resultado["riesgo_atraso"] = probabilidades

    # Clasificar los pedidos por nivel de riesgo
    posicion = resultado["riesgo_atraso"].rank(
        pct=True, method="first"
    )

    resultado["nivel_riesgo"] = np.select(
        [
            posicion > niveles["Alto"],
            posicion > niveles["Medio"]
        ],
        ["Alto", "Medio"],
        default="Bajo"
    )

    # Seleccionar el 20 % de mayor riesgo
    cantidad = int(len(resultado) * capacidad)

    orden = np.argsort(-probabilidades, kind="stable")

    prioridad = np.zeros(len(resultado), dtype=int)
    prioridad[orden[:cantidad]] = 1

    resultado["seguimiento_prioritario"] = prioridad

    # Ordenar los pedidos de mayor a menor riesgo
    resultado = resultado.sort_values(
        "riesgo_atraso",
        ascending=False,
        kind="stable"
    )

    return resultado
    
    # Prueba del modelo predictivo
if __name__ == "__main__":

    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score
    )

    df = pd.read_pickle(
        RUTA / "datos/df_final_olist.pkl"
    )

    df_test = pd.read_pickle(
        RUTA / "datos/test_transformado.pkl"
    )

    pedidos = df[df["particion"] == "prueba"]

    resultado = predecir_pedidos(pedidos)

    # Verificar las predicciones con la matriz de Colab
    prob_original = modelo.predict_proba(
        df_test[columnas]
    )[:, 1]

    prob_local = resultado.loc[
        df_test.index, "riesgo_atraso"
    ].values

    coinciden = np.allclose(prob_original, prob_local)

    print("Predicción realizada correctamente")
    print("Pedidos evaluados:", len(resultado))
    print("Predicciones coinciden con Colab:", coinciden)

    print("\nDistribución por nivel de riesgo:")
    print(resultado["nivel_riesgo"].value_counts())

    # Pedidos seleccionados para seguimiento
    prioritarios = resultado[
        resultado["seguimiento_prioritario"] == 1
    ]

    print("\nPedidos prioritarios:", len(prioritarios))

    # Métricas sobre los datos de prueba
    print("\nMétricas del modelo:")
    print("AUC-PR:", round(average_precision_score(
        resultado["atraso"],
        resultado["riesgo_atraso"]
    ), 4))

    print("ROC-AUC:", round(roc_auc_score(
        resultado["atraso"],
        resultado["riesgo_atraso"]
    ), 4))

    print("Recall top 20 %:", round(
        prioritarios["atraso"].sum()
        / resultado["atraso"].sum() * 100, 2
    ), "%")

    print("Precisión top 20 %:", round(
        prioritarios["atraso"].mean() * 100, 2
    ), "%")

    print("\nPrimeros cinco pedidos de mayor riesgo:")

    print(resultado[[
        "order_id",
        "riesgo_atraso",
        "nivel_riesgo",
        "seguimiento_prioritario"
    ]].head())
from pathlib import Path
import numpy as np
import pandas as pd

RUTA = Path(__file__).resolve().parent
DINAMICAS = ['tasa_atraso_14d', 'tasa_atraso_30d', 'dias_entrega_30d',
             'frac_abiertos_vencidos', 'pedidos_abiertos', 'demanda_7d',
             'tasa_destino_30d', 'dias_destino_30d', 'tasa_vendedor_hist',
             'dias_vendedor_hist', 'hist_vendedor', 'carga_vendedor',
             'holgura_destino', 'holgura_ratio']
DIA = np.timedelta64(1, 'D').astype('timedelta64[ns]')


def fechas(s):
    return np.sort(s.to_numpy(dtype='datetime64[ns]'))


def ventana(eventos, momentos, dias, valores):
    orden = np.argsort(eventos, kind='stable')
    e = eventos[orden]
    acumulado = np.concatenate([[0], np.cumsum(valores[orden])])
    fin = np.searchsorted(e, momentos, 'left')
    ini = (np.searchsorted(e, momentos - dias * DIA, 'left')
           if dias else np.zeros(len(momentos), dtype=int))
    return acumulado[fin] - acumulado[ini], (fin - ini).astype(float)


def promedio(suma, n):
    return np.where(n > 0, suma / np.maximum(n, 1), np.nan)


def calcular_variables_dinamicas(pedidos, historial=None):
    datos = pedidos.copy()
    requeridas = ['fecha_compra', 'estado_cliente', 'seller_id', 'plazo_estimado_dias']
    faltantes = [c for c in requeridas if c not in datos]
    if faltantes:
        raise ValueError(f'Faltan columnas: {faltantes}')
    if datos[requeridas].isna().any().any():
        raise ValueError('Las columnas necesarias para las variables dinámicas no pueden tener nulos.')
    h = (pd.read_pickle(RUTA / 'datos' / 'historial_entregas_olist.pkl')
         if historial is None else historial.copy())
    base = pd.read_pickle(RUTA / 'datos' / 'df_final_olist.pkl')
    train = base.loc[base['particion'] == 'entrenamiento']
    tasa_train = train['atraso'].mean()
    # Medianas recuperadas del dataset de entrenamiento ya imputado.
    medianas = train[DINAMICAS].median()
    momento = pd.to_datetime(datos['fecha_compra'], errors='raise').to_numpy(dtype='datetime64[ns]')
    if np.isnat(momento).any():
        raise ValueError('Fecha de compra inválida.')
    q = datos.reset_index(drop=True)
    F = pd.DataFrame(index=q.index)
    entregas = h['order_delivered_customer_date'].to_numpy(dtype='datetime64[ns]')
    for dias in (14, 30):
        F[f'tasa_atraso_{dias}d'] = promedio(*ventana(entregas, momento, dias, h['late'].to_numpy(dtype=float)))
    F['dias_entrega_30d'] = promedio(*ventana(entregas, momento, 30, h['dias_entrega'].to_numpy()))
    compras = fechas(h['order_purchase_timestamp'])
    abiertos = np.searchsorted(compras, momento) - np.searchsorted(fechas(h['order_delivered_customer_date']), momento)
    tardios = h[h['late'] == 1]
    fin_vencido = pd.Series(np.maximum(tardios['order_delivered_customer_date'].values, tardios['vence'].values))
    vencidos = np.searchsorted(fechas(tardios['vence']), momento) - np.searchsorted(fechas(fin_vencido), momento)
    F['frac_abiertos_vencidos'] = vencidos / np.maximum(abiertos, 1)
    F['pedidos_abiertos'] = np.log1p(np.maximum(abiertos, 0))
    F['demanda_7d'] = np.log1p(ventana(compras, momento, 7, np.ones(len(compras)))[1])
    previa = np.nan_to_num(F['tasa_atraso_30d'].values, nan=tasa_train)

    def historial_grupo(col_h, col_q, dias):
        tasa = np.full(len(q), np.nan)
        tiempo = np.full(len(q), np.nan)
        n_previos = np.zeros(len(q))
        grupos = dict(tuple(h.groupby(col_h)))
        for clave, idx in q.groupby(col_q).indices.items():
            if clave not in grupos:
                # Extensión para vendedores o destinos nuevos: prior general y cero entregas.
                tasa[idx] = previa[idx]
                continue
            g = grupos[clave]
            ev = g['order_delivered_customer_date'].to_numpy(dtype='datetime64[ns]')
            s, n = ventana(ev, momento[idx], dias, g['late'].to_numpy(dtype=float))
            tasa[idx] = (s + 20 * previa[idx]) / (n + 20)
            n_previos[idx] = n
            tiempo[idx] = promedio(*ventana(ev, momento[idx], dias, g['dias_entrega'].to_numpy()))
        return tasa, tiempo, n_previos

    F['tasa_destino_30d'], F['dias_destino_30d'], _ = historial_grupo('customer_state', 'estado_cliente', 30)
    F['tasa_vendedor_hist'], F['dias_vendedor_hist'], n = historial_grupo('seller_id', 'seller_id', 0)
    F['hist_vendedor'] = np.log1p(n)
    carga = np.zeros(len(q))
    grupos = dict(tuple(h.dropna(subset=['order_delivered_carrier_date']).groupby('seller_id')))
    for clave, idx in q.groupby('seller_id').indices.items():
        if clave in grupos:
            g = grupos[clave]
            carga[idx] = (np.searchsorted(fechas(g['order_purchase_timestamp']), momento[idx])
                          - np.searchsorted(fechas(g['order_delivered_carrier_date']), momento[idx]))
    F['carga_vendedor'] = np.log1p(np.maximum(carga, 0))
    reciente = F['dias_destino_30d'].fillna(F['dias_entrega_30d'])
    F['holgura_destino'] = q['plazo_estimado_dias'] - reciente
    F['holgura_ratio'] = q['plazo_estimado_dias'] / reciente.clip(lower=1)
    F = F.fillna(medianas)
    for col in DINAMICAS:
        datos[col] = F[col].to_numpy()
    return datos


if __name__ == '__main__':
    base = pd.read_pickle(RUTA / 'datos' / 'df_final_olist.pkl')
    h = pd.read_pickle(RUTA / 'datos' / 'historial_entregas_olist.pkl')
    muestra = base.loc[base['particion'] == 'prueba'].copy()
    muestra = muestra.merge(h[['order_id', 'seller_id']], on='order_id', how='left', validate='one_to_one')
    calculadas = calcular_variables_dinamicas(muestra.drop(columns=DINAMICAS), h)
    iguales = np.allclose(calculadas[DINAMICAS], muestra[DINAMICAS], rtol=1e-8, atol=1e-8)
    print('Pedidos evaluados:', len(muestra))
    print('Variables dinámicas:', len(DINAMICAS))
    print('Valores nulos:', calculadas[DINAMICAS].isna().sum().sum())
    print('Coincide con Google Colab:', iguales)
    if not iguales:
        print((calculadas[DINAMICAS] - muestra[DINAMICAS]).abs().max())
    assert iguales, 'Revisar diferencias con el notebook.'

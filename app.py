from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from prediccion import predecir_pedidos
from variables_dinamicas import calcular_variables_dinamicas, DINAMICAS

RUTA = Path(__file__).resolve().parent
st.set_page_config(page_title='Olist Predictive Analytics', page_icon='📦', layout='wide')
st.markdown("""<style>
.stApp {background-color:#e9eff6; color:#102744;}
[data-testid="stHeader"] {background-color:#e9eff6;}
.block-container {padding-top:4rem; max-width:1440px;}
[data-testid="stSidebar"] {background-color:#102744;}
[data-testid="stSidebar"] :is(h1,h2,h3,p,label,span) {color:#f1f5f9;}
.olist-sidebar-card {background:#203e60; border:1px solid #426488; border-radius:12px; padding:16px; color:#ffffff; line-height:1.5;}
.olist-sidebar-card .sidebar-kicker {color:#93c5fd; font-size:.72rem; font-weight:700; letter-spacing:.06em; margin-bottom:8px;}
.olist-sidebar-card .sidebar-model {color:#ffffff; font-weight:600; font-size:.95rem;}
.olist-sidebar-card .sidebar-rule {border-top:1px solid #526f8c; margin:13px 0;}
.olist-sidebar-card .sidebar-note {color:#e2e8f0; font-size:.82rem;}
.olist-sidebar-card .sidebar-value {color:#ffffff; font-size:1.8rem; font-weight:700;}

[data-testid="stSidebar"] button {color:#ffffff;}
[data-testid="stMetric"] {background:#ffffff; border:1px solid #b6c7d9; border-radius:12px; padding:14px;}
[data-testid="stMetricLabel"] p {font-weight:600;}
[data-testid="stTabs"] button[role="tab"] {font-weight:600; color:#183b60;}
[data-testid="stTabs"] button[aria-selected="true"] {color:#1455c0;}
.olist-header {background:linear-gradient(110deg,#102744,#174b87); color:white; border-radius:14px; padding:24px 28px; margin-bottom:18px;}
.olist-header h1 {color:white; font-size:2rem; margin:5px 0 8px; padding:0;}
.olist-header p {color:#e0ecfa; margin:0;}
.olist-kpi {padding:17px 15px; border-radius:12px; color:white; min-height:126px; box-sizing:border-box;}
.olist-kpi-label {font-size:0.85rem; font-weight:600; line-height:1.3; min-height:2.2em;}
.olist-kpi-value {font-size:clamp(1.35rem,2.4vw,2rem); font-weight:700; line-height:1.35; font-variant-numeric:tabular-nums;}
.olist-kpi-note {font-size:0.78rem; color:#ffffff; margin-top:5px;}
</style>""", unsafe_allow_html=True)
st.markdown("""<div class="olist-header"><p style="font-size:.76rem;letter-spacing:.09em;font-weight:600">OLIST ANALYTICS / GESTIÓN LOGÍSTICA</p><h1>Control de riesgo de entregas</h1><p>Identifica qué pedidos necesitan atención primero y consulta las señales logísticas que utiliza el modelo.</p></div>""", unsafe_allow_html=True)

def tarjeta(columna, titulo, valor, nota, color):
    columna.markdown(f'<div class="olist-kpi" style="background:{color}"><div class="olist-kpi-label">{titulo}</div><div class="olist-kpi-value">{valor}</div><div class="olist-kpi-note">{nota}</div></div>', unsafe_allow_html=True)

@st.cache_data
def cargar_datos():
    base = pd.read_pickle(RUTA / 'datos' / 'df_final_olist.pkl')
    return base.loc[base['particion'] == 'prueba'].copy()

@st.cache_data
def cargar_historial():
    return pd.read_pickle(RUTA / 'datos' / 'historial_entregas_olist.pkl')

@st.cache_data
def predecir(datos):
    return predecir_pedidos(datos)

base = cargar_datos()
historial = cargar_historial()
excluir = ['order_id','fecha_compra','atraso','particion','valor_pago','volumen_total_cm3',
           'mes_compra','dia_semana','hora_compra'] + DINAMICAS
predictoras = [c for c in base.columns if c not in excluir]
requeridas = ['order_id','fecha_compra','seller_id'] + predictoras
categoricas = ['categoria','estado_cliente','estado_vendedor','tipo_pago']
numericas = [c for c in predictoras if c not in categoricas]

st.sidebar.header('Panel de control')
modo = st.sidebar.radio('Origen de los datos', ['Datos de demostración','Cargar archivo CSV'])
st.sidebar.markdown("""
<div class="olist-sidebar-card">
  <div class="sidebar-kicker">MODELO PREDICTIVO</div>
  <div class="sidebar-model">Regresión logística optimizada</div>
  <div class="sidebar-rule"></div>
  <div class="sidebar-note">Seguimiento prioritario</div>
  <div class="sidebar-value">20 %</div>
  <div class="sidebar-note">De los pedidos con mayor riesgo</div>
  <div class="sidebar-rule"></div>
  <div class="sidebar-model">14 variables dinámicas</div>
</div>
""", unsafe_allow_html=True)

if modo == 'Datos de demostración':
    st.info('Datos históricos de prueba de Olist. Las 14 variables dinámicas ya fueron calculadas en Colab y verificadas localmente.')
    datos = base
else:
    st.subheader('1. Preparar los pedidos')
    st.write('Carga pedidos consolidados con sus características conocidas al momento de la compra. Las 14 variables dinámicas se calculan automáticamente.')
    muestra = base.head(10).merge(historial[['order_id','seller_id']], on='order_id', how='left', validate='one_to_one')
    st.download_button('Descargar plantilla de ejemplo', muestra[requeridas].to_csv(index=False).encode('utf-8-sig'), 'plantilla_pedidos_olist.csv', 'text/csv')
    st.caption('La plantilla contiene pedidos históricos para reproducir una prueba, no pedidos actuales.')
    st.subheader('2. Elegir el historial de entregas')
    st.caption('El cálculo reproduce el historial de pedidos finalmente entregados del notebook. No representa un sistema transaccional en tiempo real.')
    origen = st.radio('Origen del historial', ['Historial Olist incluido','Cargar historial actualizado (CSV)'])
    fechas_h = ['order_purchase_timestamp','order_delivered_carrier_date','order_delivered_customer_date','order_estimated_delivery_date','vence']
    cols_h = ['order_id','seller_id','customer_state'] + fechas_h + ['late','dias_entrega']
    if origen != 'Historial Olist incluido':
        st.caption('Para reproducir la demostración, utiliza el historial incluido completo. Diez filas no representan el estado logístico.')
        if st.checkbox('Preparar CSV del historial Olist completo'):
            st.download_button('Descargar historial Olist completo', historial[cols_h].to_csv(index=False).encode('utf-8-sig'), 'historial_olist_completo.csv','text/csv')
        archivo_h = st.file_uploader('Historial consolidado completo (CSV)', type=['csv'], key='historial')
        if archivo_h is None:
            st.stop()
        try:
            h = pd.read_csv(archivo_h, dtype={'order_id':str,'seller_id':str,'customer_state':str})
            faltan = [c for c in cols_h if c not in h]
            if faltan: raise ValueError('Faltan columnas del historial: '+', '.join(faltan))
            h = h[cols_h].copy()
            for c in fechas_h: h[c] = pd.to_datetime(h[c], errors='raise')
            for c in ['late','dias_entrega']: h[c] = pd.to_numeric(h[c], errors='raise')
            if h.empty or h.drop(columns=['order_delivered_carrier_date']).isna().any().any() or h.order_id.duplicated().any():
                raise ValueError('Historial vacío, con nulos obligatorios o identificadores duplicados.')
            if not h.late.isin([0,1]).all() or not np.isfinite(h.dias_entrega).all() or (h.dias_entrega < 0).any():
                raise ValueError('Valores de atraso o duración inválidos.')
            if (h.order_delivered_customer_date < h.order_purchase_timestamp).any():
                raise ValueError('Existen entregas anteriores a la compra.')
            historial = h
        except Exception as e:
            st.error(str(e)); st.stop()
    inicio = historial.order_purchase_timestamp.min()
    fin = historial.order_purchase_timestamp.max()
    h1,h2,h3 = st.columns(3)
    h1.metric('Registros del historial', f'{len(historial):,}')
    h2.metric('Primera compra', f'{inicio:%d/%m/%Y}')
    h3.metric('Última compra', f'{fin:%d/%m/%Y}')
    st.caption('El historial debe ser completo para el periodo evaluado; cubrir las fechas no garantiza que sea representativo.')
    st.subheader('3. Cargar y evaluar pedidos')
    archivo = st.file_uploader('Archivo de pedidos CSV', type=['csv'], key='pedidos')
    if archivo is None: st.stop()
    try:
        datos = pd.read_csv(archivo, dtype={'order_id':str,'seller_id':str})
        faltan = [c for c in requeridas if c not in datos]
        if faltan: raise ValueError('Faltan columnas: '+', '.join(faltan))
        datos = datos[requeridas].copy()
        if datos.empty or datos.isna().any().any() or datos.order_id.duplicated().any():
            raise ValueError('El archivo está vacío, tiene valores nulos o pedidos duplicados.')
        for c in numericas: datos[c] = pd.to_numeric(datos[c], errors='raise')
        if not np.isfinite(datos[numericas].to_numpy()).all(): raise ValueError('Existen valores numéricos no finitos.')
        if (datos[numericas] < 0).any().any() or (datos.plazo_estimado_dias <= 0).any() or (datos.precio_total <= 0).any():
            raise ValueError('Revisa los valores negativos, el precio y el plazo estimado.')
        datos['fecha_compra'] = pd.to_datetime(datos['fecha_compra'], errors='raise')
        if datos.fecha_compra.min() < inicio or datos.fecha_compra.max() > fin:
            raise ValueError('Las fechas de los pedidos están fuera del periodo de compras del historial. Carga un historial que cubra el periodo solicitado.')
        # Indicador de cobertura reciente; no altera el modelo.
        eventos = np.sort(historial.order_delivered_customer_date.to_numpy(dtype='datetime64[ns]'))
        momentos = datos.fecha_compra.to_numpy(dtype='datetime64[ns]')
        n30 = np.searchsorted(eventos, momentos, side='left') - np.searchsorted(eventos, momentos - np.timedelta64(30,'D'), side='left')
        if len(historial) < 100 or (n30 < 100).any():
            st.warning('Cobertura histórica reducida: el historial tiene menos de 100 registros o algún pedido tiene menos de 100 entregas previas en 30 días. Este aviso es orientativo, no un umbral validado del modelo. Los resultados pueden ser poco fiables.')
            if not st.checkbox('Continuar solo como prueba exploratoria con este historial'):
                st.stop()
        datos['mes_compra'] = datos.fecha_compra.dt.month
        datos['dia_semana'] = datos.fecha_compra.dt.dayofweek
        datos['hora_compra'] = datos.fecha_compra.dt.hour
        with st.spinner('Calculando las 14 variables dinámicas...'):
            datos = calcular_variables_dinamicas(datos, historial)
        st.success(f'14 variables dinámicas calculadas para {len(datos):,} pedidos.')
        
    except Exception as e:
        st.error(str(e)); st.stop()

try:
    with st.spinner('Generando predicciones...'):
        resultado = predecir(datos)
except Exception as e:
    st.error(f'No se pudo generar la predicción: {e}'); st.stop()

conteo = resultado.nivel_riesgo.value_counts().reindex(['Alto','Medio','Bajo'], fill_value=0)
prioritarios = int(resultado.seguimiento_prioritario.sum())
n = len(resultado)
colores = ['#b42335','#b7790b','#157347']
if resultado.riesgo_atraso.max() < 0.00005:
    st.warning('Todos los puntajes son muy pequeños. Revisa la cobertura del historial antes de utilizar la priorización. La clasificación sigue siendo relativa al lote.')

resumen, detalle, senales, modelo = st.tabs(['Resumen operativo','Detalle de pedidos','Señales logísticas','Acerca del modelo'])
with resumen:
    st.subheader('Resumen de la evaluación')
    a,b,c,d,e = st.columns(5)
    tarjeta(a, 'Pedidos evaluados', f'{n:,}', 'Total del lote', '#164b91')
    tarjeta(b, 'Riesgo alto', f'{conteo.Alto:,}', f'{conteo.Alto/n:.1%} del total', '#b42335')
    tarjeta(c, 'Riesgo medio', f'{conteo.Medio:,}', f'{conteo.Medio/n:.1%} del total', '#a66308')
    tarjeta(d, 'Riesgo bajo', f'{conteo.Bajo:,}', f'{conteo.Bajo/n:.1%} del total', '#157347')
    tarjeta(e, 'Seguimiento prioritario', f'{prioritarios:,}', f'{prioritarios/n:.1%} del total', '#343c83')
    st.caption('La clasificación es relativa al lote: aproximadamente 10 % alto, 20 % medio y 70 % bajo. El seguimiento prioriza hasta el 20 % con mayor puntaje; no es la tasa de atraso esperada.')
    a,b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown('**Distribución del riesgo**')
            st.caption('Clasificación relativa de los pedidos del lote.')
            fig, ax = plt.subplots(figsize=(6.2,3.0), facecolor='white')
            ax.pie(conteo.values, colors=colores, startangle=90, counterclock=False,
                   wedgeprops={'width':.30,'edgecolor':'white','linewidth':2})
            ax.text(0,.06,f'{n:,}',ha='center',va='center',fontsize=23,fontweight='bold',color='#102744')
            ax.text(0,-.19,'Pedidos evaluados',ha='center',va='center',fontsize=10,color='#64748b')
            ax.set_aspect('equal')
            ax.legend([f'{k}: {v:,} ({v/n:.1%})' for k,v in conteo.items()],
                      loc='center left',bbox_to_anchor=(.98,.5),frameon=False,fontsize=10,labelcolor='#102744')
            fig.subplots_adjust(left=.03,right=.66,top=.95,bottom=.05)
            st.pyplot(fig); plt.close(fig)
    with b:
        with st.container(border=True):
            st.markdown('**Seguimiento por nivel de riesgo**')
            st.caption('Pedidos prioritarios y habituales dentro de cada nivel.')
            cruce = pd.crosstab(resultado.nivel_riesgo, resultado.seguimiento_prioritario).reindex(index=['Alto','Medio','Bajo'],columns=[0,1],fill_value=0)
            fig, ax = plt.subplots(figsize=(6.2,3.0),facecolor='white')
            x=np.arange(3)
            ax.bar(x,cruce[1],width=.55,color='#164b91',label='Prioritario')
            ax.bar(x,cruce[0],bottom=cruce[1],width=.55,color='#94a3b8',label='Habitual')
            for i,(hab,pri) in enumerate(cruce[[0,1]].to_numpy()):
                ax.text(i,hab+pri+max(n*.018,.08),f'{hab+pri:,}',ha='center',fontsize=10,color='#102744')
            ax.set_xticks(x,['Alto','Medio','Bajo']); ax.set_ylim(0,max(float(conteo.max())*1.20,1))
            ax.set_ylabel('Pedidos',color='#475569',fontsize=10)
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4,integer=True))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,pos:f'{v:,.0f}'))
            ax.grid(axis='y',color='#e2e8f0',linestyle='--'); ax.set_axisbelow(True)
            ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_color('#cbd5e1')
            ax.tick_params(axis='both',length=0,colors='#475569')
            ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,frameon=False,fontsize=10)
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with st.container(border=True):
        st.markdown('**Distribución de los puntajes de riesgo**')
        st.caption('Frecuencia de los puntajes del lote. Un puntaje mayor indica mayor riesgo relativo, no una probabilidad calibrada.')
        scores=resultado.riesgo_atraso.to_numpy(dtype=float)
        fig, ax=plt.subplots(figsize=(10,2.8),facecolor='white')
        minimo,maximo=float(scores.min()),float(scores.max())
        if minimo==maximo:
            ax.bar([0],[n],width=.5,color='#164b91'); ax.set_xticks([0],[f'{minimo:.6g}']); ax.set_xlim(-1,1)
            ax.text(0,n,f'{n:,}',ha='center',va='bottom',color='#102744'); ax.set_ylim(0,n*1.2)
        else:
            bins=np.linspace(minimo,maximo,min(26,max(5,int(np.sqrt(n))+1)))
            ax.hist(scores,bins=bins,color='#164b91',edgecolor='white',linewidth=.7)
            if prioritarios:
                corte=float(resultado.loc[resultado.seguimiento_prioritario==1,'riesgo_atraso'].min())
                ax.axvline(corte,color='#b42335',linestyle='--',linewidth=2,label=f'Menor puntaje prioritario: {corte:.6g}')
                ax.legend(frameon=False,loc='upper right',fontsize=10)
            ax.xaxis.set_major_locator(plt.MaxNLocator(6))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,pos:f'{v:.4g}'))
        ax.set_xlabel('Puntaje de riesgo',color='#475569'); ax.set_ylabel('Pedidos',color='#475569')
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4,integer=True))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,pos:f'{v:,.0f}'))
        ax.grid(axis='y',color='#e2e8f0',linestyle='--'); ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_color('#cbd5e1')
        ax.tick_params(axis='both',length=0,colors='#475569')
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.caption('La línea señala el menor puntaje seleccionado para seguimiento en este lote. No constituye un umbral fijo; si hay empates, la selección depende del orden utilizado por el modelo.')
    st.subheader('Acciones recomendadas')
    a,b,c=st.columns(3)
    a.error('**Alto** · Revisar despacho, ruta y plazo prometido. Reforzar seguimiento.')
    b.warning('**Medio** · Verificar posibles incidencias y revisar primero los marcados como prioritarios.')
    c.success('**Bajo** · Mantener seguimiento habitual. No implica ausencia de riesgo.')

with detalle:
    st.subheader('Pedidos ordenados por puntaje')
    a,b,c=st.columns([1,1,2])
    nivel=a.selectbox('Nivel de riesgo',['Todos','Alto','Medio','Bajo'])
    solo=b.checkbox('Solo prioritarios')
    buscar=c.text_input('Buscar identificador de pedido')
    filtrado=resultado.copy()
    if nivel!='Todos': filtrado=filtrado[filtrado.nivel_riesgo==nivel]
    if solo: filtrado=filtrado[filtrado.seguimiento_prioritario==1]
    if buscar: filtrado=filtrado[filtrado.order_id.astype(str).str.contains(buscar,case=False,regex=False)]
    cols=['order_id','estado_vendedor','estado_cliente','distancia_km','plazo_estimado_dias','riesgo_atraso','nivel_riesgo','seguimiento_prioritario']
    tabla=filtrado[cols].copy()
    tabla['seguimiento_prioritario']=tabla.seguimiento_prioritario.map({1:'Sí',0:'No'})
    tabla.columns=['Pedido','Origen','Destino','Distancia (km)','Plazo estimado (días)','Puntaje de riesgo','Nivel de riesgo','Prioritario']
    vista=tabla.copy()
    vista['Nivel de riesgo']=vista['Nivel de riesgo'].map({'Alto':'🔴 Alto','Medio':'🟡 Medio','Bajo':'🟢 Bajo'})
    st.caption(f'{len(tabla):,} de {n:,} pedidos · Mayor puntaje = mayor prioridad relativa. El puntaje no es una probabilidad calibrada.')
    st.dataframe(vista,use_container_width=True,hide_index=True,column_config={
        'Distancia (km)':st.column_config.NumberColumn(format='%.1f'),
        'Plazo estimado (días)':st.column_config.NumberColumn(format='%.2f'),
        'Puntaje de riesgo':st.column_config.NumberColumn(format='%.6g'),
    })
    st.download_button('Descargar resultados filtrados (CSV)',tabla.to_csv(index=False).encode('utf-8-sig'),'predicciones_olist.csv','text/csv')

with senales:
    st.subheader('Las 14 señales del estado logístico')
    st.write('Consulta los valores utilizados antes del preprocesamiento final. Los conteos están en escala logarítmica en el modelo; aquí se muestran en unidades originales aproximadas.')
    nombres={'tasa_atraso_14d':'Atrasos globales (14 días)','tasa_atraso_30d':'Atrasos globales (30 días)','dias_entrega_30d':'Días de entrega global (30 días)','frac_abiertos_vencidos':'Pendientes vencidos (%)','pedidos_abiertos':'Pedidos abiertos','demanda_7d':'Demanda (7 días)','tasa_destino_30d':'Atrasos en destino (30 días)','dias_destino_30d':'Días de entrega en destino (30 días)','tasa_vendedor_hist':'Atrasos históricos del vendedor','dias_vendedor_hist':'Días de entrega del vendedor','hist_vendedor':'Entregas previas del vendedor','carga_vendedor':'Carga pendiente de despacho','holgura_destino':'Holgura del plazo (días)','holgura_ratio':'Relación plazo / entrega reciente'}
    v=datos[['order_id']+DINAMICAS].copy()
    for k in ['pedidos_abiertos','demanda_7d','hist_vendedor','carga_vendedor']: v[k]=np.expm1(v[k])
    for k in ['tasa_atraso_14d','tasa_atraso_30d','frac_abiertos_vencidos','tasa_destino_30d','tasa_vendedor_hist']:
        v[k]=v[k]*100; nombres[k]=nombres[k] if '%' in nombres[k] else nombres[k]+' (%)'
    v=v.rename(columns={'order_id':'Pedido',**nombres})
    st.dataframe(v,use_container_width=True,hide_index=True,column_config={k:st.column_config.NumberColumn(format='%.2f') for k in nombres.values()})
    st.caption('Los valores pueden incluir imputación y suavizado; no todos son mediciones directas.')
    st.download_button('Descargar señales logísticas (CSV)',v.to_csv(index=False).encode('utf-8-sig'),'senales_logisticas.csv','text/csv')

with modelo:
    st.subheader('Desempeño en la prueba histórica')
    st.caption('Resultados de los 32,150 pedidos de prueba del proyecto. No son métricas del CSV que acabas de cargar.')
    a,b,c,d=st.columns(4)
    a.metric('ROC-AUC','0.7337'); b.metric('AUC-PR','0.1058'); c.metric('Recall top 20 %','45.25 %'); d.metric('Precisión top 20 %','10.00 %')
    st.write('El modelo alcanzó las metas históricas de ROC-AUC (0.70), AUC-PR (0.088) y recall (40 %). La prueba ya había sido consultada durante el desarrollo; no garantiza desempeño futuro.')
    st.info('Regresión logística optimizada · 14 variables dinámicas · 85 entradas transformadas · Entorno académico controlado.')
    st.caption('Sin integración transaccional ni reentrenamiento automático. El historial se actualiza manualmente y debe cubrir el periodo solicitado.')
st.divider()

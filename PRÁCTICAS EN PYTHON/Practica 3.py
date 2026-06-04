# Práctica 3: Análisis de Eficiencia en Logística Global

# Importar librerías
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, ttest_ind

# Generación del dataset
np.random.seed(42)

n = 600

distancia_km = np.random.normal(500, 120, n)
tiempo_entrega_hrs = distancia_km * 0.08 + np.random.normal(0, 3, n)
costo_envio = distancia_km * 0.5 + np.random.normal(0, 10, n)

tipo_transporte = np.random.choice(['Terrestre', 'Aéreo'], n)

clima = np.random.choice(['Normal', 'Lluvia', 'Tormenta'], n)

df = pd.DataFrame({
    'distancia_km': distancia_km,
    'tiempo_entrega_hrs': tiempo_entrega_hrs,
    'costo_envio': costo_envio,
    'tipo_transporte': tipo_transporte,
    'clima': clima
})

# Valores faltantes + imputación
df.loc[15, 'distancia_km'] = np.nan
df.loc[87, 'distancia_km'] = np.nan
df.loc[203, 'distancia_km'] = np.nan

df['distancia_km'] = df['distancia_km'].fillna(df['distancia_km'].median())

print(df.head())

# Fase 1: Calidad de Datos
media_tiempo = df['tiempo_entrega_hrs'].mean()
desviacion_tiempo = df['tiempo_entrega_hrs'].std()

print("\n--- Calidad de datos ---")
print("Media del tiempo de entrega:", media_tiempo)
print("Desviación estándar:", desviacion_tiempo)

# Fase 2: Análisis de Relaciones
correlacion, p_value = pearsonr(
    df['distancia_km'],
    df['tiempo_entrega_hrs']
)

print("\n--- Correlación de Pearson ---")
print("Correlación:", correlacion)
print("P-value:", p_value)

# Fase 3: Comparativa de Modalidades
print("\n--- Promedios por tipo de transporte ---")
print(df.groupby('tipo_transporte')[['tiempo_entrega_hrs', 'costo_envio']].mean())

terrestre = df[df['tipo_transporte'] == 'Terrestre']['tiempo_entrega_hrs']
aereo = df[df['tipo_transporte'] == 'Aéreo']['tiempo_entrega_hrs']

t_stat, p_valor = ttest_ind(terrestre, aereo)

print("\n--- Prueba T ---")
print("T-statistic:", t_stat)
print("P-value:", p_valor)

# Fase 4: Visualización
# Scatter plot
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x='distancia_km',
    y='tiempo_entrega_hrs',
    hue='tipo_transporte'
)
plt.title('Relación entre Distancia y Tiempo de Entrega')
plt.show()

# Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(
    x='tipo_transporte',
    y='tiempo_entrega_hrs',
    data=df
)
plt.title('Comparación de Tiempos de Entrega por Modalidad')
plt.show()
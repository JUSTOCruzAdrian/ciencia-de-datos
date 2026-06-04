# Práctica 6: Optimización de Sensores en Smart Cities

# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Paso 1: Generación de Datos Urbanos
np.random.seed(456)

n = 400

datos_urbanos = pd.DataFrame({
    'temp_ambiente': np.random.normal(28, 4, n),
    'humedad_rel': np.random.normal(60, 10, n),
    'co2_ppm': np.nan,
    'no2_ppb': np.nan,
    'particulas_pm25': np.nan,
    'nivel_ruido_db': np.nan,
    'densidad_vehiculos': np.random.normal(120, 30, n),
    'velocidad_viento': np.random.normal(15, 5, n),
    'radiacion_solar': np.random.normal(800, 100, n),
    'conteo_peatones': np.random.normal(50, 15, n)
})

# Relaciones y redundancia
datos_urbanos['co2_ppm'] = (
    datos_urbanos['densidad_vehiculos'] * 3.5
) + np.random.normal(300, 50, n)

datos_urbanos['no2_ppb'] = (
    datos_urbanos['co2_ppm'] * 0.1
) + np.random.normal(5, 2, n)

datos_urbanos['particulas_pm25'] = (
    datos_urbanos['co2_ppm'] * 0.05
) + np.random.normal(10, 3, n)

datos_urbanos['nivel_ruido_db'] = (
    datos_urbanos['densidad_vehiculos'] * 0.2
) + 50 + np.random.normal(0, 5, n)

print(datos_urbanos.head())

# Correlación
plt.figure(figsize=(10, 6))

sns.heatmap(
    datos_urbanos.corr(),
    cmap="coolwarm",
    annot=False
)

plt.title("Matriz de Correlación - Sensores Smart Cities")

plt.show()

# Paso 2: Estandarización de las Métricas
scaler = StandardScaler()
X_scaled = scaler.fit_transform(datos_urbanos)

# PCA
pca_ciudad = PCA()
pca_result = pca_ciudad.fit_transform(X_scaled)

# Paso 3: Análisis de Varianza Acumulada
print("\n--- Varianza explicada por componente ---")
print(pca_ciudad.explained_variance_ratio_)

print("\n--- Varianza acumulada ---")
print(np.cumsum(pca_ciudad.explained_variance_ratio_))

# Scree Plot
plt.figure(figsize=(8, 5))

plt.plot(
    np.cumsum(pca_ciudad.explained_variance_ratio_),
    marker='o'
)

plt.axhline(
    y=0.85,
    color='red',
    linestyle='--'
)

plt.title("Scree Plot: Sensores Smart Cities")
plt.xlabel("Número de Componentes")
plt.ylabel("Varianza Acumulada")

plt.grid(True)
plt.show()

# Paso 4: Interpretación de los Componentes 
loadings = pd.DataFrame(
    pca_ciudad.components_.T,
    columns=[f'PC{i+1}' for i in range(len(datos_urbanos.columns))],
    index=datos_urbanos.columns
)

print("\n--- Loadings PC1 y PC2 ---")
print(loadings[['PC1', 'PC2']].round(3))

# Paso 5: El Biplot de Diagnóstico Urbano
plt.figure(figsize=(8, 6))

plt.scatter(
    pca_result[:, 0],
    pca_result[:, 1],
    alpha=0.6
)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")

plt.title("Mapa Biplot de Estado Urbano")

plt.show()
# Práctica 5: Reducción de Dimensiones en Tráfico de Red (Cyber-Systems)

# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Paso 1: Generación y Exploración de Datos
np.random.seed(123)

n = 300

datos_red = pd.DataFrame({
    'duracion_ms': np.random.normal(50, 10, n),
    'paquetes_enviados': np.random.normal(100, 20, n),
    'bytes_enviados': np.nan,
    'errores_checksum': np.random.poisson(2, n),
    'reintentos_tcp': np.nan,
    'latencia_avg': np.random.normal(15, 5, n),
    'jitter': np.random.normal(2, 0.5, n),
    'carga_cpu_router': np.nan,
    'uso_memoria_sw': np.random.normal(40, 10, n),
    'peticiones_http': np.random.normal(200, 50, n)
})

# Relaciones entre variables
datos_red['bytes_enviados'] = (
    datos_red['paquetes_enviados'] * 1500
) + np.random.normal(0, 500, n)

datos_red['reintentos_tcp'] = (
    datos_red['errores_checksum'] * 1.5
) + np.random.normal(0, 0.5, n)

datos_red['carga_cpu_router'] = (
    datos_red['paquetes_enviados'] * 0.4
) + (
    datos_red['latencia_avg'] * 0.2
)

print(datos_red.head())

# Correlación
plt.figure(figsize=(10, 6))

sns.heatmap(
    datos_red.corr(),
    cmap="coolwarm",
    annot=False
)

plt.title("Matriz de correlación - Tráfico de Red")

plt.show()

# Paso 2: Estandarización
scaler = StandardScaler()
X_scaled = scaler.fit_transform(datos_red)

# PCA
pca_red = PCA()
pca_result = pca_red.fit_transform(X_scaled)

# Paso 3: Análisis de Varianza 
print("\n--- Varianza explicada por componente ---")
print(pca_red.explained_variance_ratio_)

print("\n--- Varianza acumulada ---")
print(np.cumsum(pca_red.explained_variance_ratio_))

# Scree Plot
plt.figure(figsize=(8, 5))

plt.plot(
    np.cumsum(pca_red.explained_variance_ratio_),
    marker='o'
)

plt.axhline(
    y=0.70,
    color='red',
    linestyle='--'
)

plt.title("Scree Plot: Tráfico de Red")
plt.xlabel("Número de Componentes")
plt.ylabel("Varianza Acumulada")

plt.grid(True)
plt.show()

# Paso 4: Interpretación de Cargas
loadings = pd.DataFrame(
    pca_red.components_.T,
    columns=[f'PC{i+1}' for i in range(len(datos_red.columns))],
    index=datos_red.columns
)

print("\n--- Loadings PC1 y PC2 ---")
print(loadings[['PC1', 'PC2']].round(3))

# Paso 5: Visualización (Biplot)
plt.figure(figsize=(8, 6))

plt.scatter(
    pca_result[:, 0],
    pca_result[:, 1],
    alpha=0.6
)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")

plt.title("Mapa de Estado de Red")

plt.show()
# Práctica 4: Reducción de Dimensionalidad en Monitoreo Industrial

# Importar librerías
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Generación del dataset
np.random.seed(42)

n = 500

df = pd.DataFrame({
    'temp_sensor': np.random.normal(80, 5, n),
    'pressure_sensor': np.random.normal(30, 3, n),
    'vibration_sensor': np.random.normal(10, 2, n),
    'flow_gas': np.random.normal(50, 8, n),
    'co2_emissions': np.random.normal(100, 15, n),
    'humidity': np.random.normal(40, 5, n),
    'voltage': np.random.normal(220, 10, n),
    'current': np.random.normal(15, 2, n),
    'rpm': np.random.normal(1500, 100, n),
    'noise_level': np.random.normal(60, 7, n),
    'fuel_rate': np.random.normal(25, 4, n),
    'efficiency': np.random.normal(90, 3, n)
})

print(df.head())

# Fase 1: Preparación
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Matriz de correlación entre sensores")
plt.show()

# Fase 2: Ejecución de PCA
# Estandarización
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)

# Aplicar PCA
pca = PCA()
pca_result = pca.fit_transform(df_scaled)

print("\n--- Varianza explicada por componente ---")
print(pca.explained_variance_ratio_)

print("\n--- Varianza acumulada ---")
print(np.cumsum(pca.explained_variance_ratio_))

# Fase 3: Selección de Componentes
# Scree plot
plt.figure(figsize=(8, 5))

plt.plot(
    np.cumsum(pca.explained_variance_ratio_),
    marker='o'
)

plt.title("Varianza acumulada - PCA")
plt.xlabel("Número de componentes")
plt.ylabel("Varianza acumulada")
plt.grid(True)
plt.show()

# Loadings (importancia variables)
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(len(df.columns))],
    index=df.columns
)

print("\n--- Loadings PC1 ---")
print(loadings['PC1'].sort_values(ascending=False))

# Fase 4: Visualización
plt.figure(figsize=(8, 6))

plt.scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.5)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.title("PCA - Reducción de Dimensionalidad")

plt.show()
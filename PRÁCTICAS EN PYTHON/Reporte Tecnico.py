# Reporte Técnico: Reducción de Dimensionalidad en Monitoreo Industrial

# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Generación del dataset
np.random.seed(42)

n = 200

temp1 = np.random.normal(100, 5, n)
temp2 = temp1 + np.random.normal(0, 1, n)
presion1 = np.random.normal(50, 10, n)
vibracion = (temp1 * 0.5) + np.random.normal(0, 2, n)

datos_sensores = pd.DataFrame({
    'temp_nucleo': temp1,
    'temp_escape': temp2,
    'presion_interna': presion1,
    'vibracion_motor': vibracion,
    'flujo_gas': np.random.normal(20, 2, n),
    'oxigeno': np.random.normal(15, 1, n),
    'co2': temp1 * 0.2 + np.random.normal(0, 0.5, n),
    'humedad': np.random.uniform(30, 40, n),
    'voltaje': np.random.normal(220, 2, n),
    'corriente': np.random.normal(15, 0.5, n),
    'ruido_db': vibracion * 1.2 + np.random.normal(0, 1, n),
    'eficiencia': 100 - (temp1 * 0.1)
})

print(datos_sensores.head())

# Paso 1: Estandarización
scaler = StandardScaler()
X_scaled = scaler.fit_transform(datos_sensores)

# Paso 2: PCA
pca = PCA()
pca_modelo = pca.fit(X_scaled)

print("\n--- Varianza explicada ---")
print(pca.explained_variance_ratio_)

print("\n--- Varianza acumulada ---")
print(np.cumsum(pca.explained_variance_ratio_))

# Paso 3: Scree Plot
plt.figure(figsize=(8, 5))

plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
plt.axhline(y=0.85, color='red', linestyle='--')

plt.title("Scree Plot - Varianza Acumulada")
plt.xlabel("Número de Componentes")
plt.ylabel("Varianza Acumulada")

plt.grid(True)
plt.show()

# Paso 4: Loadings
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(len(datos_sensores.columns))],
    index=datos_sensores.columns
)

print("\n--- Loadings PC1 y PC2 ---")
print(loadings[['PC1', 'PC2']].round(3))

# Paso 5: Biplot (PC1 vs PC2)
pca_result = pca.transform(X_scaled)

plt.figure(figsize=(8, 6))

plt.scatter(
    pca_result[:, 0],
    pca_result[:, 1],
    alpha=0.6
)

plt.title("Biplot PCA (PC1 vs PC2)")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")

plt.show()
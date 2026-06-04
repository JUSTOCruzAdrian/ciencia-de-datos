# Práctica 8: Clasificación de Intrusiones con KNN y Logística

# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Paso 1: Simulación de tráfico de red
np.random.seed(444)

n = 400

df_red = pd.DataFrame({
    'latencia': np.random.normal(20, 5, n),
    'intentos_fallidos': np.random.poisson(1, n),
    'tamano_paquete': np.random.normal(500, 100, n)
})

# Variable objetivo
df_red['es_ataque'] = np.where(
    (df_red['intentos_fallidos'] > 2) |
    (df_red['latencia'] > 35),
    1,
    0
)

print(df_red.head())

# Paso 2: Modelo de Regresión Logística
X = df_red[['latencia', 'intentos_fallidos', 'tamano_paquete']]
y = df_red['es_ataque']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=123
)

modelo_log = LogisticRegression()
modelo_log.fit(X_train, y_train)

print("\n--- Regresión Logística ---")

coef_df = pd.DataFrame({
    'Variable': X.columns,
    'Coeficiente': modelo_log.coef_[0]
})

print(coef_df)

pred_log = modelo_log.predict(X_test)

accuracy_log = accuracy_score(y_test, pred_log)

print("Accuracy Regresión Logística:", accuracy_log)

# Paso 3: Clasificación con KNN
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

modelo_knn = KNeighborsClassifier(n_neighbors=5)
modelo_knn.fit(X_train_scaled, y_train)

pred_knn = modelo_knn.predict(X_test_scaled)

accuracy_knn = accuracy_score(y_test, pred_knn)

print("\n--- KNN ---")
print("Accuracy KNN:", accuracy_knn)

print("\n--- Comparación ---")
print("Accuracy Regresión Logística:", accuracy_log)
print("Accuracy KNN:", accuracy_knn)

# Paso 4: Análisis de Resultados (Clustering K-Means)
datos_clus = df_red.drop(columns=['es_ataque'])

datos_clus_scaled = scaler.fit_transform(datos_clus)

kmeans = KMeans(n_clusters=2, random_state=111, n_init=10)

clusters = kmeans.fit_predict(datos_clus_scaled)

df_red['cluster'] = clusters

# Comparación clusters vs ataques reales
tabla = pd.crosstab(df_red['es_ataque'], df_red['cluster'])

print("\n--- Tabla de contingencia ---")
print(tabla)

# Visualización
plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df_red,
    x='latencia',
    y='intentos_fallidos',
    hue='cluster',
    palette='Set1'
)

plt.title("Clusters de Conexiones de Red")

plt.show()
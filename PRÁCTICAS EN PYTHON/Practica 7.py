# Práctica 7: Implementación de Modelos de Machine Learning

# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Paso 1: Preparación del Dataset
np.random.seed(789)

n = 500

df_empleados = pd.DataFrame({
    'experiencia': np.random.normal(5, 2, n),
    'certificaciones': np.random.poisson(3, n),
    'habilidades_sociales': np.random.uniform(1, 10, n),
    'remoto': np.random.choice([0, 1], n)
})

# Variable objetivo: salario
df_empleados['salario'] = (
    25000 +
    (df_empleados['experiencia'] * 5000) +
    (df_empleados['certificaciones'] * 2000) +
    np.random.normal(0, 3000, n)
)

# Variable objetivo: retención
prob = 1 / (
    1 + np.exp(
        -2 +
        0.0001 * df_empleados['salario'] +
        0.2 * df_empleados['habilidades_sociales']
    )
)

df_empleados['retencion'] = np.where(
    np.random.rand(n) < prob,
    1,
    0
)

print(df_empleados.head())

# Paso 2: Regresión lineal
X_reg = df_empleados[['experiencia', 'certificaciones']]
y_reg = df_empleados['salario']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=123
)

modelo_salario = LinearRegression()
modelo_salario.fit(X_train_reg, y_train_reg)

print("\n--- Regresión Lineal ---")
print("Intercepto:", modelo_salario.intercept_)

coef_df = pd.DataFrame({
    'Variable': X_reg.columns,
    'Coeficiente': modelo_salario.coef_
})

print(coef_df)

# Paso 3: Clasificación KNN 
X_clf = df_empleados[['experiencia', 'habilidades_sociales', 'salario']]
y_clf = df_empleados['retencion']

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=123
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_clf)
X_test_scaled = scaler.transform(X_test_clf)

modelo_knn = KNeighborsClassifier(n_neighbors=5)
modelo_knn.fit(X_train_scaled, y_train_clf)

predicciones = modelo_knn.predict(X_test_scaled)

accuracy = accuracy_score(y_test_clf, predicciones)

print("\n--- KNN ---")
print("Accuracy del modelo:", accuracy)

# Paso 4: Clustering No Supervisado 
datos_cluster = df_empleados[['experiencia', 'salario']]

datos_cluster_scaled = scaler.fit_transform(datos_cluster)

kmeans = KMeans(n_clusters=3, random_state=456, n_init=10)

clusters = kmeans.fit_predict(datos_cluster_scaled)

df_empleados['cluster'] = clusters

# Visualización clusters
plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df_empleados,
    x='experiencia',
    y='salario',
    hue='cluster',
    palette='Set1'
)

plt.title("Segmentación de Empleados por Perfil")

plt.show()
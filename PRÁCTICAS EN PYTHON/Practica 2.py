# Práctica 2: Análisis de Calidad Industrial (Industria 4.0)

# Importar librerías
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, ttest_ind

# Generación del dataset
np.random.seed(42)

n = 500

temperatura = np.random.normal(75, 5, n)
presion = np.random.normal(30, 3, n)

tasa_error = (temperatura * 0.3) + np.random.normal(0, 2, n)

turno = np.random.choice(['Matutino', 'Vespertino'], n)

df = pd.DataFrame({
    'temperatura': temperatura,
    'presion': presion,
    'tasa_error': tasa_error,
    'turno': turno
})

# Valores nulos
df.loc[10, 'temperatura'] = np.nan
df.loc[25, 'temperatura'] = np.nan

# Imputación
df['temperatura'] = df['temperatura'].fillna(df['temperatura'].mean())

print(df.head())

# Fase A: Análisis Exploratorio (EDA)
media = df['temperatura'].mean()
mediana = df['temperatura'].median()
desviacion = df['temperatura'].std()

print("\n--- Medidas estadísticas ---")
print("Media:", media)
print("Mediana:", mediana)
print("Desviación estándar:", desviacion)

# Correlación de Pearson
correlacion, p_value = pearsonr(df['temperatura'], df['tasa_error'])

print("\n--- Correlación de Pearson ---")
print("Correlación:", correlacion)
print("P-value:", p_value)

# Fase B: Agrupación y Segmentación
promedio_error = df.groupby('turno')['tasa_error'].mean()

print("\n--- Promedio de error por turno ---")
print(promedio_error)

matutino = df[df['turno'] == 'Matutino']['temperatura']
vespertino = df[df['turno'] == 'Vespertino']['temperatura']

t_stat, p_valor = ttest_ind(matutino, vespertino)

print("\n--- T-test entre turnos ---")
print("T-statistic:", t_stat)
print("P-value:", p_valor)

# Fase C: Visualización e Interpretación
# Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(x='turno', y='tasa_error', data=df)
plt.title('Dispersión de Errores por Turno')
plt.show()

# Scatter plot
plt.figure(figsize=(8, 5))
sns.regplot(x='temperatura', y='tasa_error', data=df)
plt.title('Relación entre Temperatura y Tasa de Error')
plt.show()
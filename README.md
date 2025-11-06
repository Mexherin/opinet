# opinet
import streamlit as st
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Configuración de la página
st.set_page_config(page_title="OptiNet Simulation", layout="wide")

st.title("🌐 OptiNet Simulation: Modelo Matemático del Flujo de Datos en Redes Universitarias")

st.markdown("""
Este simulador representa una **red de datos universitaria** modelada mediante **álgebra lineal y cálculo**.
Permite visualizar cómo el **flujo de información entre nodos** afecta el **costo total de la red**,
aplicando fórmulas de **derivadas, límites y optimización**.
""")

# ===============================
# Parámetros de simulación
# ===============================
st.sidebar.header("⚙️ Parámetros de la red")

n = st.sidebar.slider("Número de nodos", 3, 8, 5)
alpha = st.sidebar.number_input("α (factor lineal)", value=1.5)
beta = st.sidebar.number_input("β (factor cuadrático)", value=0.3)
latencia_base = st.sidebar.number_input("Latencia base (l)", value=2.0)
flujo_max = st.sidebar.slider("Capacidad máxima por enlace (u)", 10.0, 100.0, 60.0)
simulaciones = st.sidebar.slider("Duración de simulación (iteraciones)", 10, 100, 30)

# ===============================
# Matriz de latencias y flujos
# ===============================
st.header("📊 1️⃣ Generación de la red")

# Matriz de latencia aleatoria (simulada)
np.random.seed(42)
W = np.random.randint(5, 20, size=(n, n))
np.fill_diagonal(W, 0)

# Matriz de flujo inicial
F = np.random.randint(1, 10, size=(n, n))
np.fill_diagonal(F, 0)

st.write("**Matriz de latencias W (ms):**")
st.dataframe(pd.DataFrame(W, columns=[f"N{i+1}" for i in range(n)], index=[f"N{i+1}" for i in range(n)]))

st.write("**Matriz de flujo inicial F (MB/s):**")
st.dataframe(pd.DataFrame(F, columns=[f"N{i+1}" for i in range(n)], index=[f"N{i+1}" for i in range(n)]))

# ===============================
# Cálculo del costo y flujo óptimo
# ===============================
st.header("🧮 2️⃣ Modelo matemático")

st.markdown("""
El costo entre nodos se modela como:
""")
st.latex(r"C_{ij} = l + \alpha f_{ij} + \beta f_{ij}^2")

C = latencia_base + alpha*F + beta*(F**2)
C_total = np.sum(C)
st.write("**Matriz de costo C (por enlace):**")
st.dataframe(pd.DataFrame(C, columns=[f"N{i+1}" for i in range(n)], index=[f"N{i+1}" for i in range(n)]))
st.success(f"💰 Costo total actual: {C_total:.2f}")

st.markdown("Por derivada parcial:")
st.latex(r"\frac{\partial C}{\partial f_{ij}} = \alpha + 2\beta f_{ij} = 0 \Rightarrow f^* = -\frac{\alpha}{2\beta}")

f_opt = -alpha / (2*beta)
st.info(f"📉 Flujo óptimo teórico (mínimo costo): f* = {f_opt:.2f} MB/s")

# ===============================
# Simulación temporal del flujo
# ===============================
st.header("🔁 3️⃣ Simulación dinámica de congestión")

st.markdown("""
Durante la simulación, cada enlace aumenta su flujo gradualmente hasta alcanzar la capacidad máxima **u**.
El costo total se recalcula en cada iteración.
""")

# Arrays para guardar resultados
tiempo = np.arange(simulaciones)
costos = []

for t in tiempo:
    F_sim = F + (t/simulaciones)*flujo_max/10  # el flujo crece con el tiempo
    C_sim = latencia_base + alpha*F_sim + beta*(F_sim**2)
    C_total_t = np.sum(C_sim)
    costos.append(C_total_t)

# ===============================
# Gráfico del costo total en el tiempo
# ===============================
fig, ax = plt.subplots()
ax.plot(tiempo, costos, color="blue")
ax.set_xlabel("Iteraciones (tiempo simulado)")
ax.set_ylabel("Costo total de la red")
ax.set_title("Evolución del costo total según el flujo")
st.pyplot(fig)

# ===============================
# Análisis de límite y congestión
# ===============================
st.header("📈 4️⃣ Análisis de límite (congestión)")

st.markdown("""
Cuando el flujo se acerca al máximo permitido por los enlaces, el costo tiende al infinito:
""")
st.latex(r"\lim_{f \to u^-} C(f) = \infty")

f_vals = np.linspace(0, flujo_max - 1, 200)
C_asint = latencia_base + alpha*f_vals + beta*(f_vals**2) + 1000/(flujo_max - f_vals)

fig2, ax2 = plt.subplots()
ax2.plot(f_vals, C_asint, color='orange')
ax2.axvline(f_opt, color='red', linestyle='--', label=f"Flujo óptimo f* = {f_opt:.2f}")
ax2.set_xlabel("Flujo f (MB/s)")
ax2.set_ylabel("Costo C(f)")
ax2.legend()
ax2.set_title("Comportamiento asintótico del costo")
st.pyplot(fig2)

st.success("✅ Simulación completada. Matemática aplicada: matrices, derivadas y límites integrados.")

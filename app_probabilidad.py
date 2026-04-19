import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import google.generativeai as genai

# ==========================================
# Configuración y Autenticación
# ==========================================
def configure_gemini():
    api_key = st.secrets.get("GEMINI_API_KEY") 
    if api_key:
        genai.configure(api_key=api_key)
    else:
        st.sidebar.warning("Ingresa la API Key de Gemini para el asistente.")

# ==========================================
# Módulo 1: Carga de Datos
# ==========================================
def load_data():
    st.header("1. Carga de Datos")
    data_source = st.radio("Selecciona la fuente de datos:", ("Generación Sintética", "Cargar CSV"))
    
    if "df" not in st.session_state:
        st.session_state.df = None

    if data_source == "Cargar CSV":
        uploaded_file = st.file_uploader("Sube tu archivo CSV", type=["csv"])
        if uploaded_file is not None:
            st.session_state.df = pd.read_csv(uploaded_file)
    else:
        n_samples = st.number_input("Tamaño de muestra (n ≥ 30)", min_value=30, value=100)
        mean = st.number_input("Media poblacional", value=50.0)
        std = st.number_input("Desviación estándar", value=10.0)
        if st.button("Generar Datos"):
            np.random.seed(42)
            data = np.random.normal(loc=mean, scale=std, size=n_samples)
            st.session_state.df = pd.DataFrame({"Variable_Estudio": data})
    
    if st.session_state.df is not None:
        st.write("Vista previa de los datos:")
        st.dataframe(st.session_state.df.head())
    return st.session_state.df

# ==========================================
# Módulo 2: Visualización
# ==========================================
def visualize_distributions(df):
    st.header("2. Visualización de Distribuciones")
    column = st.selectbox("Selecciona la variable a analizar", df.columns)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Histograma y KDE")
        fig, ax = plt.subplots()
        sns.histplot(df[column], kde=True, ax=ax)
        st.pyplot(fig)
        
    with col2:
        st.subheader("Boxplot")
        fig, ax = plt.subplots()
        sns.boxplot(y=df[column], ax=ax)
        st.pyplot(fig)

    st.subheader("Análisis del Estudiante")
    st.text_area("¿La distribución parece normal?")
    st.text_area("¿Hay sesgo? ¿outliers?")
    
    return column

# ==========================================
# Módulo 3: Pruebas Estadísticas (Prueba Z)
# ==========================================
def hypothesis_testing(df, column):
    st.header("3. Pruebas de Hipótesis (Prueba Z)")
    
    n = len(df[column])
    st.write(f"Tamaño de la muestra (n): {n}")
    
    if n < 30:
        st.error("El tamaño de muestra debe ser n ≥ 30 para la Prueba Z.")
        return None

    col1, col2 = st.columns(2)
    with col1:
        mu_0 = st.number_input("Hipótesis nula (H0) - Media hipotética", value=0.0)
        sigma = st.number_input("Varianza poblacional (σ) conocida", min_value=0.01, value=1.0)
    with col2:
        alpha = st.selectbox("Nivel de significancia (α)", [0.01, 0.05, 0.10], index=1)
        test_type = st.selectbox("Tipo de prueba", ("Bilateral", "Cola izquierda", "Cola derecha"))

    if st.button("Ejecutar Prueba Z"):
        sample_mean = df[column].mean()
        
        z_stat = (sample_mean - mu_0) / (sigma / np.sqrt(n))
        
        if test_type == "Bilateral":
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
            z_crit = stats.norm.ppf(1 - alpha/2)
            reject_h0 = abs(z_stat) > z_crit
        elif test_type == "Cola derecha":
            p_value = 1 - stats.norm.cdf(z_stat)
            z_crit = stats.norm.ppf(1 - alpha)
            reject_h0 = z_stat > z_crit
        else:
            p_value = stats.norm.cdf(z_stat)
            z_crit = stats.norm.ppf(alpha)
            reject_h0 = z_stat < z_crit

        st.session_state.test_results = {
            "sample_mean": sample_mean, "mu_0": mu_0, "n": n, "sigma": sigma,
            "alpha": alpha, "test_type": test_type, "z_stat": z_stat, 
            "p_value": p_value, "reject": reject_h0, "z_crit": z_crit
        }

    if "test_results" in st.session_state:
        res = st.session_state.test_results
        st.subheader("Resultados")
        st.write(f"**Estadístico Z calculado:** {res['z_stat']:.4f}")
        st.write(f"**p-value:** {res['p_value']:.4f}")
        st.write(f"**Decisión Automática:** {'Rechazar H0' if res['reject'] else 'No rechazar H0'}")

        plot_critical_regions(res['z_stat'], res['z_crit'], res['test_type'], res['alpha'])
        return res

    return None

def plot_critical_regions(z_stat, z_crit, test_type, alpha):
    fig, ax = plt.subplots()
    x = np.linspace(-4, 4, 1000)
    y = stats.norm.pdf(x)
    ax.plot(x, y, label="Distribución Normal Estándar")
    
    if test_type == "Bilateral":
        ax.fill_between(x, y, where=(x < -z_crit) | (x > z_crit), color='red', alpha=0.3, label='Zona de Rechazo')
    elif test_type == "Cola derecha":
        ax.fill_between(x, y, where=(x > z_crit), color='red', alpha=0.3, label='Zona de Rechazo')
    else:
        ax.fill_between(x, y, where=(x < z_crit), color='red', alpha=0.3, label='Zona de Rechazo')
        
    ax.axvline(z_stat, color='black', linestyle='--', label=f'Z calculado: {z_stat:.2f}')
    ax.legend()
    st.pyplot(fig)

# ==========================================
# Módulo 4: Asistente IA (Gemini)
# ==========================================
def ai_assistant(test_results):
    st.header("4. Asistente de IA (Gemini)")
    
    if test_results is not None:
        prompt = f"""
        Se realizó una prueba Z con los siguientes parámetros:
        media muestral = {test_results['sample_mean']:.4f}, media hipotética = {test_results['mu_0']}, 
        n = {test_results['n']}, sigma = {test_results['sigma']}, alpha = {test_results['alpha']}, 
        tipo de prueba = {test_results['test_type']}.

        El estadístico Z fue = {test_results['z_stat']:.4f} y el p-value = {test_results['p_value']:.4f}.

        ¿Se rechaza H0? Explica la decisión estadísticamente y menciona si los supuestos de esta prueba son razonables.
        """
        st.info("Prompt enviado a la IA:")
        st.code(prompt, language='markdown')
        
        if st.button("Consultar a Gemini"):
            with st.spinner("Consultando a Gemini, por favor espera..."):
                try:
                    model = genai.GenerativeModel('gemini-2.5-flash')
                    response = model.generate_content(prompt)
                    st.session_state.ai_response = response.text
                except Exception as e:
                    st.error(f"Error detallado de la API: {e}")
                
        if "ai_response" in st.session_state:
            st.write("**Interpretación de la IA:**")
            st.write(st.session_state.ai_response)
            
            st.subheader("Tu conclusión")
            st.text_area("Compara la respuesta de la IA con tu propia decisión:")
    else:
        st.warning("Ejecuta la prueba estadística primero para consultar a la IA.")
        
# ==========================================
# Estructura Principal
# ==========================================
def main():
    st.title("Proyecto de Probabilidad: Análisis y Pruebas de Hipótesis")
    configure_gemini()
    
    df = load_data()
    if df is not None:
        st.divider()
        column = visualize_distributions(df)
        
        st.divider()
        test_results = hypothesis_testing(df, column)
        
        st.divider()
        ai_assistant(test_results)

if __name__ == "__main__":
    main()
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from ultralytics import YOLO
import datetime
import io

# 1. CONFIGURAÇÃO DA PÁGINA
st.set_page_config(page_title="Vistoria IA - Rio Preto", layout="wide")

# 2. FUNÇÕES TÉCNICAS (IGG e Processamento)
def process_detections(results):
    data = []
    for i, result in enumerate(results[0].boxes.cls):
        classe = results[0].names[int(result)]
        if classe.lower() == 'trinca': classe = 'desagregado'
        segmento = (i // 5) # Simulação de estacas de 100m
        data.append({'Classe': classe, 'Segmento_100m': segmento})
    
    df = pd.DataFrame(data)
    # Cálculo do IGG: Buraco (10) e Desagregado (5)
    resumo = df.groupby('Segmento_100m').apply(lambda x: 
        (x['Classe'] == 'buraco').sum() * 10 + (x['Classe'] == 'desagregado').sum() * 5,
        include_groups=False
    ).reset_index(name='IGG')
    return df, resumo

def generate_pdf(df_raw, df_resumo, lat="-20.811", lon="-49.375"):
    buffer = io.BytesIO()
    link_maps = f"https://www.google.com/maps?q={lat},{lon}"
    
    with PdfPages(buffer) as pdf:
        # PÁGINA 1: CAPA
        fig1 = plt.figure(figsize=(8.27, 11.69))
        plt.axis('off')
        plt.text(0.5, 0.90, "SÃO JOSÉ DO RIO PRETO", ha='center', fontsize=22, weight='bold', color='#1a5276')
        plt.text(0.5, 0.86, "Secretaria Municipal de Obras", ha='center', fontsize=16)
        plt.axhline(0.83, 0.2, 0.8, color='red', linewidth=2)
        plt.text(0.5, 0.60, "RELATÓRIO TÉCNICO DE VISTORIA", ha='center', fontsize=18, weight='bold')
        info = f"Data: {datetime.date.today().strftime('%d/%m/%Y')}\nTotal de Patologias: {len(df_raw)}"
        plt.text(0.5, 0.35, info, ha='center', fontsize=12, bbox=dict(facecolor='none', edgecolor='black', pad=15))
        pdf.savefig(fig1); plt.close()

        # PÁGINA 2: LINK GOOGLE MAPS
        fig2 = plt.figure(figsize=(8.27, 11.69))
        plt.axis('off')
        plt.text(0.5, 0.85, "GEOLOCALIZAÇÃO", ha='center', fontsize=18, weight='bold')
        plt.text(0.5, 0.55, "CLIQUE PARA ABRIR NO GOOGLE MAPS", ha='center', fontsize=14, color='blue', weight='bold', url=link_maps)
        plt.text(0.5, 0.51, link_maps, ha='center', fontsize=9, color='grey')
        pdf.savefig(fig2); plt.close()

        # PÁGINA 3: GRÁFICO IGG
        fig3 = plt.figure(figsize=(8.27, 11.69))
        ax = fig3.add_axes([0.15, 0.55, 0.7, 0.3])
        cores = ['#27ae60' if s <= 40 else '#f39c12' if s <= 80 else '#e74c3c' for s in df_resumo['IGG']]
        ax.bar(df_resumo['Segmento_100m']*100, df_resumo['IGG'], color=cores, width=80)
        ax.set_title("Índice de Gravidade Global (IGG) por Segmento")
        ax.set_ylabel("Pontuação")
        pdf.savefig(fig3); plt.close()

        # PÁGINA 4: TABELA DE AÇÕES
        fig4 = plt.figure(figsize=(8.27, 11.69))
        plt.axis('off')
        plt.text(0.5, 0.95, "PLANO DE INTERVENÇÃO", ha='center', fontsize=14, weight='bold')
        tabela = [[f"{int(r['Segmento_100m']*100)}m", f"{int(r['IGG'])} pts", 
                   "RECAPE" if r['IGG'] > 80 else "TAPA-BURACO" if r['IGG'] > 40 else "MANUTENÇÃO"] 
                  for _, r in df_resumo.head(25).iterrows()]
        plt.table(cellText=tabela, colLabels=["Estaca", "IGG", "Ação"], loc='center', bbox=[0.1, 0.1, 0.8, 0.8])
        pdf.savefig(fig4); plt.close()
    return buffer.getvalue()

# 3. INTERFACE DO SITE
st.title("🛣️ Monitoramento de Pavimento - Rio Preto")

uploaded_file = st.sidebar.file_uploader("Subir foto/vídeo da via", type=['jpg', 'jpeg', 'png', 'mp4'])

if uploaded_file:
    try:
        model = YOLO("best.pt")
        results = model(uploaded_file)
        df_raw, df_resumo = process_detections(results)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(results[0].plot(), caption="Deteções da IA", use_container_width=True)
        with col2:
            st.subheader("Análise Técnica")
            st.dataframe(df_resumo)

        pdf_data = generate_pdf(df_raw, df_resumo)
        st.sidebar.download_button("📥 Baixar Relatório Técnico (PDF)", data=pdf_data, file_name="Relatorio_Vistoria.pdf")
    except:
        st.error("Erro: Certifique-se que o arquivo 'best.pt' está na mesma pasta.")
else:
    st.info("Aguardando upload para iniciar.")
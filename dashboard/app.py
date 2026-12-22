"""Dashboard do Climate Digital Twin.

Execução (a partir da raiz do projeto):  streamlit run dashboard/app.py
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # permite importar climate_twin

import telas
from climate_twin.cenarios import montar_contexto
from climate_twin.config import CAMINHO_CSV, ID_SENSOR, LOCAL
from climate_twin.ml.pipeline import treinar

PAUSA = 1.5  # segundos entre leituras na reprodução
HORA = pd.Timedelta(hours=1)


@st.cache_resource(show_spinner="Treinando os modelos (só na primeira vez, cerca de 30 segundos)...")
def carregar(caminho, modificado_em):
    """Treina uma vez; `modificado_em` refaz o treino quando o CSV muda."""
    return treinar(caminho)


def mover(horas, inicio, fim):
    """Avança ou volta o relógio do gêmeo sem sair do período disponível."""
    novo = st.session_state.dia_hora + horas * HORA
    ir_para(min(max(novo, inicio), fim))


def ir_para(instante):
    st.session_state.dia_hora = instante
    st.session_state.dia, st.session_state.hora = instante.date(), instante.hour


def ler_controles(inicio, fim):
    escolhido = pd.Timestamp(st.session_state.dia) + st.session_state.hora * HORA
    ir_para(min(max(escolhido, inicio), fim))


def relogio(inicio, fim):
    """Controles do instante. O relógio é a única coisa que as telas têm em comum."""
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.date_input("Dia", key="dia", min_value=inicio.date(), max_value=fim.date(),
                      format="DD/MM/YYYY", on_change=ler_controles, args=(inicio, fim), width=160)
        st.selectbox("Hora", range(24), key="hora", format_func=lambda h: f"{h:02d}:00",
                     on_change=ler_controles, args=(inicio, fim), width=110)
        st.button("1 h", icon=":material/chevron_left:", on_click=mover, args=(-1, inicio, fim),
                  help="Voltar uma leitura", key="voltar")
        st.button("1 h", icon=":material/chevron_right:", on_click=mover, args=(1, inicio, fim),
                  help="Receber a próxima leitura", key="avancar")
        return st.toggle("Reproduzir", key="reproduzir",
                         help="Recebe uma leitura nova a cada 1,5 segundo, como um sensor ao vivo")


def main():
    st.set_page_config(page_title="Climate Digital Twin", page_icon=":material/thermostat:", layout="wide")
    if not CAMINHO_CSV.exists():
        st.error("Dados não encontrados. Rode `python -m climate_twin.collector` primeiro.")
        st.stop()

    versao = os.path.getmtime(CAMINHO_CSV)
    pacote = carregar(str(CAMINHO_CSV), versao)
    inicio, fim = pacote.inicio_teste, pacote.df.index[-1]

    if "dia_hora" not in st.session_state:
        meio_dia = fim.normalize() + 12 * HORA
        ir_para(meio_dia if meio_dia <= fim else meio_dia - 24 * HORA)
    elif st.session_state.pop("proxima_leitura", False):
        mover(1, inicio, fim)

    st.html("<style>[data-testid=stMainBlockContainer] {padding-top: 2.5rem; padding-bottom: 3rem}</style>")
    st.title("Climate Digital Twin")
    st.caption(f"Gêmeo digital de um galpão industrial em {LOCAL}. Sensor virtual {ID_SENSOR}, "
               "alimentado por dados históricos da Open-Meteo.")
    reproduzindo = relogio(inicio, fim)

    ctx = montar_contexto(pacote, st.session_state.dia_hora)
    with st.container(horizontal=True):
        telas.selo("Clima", ctx.estado.status)
        telas.selo("Sensor", pacote.deteccao.at[ctx.instante, "status"])
        telas.selo("Risco térmico interno", ctx.estado.risco)

    opcoes = {"Agora": lambda: telas.agora(pacote, ctx),
              "Previsão": lambda: telas.previsao(pacote, ctx),
              "What-If": lambda: telas.what_if(pacote, ctx),
              "Anomalias": lambda: telas.anomalias(pacote, ctx, versao),
              "Modelo": lambda: telas.modelo(pacote)}
    tela = st.segmented_control("Tela", list(opcoes), default="Agora", key="tela",
                                label_visibility="collapsed")
    opcoes[tela or "Agora"]()

    if reproduzindo:
        if ctx.instante >= fim:
            st.info("Fim dos dados: não há mais leituras para reproduzir.")
        else:
            time.sleep(PAUSA)
            st.session_state.proxima_leitura = True
            st.rerun()


main()

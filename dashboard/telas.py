"""As cinco telas do dashboard. Cada função desenha uma tela para o instante escolhido."""

import pandas as pd
import streamlit as st

import graficos
from climate_twin.cenarios import CONTROLES, SOL_MINIMO, probabilidade_de_anomalia, simular
from climate_twin.config import COBERTURA, QUANTIL_ANOMALIA
from climate_twin.instalacao import CONFORTO, OPERACAO_NORMAL
from climate_twin.ml.anomalies import agrupar_eventos, testar_falhas
from climate_twin.ml.insights import montar_insights
from climate_twin.recomendacoes import ACOES, recomendar
from climate_twin.situacao import gerar_insights
from desenho import desenhar
from estilo import CENARIO, EXTERNO, INTERNO, NIVEIS, ROTULOS, formatar


def selo(rotulo, nivel):
    _, cor, icone = NIVEIS[nivel]
    st.badge(f"{rotulo}: {nivel}", color=cor, icon=icone)


def grafico(figura):
    st.altair_chart(figura, theme=None, width="stretch")


def cartao_recomendacao(r):
    with st.container(border=True):
        st.markdown(f"**:material/lightbulb: Recomendação: {r.titulo}**")
        st.write(r.texto)


# ===== Agora =====
def agora(pacote, ctx):
    e, x = ctx.estado, ctx.estado.leitura
    esquerda, direita = st.columns(2, gap="medium")
    with esquerda:
        st.html(desenhar(e, ctx.gemeo.operacao.ventilacao_mecanica > 0))
    with direita:
        anterior = ctx.gemeo.historico[-2].leitura
        colunas = st.columns(2)
        for i, c in enumerate(("temperature", "humidity", "wind_speed",
                               "solar_radiation", "pressure", "precipitation")):
            rotulo, unidade, casas = ROTULOS[c]
            colunas[i % 2].metric(rotulo, formatar(c, x[c]), f"{x[c] - anterior[c]:+.{casas}f} {unidade} em 1 h",
                                  delta_color="off", border=True)

    resultado = simular(ctx)
    for coluna, (pergunta, frases) in zip(st.columns(3), gerar_insights(pacote, ctx, resultado).items()):
        with coluna.container(border=True, height="stretch"):
            st.markdown(f"**{pergunta}**")
            for frase in frases:
                st.write(frase)
    cartao_recomendacao(recomendar(ctx))

    historico = pd.DataFrame(
        [{"instante": s.instante, "dentro": s.temperatura_interna, "fora": s.leitura["temperature"]}
         for s in ctx.gemeo.historico]).set_index("instante").tail(48)
    st.subheader("Últimas 48 horas")
    grafico(graficos.series(
        graficos.longo(**{"Dentro do galpão (calculada)": historico["dentro"],
                          "Fora (sensor)": historico["fora"]}),
        {"Dentro do galpão (calculada)": INTERNO, "Fora (sensor)": EXTERNO}, "°C"))
    leituras = pacote.df.loc[:ctx.instante].tail(48)
    for coluna, c in zip(st.columns(3), ("humidity", "wind_speed", "solar_radiation")):
        rotulo, unidade, _ = ROTULOS[c]
        with coluna:
            grafico(graficos.series(graficos.longo(**{rotulo: leituras[c]}), {rotulo: EXTERNO},
                                    unidade, altura=180, titulo=rotulo))
    with st.expander("Ver leituras em tabela"):
        tabela = leituras.iloc[::-1].rename(columns={c: f"{r} ({u})" for c, (r, u, _) in ROTULOS.items()})
        st.dataframe(tabela.rename_axis("Horário"))


# ===== Previsão =====
def previsao(pacote, ctx):
    colunas = st.columns(4)
    for coluna, h in zip(colunas, (1, 3, 6, 12)):
        t = ctx.previsto.at[h, "temperature"]
        coluna.metric(f"Temperatura externa em {h} h", f"{t:.1f} °C",
                      f"± {ctx.margem_temperatura[h]:.1f} °C", delta_color="off", delta_arrow="off", border=True)

    ha_futuro = ctx.instante < pacote.df.index[-1]  # ao vivo não há o que conferir ainda
    conferir = ha_futuro and st.toggle("Mostrar o que aconteceu de fato", value=True,
                                       help="Os dados são históricos, então dá para conferir a previsão. "
                                            "O modelo não teve acesso a essas leituras.")
    for variavel, previsoes, titulo in (("temperature", pacote.temperatura, "Temperatura externa"),
                                        ("humidity", pacote.umidade, "Umidade externa")):
        observado = pacote.df.loc[:ctx.instante, variavel].tail(24)
        futuro = previsoes.previsto.loc[ctx.instante]
        futuro.index = ctx.instante + pd.to_timedelta(futuro.index, unit="h")
        # Começa a linha prevista na última leitura, para as duas se encontrarem
        futuro = pd.concat([observado.tail(1), futuro])
        margem = [0.0, *previsoes.margem]
        faixa = pd.DataFrame({"instante": futuro.index, "min": futuro.to_numpy() - margem,
                              "max": futuro.to_numpy() + margem})
        if variavel == "humidity":
            faixa[["min", "max"]] = faixa[["min", "max"]].clip(0, 100)
        faixa.attrs["cor"] = CENARIO
        linhas = {"Observado": observado, "Previsto": futuro}
        cores = {"Observado": EXTERNO, "Previsto": CENARIO}
        if conferir:
            real = pacote.df[variavel].reindex(futuro.index).dropna()
            if len(real) > 1:
                linhas["O que aconteceu"] = real
                cores["O que aconteceu"] = INTERNO
        st.subheader(titulo)
        grafico(graficos.series(graficos.longo(**linhas), cores, ROTULOS[variavel][1],
                                agora=ctx.instante, faixa=faixa, tracejadas=("O que aconteceu",)))
    st.caption(f"A faixa foi calibrada para conter {COBERTURA:.0%} dos valores reais. No teste, conteve "
               f"{pacote.temperatura.metricas['Cobertura da faixa'].mean():.0%} para a temperatura.")


# ===== What-If =====
FAIXAS_CONTROLE = {"temperature": (18.0, 42.0, 0.5), "humidity": (20.0, 100.0, 1.0),
                   "wind_speed": (0.0, 50.0, 0.5), "solar_radiation": (0.0, 1200.0, 10.0),
                   "precipitation": (0.0, 20.0, 0.1)}
CENARIOS_PRONTOS = {
    "O vento cai para 5 km/h": {"wind_speed": 5.0},
    "O ar fica úmido (90%)": {"humidity": 90.0},
    "Esquenta 3 °C": {"temperature": 3.0},   # soma ao valor atual
    "Chuva forte": {"precipitation": 8.0},
}


def _chave(campo, ctx):
    return f"{campo}@{ctx.instante:%Y%m%d%H}"  # muda com o instante: os controles voltam ao real


def _preencher(ctx, mudancas):
    """Coloca um cenário pronto nos controles e já o simula."""
    atual = ctx.estado.leitura
    for c in CONTROLES:
        valor = mudancas.get(c, atual[c])
        if c == "temperature" and c in mudancas:
            valor = min(atual[c] + mudancas[c], FAIXAS_CONTROLE[c][1])
        st.session_state[_chave(c, ctx)] = float(valor)
    st.session_state[_chave("simulado", ctx)] = True


def _formulario(ctx):
    atual = ctx.estado.leitura
    with st.form("what_if"):
        st.markdown("**E se o tempo mudasse?**")
        valores = {}
        for coluna, c in zip(st.columns(len(CONTROLES)), CONTROLES):
            rotulo, unidade, _ = ROTULOS[c]
            minimo, maximo, passo = FAIXAS_CONTROLE[c]
            chave = _chave(c, ctx)
            st.session_state.setdefault(chave, float(atual[c]))
            noite = c == "solar_radiation" and atual[c] < SOL_MINIMO
            valores[c] = coluna.number_input(
                f"{rotulo} ({unidade})", min(minimo, atual[c]), max(maximo, atual[c]), step=passo,
                key=chave, disabled=noite, format="%.1f",
                help="Não há sol neste horário." if noite else f"Agora: {formatar(c, atual[c])}")
        st.markdown("**E se você agisse?**")
        operacao = OPERACAO_NORMAL
        for coluna, acao in zip(st.columns(len(ACOES)), ACOES):
            if coluna.checkbox(acao.nome, key=_chave(acao.campo, ctx), help=acao.instrucao.capitalize()):
                operacao = operacao.com(**{acao.campo: acao.valor})
        if st.form_submit_button("Simular", type="primary", icon=":material/play_arrow:"):
            st.session_state[_chave("simulado", ctx)] = True
    return {c: v for c, v in valores.items() if abs(v - atual[c]) > 1e-9}, operacao


def _comparar(coluna, rotulo, antes, depois, unidade, casas=1):
    delta, unidade_delta = depois - antes, "p.p." if unidade == "%" else unidade
    coluna.metric(rotulo, f"{depois:.{casas}f} {unidade}",
                  f"{delta:+.{casas}f} {unidade_delta} vs. sem mudança" if abs(delta) >= 0.5 * 10**-casas else "sem mudança",
                  delta_color="inverse" if abs(delta) >= 0.5 * 10**-casas else "off",
                  delta_arrow="auto" if abs(delta) >= 0.5 * 10**-casas else "off", border=True)


def what_if(pacote, ctx):
    st.write("Mude as condições, clique em **Simular** e compare com o que aconteceria sem a mudança.")
    for coluna, (nome, mudancas) in zip(st.columns(len(CENARIOS_PRONTOS)), CENARIOS_PRONTOS.items()):
        coluna.button(nome, on_click=_preencher, args=(ctx, mudancas), width="stretch")
    mudancas, operacao = _formulario(ctx)
    if not st.session_state.get(_chave("simulado", ctx)):
        st.info("Escolha um cenário pronto ou altere os valores e clique em Simular.")
        return

    base, cenario = simular(ctx), simular(ctx, mudancas, operacao)
    # Compara no mesmo horário (o do pico do cenário), não pico com pico
    depois = cenario.pico
    antes = base.tabela.loc[depois.name]
    st.subheader(f"Resultado no pior momento: {depois['instante']:%d/%m às %H:%M}")
    colunas = st.columns(4)
    _comparar(colunas[0], "Temperatura interna", antes["temp_interna"], depois["temp_interna"], "°C")
    _comparar(colunas[1], "Umidade interna", antes["umid_interna"], depois["umid_interna"], "%", 0)
    _comparar(colunas[2], "Sensação térmica", antes["indice_calor"], depois["indice_calor"], "°C")
    _comparar(colunas[3], "Probabilidade de anomalia", 100 * probabilidade_de_anomalia(pacote, ctx),
              100 * probabilidade_de_anomalia(pacote, ctx, mudancas), "%", 0)
    with st.container(horizontal=True):
        selo("Risco sem mudança", base.risco)
        selo("Risco no cenário", cenario.risco)
        st.caption(f"Conforto no cenário: {CONFORTO[cenario.risco].lower()}")

    tb, tc = base.tabela.set_index("instante"), cenario.tabela.set_index("instante")
    faixa = tc.reset_index()[["instante", "temp_interna_min", "temp_interna_max"]]
    faixa.columns = ["instante", "min", "max"]
    faixa.attrs["cor"] = CENARIO
    grafico(graficos.series(
        graficos.longo(**{"Sem mudança": tb["temp_interna"], "Cenário": tc["temp_interna"]}),
        {"Sem mudança": INTERNO, "Cenário": CENARIO}, "°C", faixa=faixa,
        titulo="Temperatura dentro do galpão nas próximas 12 horas"))

    r = recomendar(ctx, mudancas, operacao)
    cartao_recomendacao(r)
    with st.expander("Ver todas as ações testadas"):
        st.dataframe(pd.DataFrame([{
            "Ação": a.nome, "Pico de sensação térmica (°C)": round(float(a.resultado.pico["indice_calor"]), 1),
            "Redução (°C)": round(a.ganho, 1), "Risco": a.resultado.risco,
        } for a in r.avaliacoes]), hide_index=True)
    with st.expander("Ver trajetória em tabela"):
        st.dataframe(pd.DataFrame({
            "Interna, sem mudança (°C)": tb["temp_interna"], "Interna, cenário (°C)": tc["temp_interna"],
            "Sensação, sem mudança (°C)": tb["indice_calor"], "Sensação, cenário (°C)": tc["indice_calor"],
            "Risco no cenário": tc["risco"]}).round(1).rename_axis("Horário"))
    st.caption("O galpão é um modelo físico com parâmetros típicos, não medidos em uma instalação real. "
               "Use o resultado para comparar cenários, não como medida exata.")


# ===== Anomalias =====
@st.cache_data(show_spinner=False)
def _insights_de_anomalias(_pacote, versao, ultima_leitura):
    return montar_insights(_pacote)


def anomalias(pacote, ctx, versao):
    todas = _insights_de_anomalias(pacote, versao, pacote.df.index[-1])
    ate_agora = todas[todas["instante"] <= ctx.instante]
    d = pacote.deteccao.loc[:ctx.instante]
    semana = d.tail(24 * 7)

    colunas = st.columns(3)
    colunas[0].metric("Anomalias nos últimos 7 dias", int((semana["status"] == "ANOMALIA").sum()), border=True)
    colunas[1].metric(f"Anomalias desde {d.index[0]:%d/%m/%Y}", len(ate_agora), border=True)
    colunas[2].metric("Eventos com horas seguidas", len(agrupar_eventos(ate_agora["instante"])), border=True)

    st.subheader("Erro do sensor contra o modelo, últimos 7 dias")
    grafico(graficos.erros(semana))
    st.caption(f"A faixa cinza é o limite de cada hora do dia: na calibração, {QUANTIL_ANOMALIA:.0%} dos erros "
               "ficaram dentro dela. Anomalia quer dizer que o modelo foi surpreendido, não que o clima foi extremo.")

    st.subheader("Últimas anomalias")
    if ate_agora.empty:
        st.info("Nenhuma anomalia até este momento.")
    for a in ate_agora.tail(3).iloc[::-1].itertuples():
        with st.container(border=True):
            selo("Severidade", a.severidade)
            st.write(a.frase)
    with st.expander("Ver todas em tabela"):
        tabela = ate_agora.drop(columns="frase").iloc[::-1].round({"real": 1, "previsto": 1, "erro": 1})
        tabela.columns = ["Horário", "Lido (°C)", "Previsto (°C)", "Erro (°C)", "Severidade",
                          "Causa provável", "Tendência"]
        st.dataframe(tabela, hide_index=True)

    esquerda, direita = st.columns(2)
    falhas = testar_falhas(pacote.deteccao).reset_index()
    with esquerda:
        st.subheader("O detector pega um sensor com defeito?")
        grafico(graficos.barras(falhas, "Desvio (°C)", "Anomalia", "desvio somado ao sensor (°C)",
                                "horas marcadas como anomalia", ".0%", dominio=[0, 1.08]))
        st.caption("Falha simulada em todas as horas do período. Com desvio 0, a barra é a taxa de alarme sem defeito.")
    with direita:
        horas = d.loc[d["status"] == "ANOMALIA"].groupby(lambda t: t.hour).size()
        st.subheader("Em que horas acontecem")
        por_hora = horas.reindex(range(24), fill_value=0).rename("n").rename_axis("hora").reset_index()
        grafico(graficos.barras(por_hora, "hora", "n", "hora do dia", "anomalias", "d", largura=14))
        st.caption("Anomalias por hora do dia, no mesmo período.")


# ===== Modelo =====
def modelo(pacote):
    t, c = pacote.temperatura.metricas, pacote.chuva
    colunas = st.columns(4)
    colunas[0].metric("Erro médio em 1 h", f"{t.at[1, 'Gradient boosting']:.2f} °C", border=True)
    colunas[1].metric("Erro médio em 12 h", f"{t.at[12, 'Gradient boosting']:.2f} °C", border=True)
    colunas[2].metric("Cobertura da faixa de 90%", f"{t['Cobertura da faixa'].mean():.0%}", border=True)
    colunas[3].metric("Ganho na previsão de chuva", f"{1 - c.brier / c.brier_referencia:.0%}", border=True,
                      help="Redução do erro (Brier) em relação a prever sempre a frequência média.")
    st.subheader("Erro da temperatura conforme a previsão vai mais longe")
    grafico(graficos.erro_por_horizonte(t))
    with st.expander("Ver números"):
        st.markdown("Temperatura (°C)")
        st.dataframe(t.round(3))
        st.markdown("Umidade (pontos percentuais)")
        st.dataframe(pacote.umidade.metricas.round(3))
    st.markdown(f"""
**Como foi avaliado.** Os dados estão divididos em ordem cronológica: 60% para treino, 20% para calibrar
margens e limites, e 20% para teste. O dashboard só mostra leituras que os modelos nunca viram: o período de
teste (a partir de {pacote.inicio_teste:%d/%m/%Y}) e, no modo Ao vivo, os dados atuais.

**O que é medido e o que é calculado.** As condições externas vêm da Open-Meteo. O interior do galpão é
calculado por um balanço de energia com parâmetros típicos e não foi comparado com medições reais.
""")

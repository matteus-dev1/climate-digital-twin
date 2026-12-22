"""Gráficos interativos (Altair). Cada função recebe dados prontos e devolve um gráfico."""

import altair as alt
import pandas as pd

from estilo import (
    AVISO, CENARIO, CRITICO, EIXO, EXTERNO, GRADE, INTERNO, SUPERFICIE, TINTA, TINTA_SECUNDARIA,
)

EIXO_TEMPO = alt.Axis(format="%d/%m %Hh", labelOverlap=True, tickCount=8, title=None)


def _acabar(grafico, altura):
    return (grafico.properties(height=altura, background=SUPERFICIE,
                               padding={"left": 12, "right": 16, "top": 12, "bottom": 8})
            .configure_view(stroke=None)
            .configure_axis(gridColor=GRADE, domainColor=EIXO, tickColor=EIXO,
                            labelColor=TINTA_SECUNDARIA, titleColor=TINTA_SECUNDARIA,
                            titleFontWeight="normal", labelFontSize=12, titleFontSize=12)
            .configure_axisX(grid=False)
            .configure_legend(orient="top", labelColor=TINTA, title=None, labelFontSize=13,
                              symbolStrokeWidth=3)
            .configure_title(color=TINTA, anchor="start", fontSize=14, fontWeight=600))


def _cores(cores):
    return alt.Color("serie:N", scale=alt.Scale(domain=list(cores), range=list(cores.values())))


def _com_cursor(linhas, longo, x, titulo_y, formato=".1f"):
    """Linha vertical e valores de todas as séries no instante sob o mouse."""
    perto = alt.selection_point(nearest=True, on="pointerover", clear="pointerout",
                                fields=["instante"], empty=False)
    largo = longo.pivot_table(index="instante", columns="serie", values="valor").reset_index()
    largo.columns = [str(c) for c in largo.columns]
    dicas = [alt.Tooltip("instante:T", title="Horário", format="%d/%m/%Y %H:%M")]
    dicas += [alt.Tooltip(f"{c}:Q", title=f"{c} ({titulo_y})", format=formato)
              for c in largo.columns if c != "instante"]
    regra = (alt.Chart(largo).mark_rule(color=TINTA_SECUNDARIA)
             .encode(x=x, opacity=alt.condition(perto, alt.value(0.7), alt.value(0)), tooltip=dicas)
             .add_params(perto))
    return linhas + regra


def _marcar_agora(instante):
    agora = pd.DataFrame({"instante": [instante], "texto": ["agora"]})
    base = alt.Chart(agora).encode(x="instante:T")
    return (base.mark_rule(color=TINTA_SECUNDARIA, strokeWidth=1.5, strokeDash=[6, 4])
            + base.mark_text(align="left", dx=5, color=TINTA_SECUNDARIA, fontSize=12)
            .encode(y=alt.value(8), text="texto:N"))


def series(longo, cores, unidade, agora=None, faixa=None, altura=300, tracejadas=(), titulo=None):
    """Linhas no tempo. `longo` tem instante, serie e valor; `faixa` tem instante, min e max."""
    x = alt.X("instante:T", axis=EIXO_TEMPO)
    y = alt.Y("valor:Q", title=unidade, scale=alt.Scale(zero=False, nice=True))
    linhas = alt.Chart(longo).mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round").encode(
        x=x, y=y,
        color=_cores(cores) if len(cores) > 1 else alt.value(next(iter(cores.values()))),
        strokeDash=alt.condition(alt.FieldOneOfPredicate("serie", list(tracejadas)),
                                 alt.value([5, 4]), alt.value([1, 0])))
    camadas = linhas
    if faixa is not None:
        camadas = (alt.Chart(faixa).mark_area(opacity=0.16, color=faixa.attrs["cor"])
                   .encode(x=x, y=alt.Y("min:Q", title=unidade), y2="max:Q")) + camadas
    if agora is not None:
        camadas = camadas + _marcar_agora(agora)
    grafico = _com_cursor(camadas, longo, x, unidade)
    return _acabar(grafico.properties(title=titulo) if titulo else grafico, altura)


def longo(**colunas):
    """Junta séries indexadas pelo tempo no formato que `series` espera."""
    return pd.concat([pd.DataFrame({"instante": s.index, "serie": nome, "valor": s.to_numpy()})
                      for nome, s in colunas.items()], ignore_index=True)


def erros(deteccao):
    """Erro de cada leitura contra a previsão, com os limites de cada hora."""
    d = deteccao.reset_index(names="instante")
    d["limite_inferior"] = -d["limite_anomalia"]
    x = alt.X("instante:T", axis=EIXO_TEMPO)
    dicas = [alt.Tooltip("instante:T", title="Horário", format="%d/%m/%Y %H:%M"),
             alt.Tooltip("real:Q", title="Lido (°C)", format=".1f"),
             alt.Tooltip("previsto:Q", title="Previsto (°C)", format=".1f"),
             alt.Tooltip("erro:Q", title="Erro (°C)", format="+.1f"),
             alt.Tooltip("limite_anomalia:Q", title="Limite de anomalia (°C)", format=".1f"),
             alt.Tooltip("status:N", title="Status")]
    faixa = alt.Chart(d).mark_area(opacity=0.12, color=TINTA_SECUNDARIA).encode(
        x=x, y=alt.Y("limite_inferior:Q", title="lido menos previsto (°C)"), y2="limite_anomalia:Q")
    linha = alt.Chart(d).mark_line(strokeWidth=1.5, color=EXTERNO).encode(x=x, y="erro:Q")
    pontos = (alt.Chart(d[d["status"] != "NORMAL"])
              .mark_point(filled=True, size=90, opacity=1, stroke=SUPERFICIE, strokeWidth=2)
              .encode(x=x, y="erro:Q",
                      color=alt.Color("status:N", scale=alt.Scale(domain=["ATENÇÃO", "ANOMALIA"],
                                                                  range=[AVISO, CRITICO])),
                      shape=alt.Shape("status:N", scale=alt.Scale(domain=["ATENÇÃO", "ANOMALIA"],
                                                                  range=["circle", "diamond"]))))
    alvo = alt.Chart(d).mark_point(size=250, opacity=0).encode(x=x, y="erro:Q", tooltip=dicas)
    return _acabar(faixa + linha + pontos + alvo, 300)


def barras(tabela, x, y, titulo_x, titulo_y, formato, altura=260, dominio=None, largura=22):
    """Colunas de uma série só, com o valor no topo."""
    base = alt.Chart(tabela).encode(
        x=alt.X(f"{x}:O", title=titulo_x, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title=titulo_y, axis=alt.Axis(format=formato, tickCount=5),
                scale=alt.Scale(domain=dominio) if dominio else alt.Undefined),
        tooltip=[alt.Tooltip(f"{x}:O", title=titulo_x), alt.Tooltip(f"{y}:Q", title=titulo_y, format=formato)])
    return _acabar(base.mark_bar(color=EXTERNO, size=largura, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                   + base.mark_text(dy=-8, color=TINTA, fontSize=12).encode(text=alt.Text(f"{y}:Q", format=formato)),
                   altura)


def erro_por_horizonte(metricas):
    """Erro médio de cada modelo conforme a previsão vai mais longe."""
    modelos = {"Persistência": TINTA_SECUNDARIA, "Mesma hora ontem": INTERNO,
               "Regressão linear": CENARIO, "Gradient boosting": EXTERNO}
    d = metricas[list(modelos)].reset_index().melt("h", var_name="serie", value_name="valor")
    base = alt.Chart(d).encode(
        x=alt.X("h:Q", title="horas à frente", axis=alt.Axis(tickCount=12)),
        y=alt.Y("valor:Q", title="erro médio (°C)"), color=_cores(modelos),
        tooltip=[alt.Tooltip("serie:N", title="Modelo"), alt.Tooltip("h:Q", title="Horas à frente"),
                 alt.Tooltip("valor:Q", title="Erro médio (°C)", format=".2f")])
    return _acabar(base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=70, opacity=1), 320)

"""Insights de cada anomalia: o que aconteceu, causa provável, tendência e severidade."""

import pandas as pd

from climate_twin.config import (
    LIMITE_CHUVA, LIMITE_RADIACAO, LIMITE_TENDENCIA, LIMITE_VARIACAO, LIMITE_VENTO,
    RAZAO_SEVERIDADE_ALTA, RAZAO_SEVERIDADE_MEDIA,
)

SEVERIDADES = ("ALTA", "MÉDIA", "BAIXA")
HORIZONTES_TENDENCIA = (1, 3, 6)


def classificar_causa(condicoes, temp_anterior, real, previsto):
    """Causa provável por regras simples; a primeira regra verdadeira vence."""
    erro = real - previsto             # > 0: mais quente que o previsto
    variacao = real - temp_anterior    # mudança na última hora

    if condicoes["precipitation"] >= LIMITE_CHUVA and erro < 0:
        return "chuva esfriando o ar"
    elif condicoes["solar_radiation"] >= LIMITE_RADIACAO and erro > 0:
        return "radiação solar forte aquecendo mais que o previsto"
    elif condicoes["wind_speed"] >= LIMITE_VENTO:
        return "vento forte alterando a temperatura"
    elif abs(variacao) >= LIMITE_VARIACAO:
        return "variação brusca em relação à hora anterior"
    else:
        return "sem causa clara nas outras variáveis"


def descrever_tendencia(temp_atual, previsoes):
    """Compara a temperatura já observada na anomalia com o que se prevê a partir dela."""
    if not previsoes:
        return "Tendência indisponível"

    delta = previsoes[max(previsoes)] - temp_atual
    if delta >= LIMITE_TENDENCIA:
        sentido = "alta"
    elif delta <= -LIMITE_TENDENCIA:
        sentido = "queda"
    else:
        sentido = "estabilidade"
    trajeto = " → ".join(f"+{h}h: {t:.1f} °C" for h, t in sorted(previsoes.items()))
    return f"Tendência de {sentido} ({trajeto})"


def classificar_severidade(erro, limite):
    """Classifica pelo quanto o erro passou do limite de anomalia."""
    razao = abs(erro) / limite
    if razao >= RAZAO_SEVERIDADE_ALTA:
        return "ALTA"
    elif razao >= RAZAO_SEVERIDADE_MEDIA:
        return "MÉDIA"
    return "BAIXA"


def montar_insights(pacote):
    """Uma linha por anomalia do período coberto pelo pacote."""
    d = pacote.deteccao
    anterior = pacote.df["temperature"].shift(1)
    linhas = []
    for instante, a in d[d["status"] == "ANOMALIA"].iterrows():
        causa = classificar_causa(pacote.df.loc[instante], anterior[instante], a["real"], a["previsto"])
        # Previsão feita no instante da anomalia, já conhecendo a leitura que surpreendeu
        previsoes = {h: pacote.temperatura.previsto.at[instante, h] for h in HORIZONTES_TENDENCIA}
        tendencia = descrever_tendencia(a["real"], previsoes)
        linhas.append({
            "instante": instante, "real": a["real"], "previsto": a["previsto"], "erro": a["erro"],
            "severidade": classificar_severidade(a["erro"], a["limite_anomalia"]),
            "causa": causa, "tendencia": tendencia,
            "frase": (f"{instante:%d/%m/%Y %H:%M}: o sensor leu {a['real']:.1f} °C, mas o modelo "
                      f"previa {a['previsto']:.1f} °C ({a['erro']:+.1f} °C). "
                      f"Causa provável: {causa}. {tendencia}."),
        })
    return pd.DataFrame(linhas, columns=["instante", "real", "previsto", "erro", "severidade",
                                         "causa", "tendencia", "frase"])


def dia_com_mais_anomalias(insights):
    """Devolve a data (à meia-noite) com mais anomalias."""
    return insights["instante"].dt.normalize().value_counts().idxmax()


def filtrar_periodo(insights, inicio, fim):
    """Anomalias entre duas datas, incluindo o dia final inteiro."""
    fim = pd.Timestamp(fim) + pd.Timedelta(days=1)
    return insights[(insights["instante"] >= pd.Timestamp(inicio)) & (insights["instante"] < fim)]

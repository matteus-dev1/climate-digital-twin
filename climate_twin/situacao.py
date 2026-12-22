"""Insights do momento atual em linguagem natural, por regras: O QUÊ, POR QUÊ e O QUE PODE VIR."""

import pandas as pd

from climate_twin.config import (
    CHUVA_RELEVANTE, JANELA_CHUVA, LIMITE_CHUVA, LIMITE_TENDENCIA, LIMITE_VENTO,
)
from climate_twin.instalacao import CONFORTO, ganhos_de_calor

DIAS_DE_REFERENCIA = 30


def media_do_horario(df, instante, dias=DIAS_DE_REFERENCIA):
    """Média das leituras neste mesmo horário nos `dias` anteriores (sem incluir hoje)."""
    anteriores = df.loc[instante - pd.Timedelta(days=dias):instante - pd.Timedelta(hours=1)]
    return anteriores[anteriores.index.hour == instante.hour].mean()


def o_que(pacote, ctx):
    e, media = ctx.estado, media_do_horario(pacote.df, ctx.instante)
    diferenca = e.leitura["temperature"] - media["temperature"]
    if abs(diferenca) < 0.5:
        frase = "A temperatura externa está dentro da média"
    else:
        frase = (f"A temperatura externa está {abs(diferenca):.1f} °C "
                 f"{'acima' if diferenca > 0 else 'abaixo'} da média")
    frases = [f"{frase} deste horário nos últimos {DIAS_DE_REFERENCIA} dias "
              f"({media['temperature']:.1f} °C).",
              f"Dentro do galpão a sensação térmica é de {e.indice_calor:.1f} °C: "
              f"{CONFORTO[e.risco].lower()}."]

    if ctx.instante in pacote.deteccao.index:
        d = pacote.deteccao.loc[ctx.instante]
        if d["status"] != "NORMAL":
            frases.append(f"O sensor leu {d['real']:.1f} °C, mas o modelo esperava "
                          f"{d['previsto']:.1f} °C ({d['erro']:+.1f} °C).")
    return frases


def por_que(pacote, ctx):
    e, media = ctx.estado, media_do_horario(pacote.df, ctx.instante)
    x, frases = e.leitura, []

    sol, interna = ganhos_de_calor(x["solar_radiation"], x["precipitation"],
                                   ctx.gemeo.operacao, ctx.gemeo.instalacao)
    acima = e.temperatura_interna - x["temperature"]
    if sol > interna:
        frases.append(f"O galpão está {acima:.1f} °C mais quente que a rua; "
                      f"{sol / (sol + interna):.0%} do calor que entra vem do sol no telhado.")
    else:
        frases.append(f"O galpão está {acima:.1f} °C mais quente que a rua, principalmente "
                      "pelo calor das máquinas e das pessoas.")

    if x["precipitation"] >= LIMITE_CHUVA:
        frases.append(f"Está chovendo ({x['precipitation']:.1f} mm/h), o que resfria o telhado.")
    if x["wind_speed"] <= 0.7 * media["wind_speed"]:
        frases.append(f"O vento está fraco para o horário ({x['wind_speed']:.0f} km/h; a média é "
                      f"{media['wind_speed']:.0f} km/h), e o ar se renova menos.")
    elif x["wind_speed"] >= LIMITE_VENTO:
        frases.append(f"O vento forte ({x['wind_speed']:.0f} km/h) ajuda a retirar calor do galpão.")
    return frases


def o_que_pode_vir(pacote, ctx, resultado):
    pico, ultimo = resultado.pico, resultado.tabela.index[-1]
    variacao = pico["temp_interna"] - ctx.estado.temperatura_interna
    if pico["indice_calor"] - ctx.estado.indice_calor >= LIMITE_TENDENCIA:
        frases = [f"A temperatura interna deve mudar {variacao:+.1f} °C até as "
                  f"{pico['instante']:%H:%M}, quando a sensação chega a "
                  f"{pico['indice_calor']:.1f} °C (risco {resultado.risco})."]
    else:
        frases = [f"A sensação térmica não deve subir em relação à atual nas próximas {ultimo} horas."]

    p = pacote.chuva.probabilidade.loc[ctx.instante]
    nivel = "elevada" if p >= 0.5 else "moderada" if p >= 0.25 else "baixa"
    frases.append(f"Probabilidade {nivel} de chuva ({p:.0%}) de {CHUVA_RELEVANTE:.0f} mm ou mais "
                  f"nas próximas {JANELA_CHUVA} horas.")
    return frases


def gerar_insights(pacote, ctx, resultado):
    """Insights do instante atual, agrupados pelas três perguntas."""
    return {
        "O que está acontecendo": o_que(pacote, ctx),
        "Por quê": por_que(pacote, ctx),
        "O que pode acontecer": o_que_pode_vir(pacote, ctx, resultado),
    }

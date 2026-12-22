"""What-If: estado atual + mudanças -> estado futuro da instalação.

Como cada mudança chega ao resultado:

- Temperatura e umidade externas deslocam a previsão do modelo. O deslocamento diminui com o
  tempo, na velocidade medida no histórico (`estimar_persistencia`).
- Vento, sol e chuva agem pelo balanço de energia do galpão (`instalacao.py`). Um modelo
  estatístico não serve para isso: ele aprende o que costuma acontecer junto, não o que uma
  mudança causa.

No modo ao vivo, vento, sol e chuva futuros vêm da previsão da API; no histórico, supõe-se que
vento e sol repetem o dia anterior e que a chuva continua como está.

O cenário vale por todo o horizonte: vento 9 km/h menor agora é 9 km/h menor nas próximas horas.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from climate_twin.instalacao import (
    GALPAO, OPERACAO_NORMAL, classificar_risco, indice_de_calor, passo, umidade_interna,
)
from climate_twin.twin import GemeoDigital

CONTROLES = ("temperature", "humidity", "wind_speed", "solar_radiation", "precipitation")
SOL_MINIMO = 20.0  # W/m²: abaixo disso é noite ou quase, e mudar o sol não faz sentido


@dataclass
class Contexto:
    """Tudo o que se sabe no instante da simulação (nada do futuro real)."""

    instante: pd.Timestamp
    gemeo: GemeoDigital
    previsto: pd.DataFrame       # h x (temperature, humidity, wind_speed, solar_radiation, precipitation)
    margem_temperatura: pd.Series
    persistencia: pd.DataFrame
    teto_solar: np.ndarray       # por horizonte

    @property
    def estado(self):
        return self.gemeo.estado


def montar_contexto(pacote, instante):
    """Reúne o estado do gêmeo e o que se espera do ar externo nas próximas horas."""
    gemeo = GemeoDigital.ate(pacote.df, instante)
    horizontes = pacote.temperatura.previsto.columns
    futuro = instante + pd.to_timedelta(horizontes, unit="h")

    externa = pacote.previsao_externa
    if externa is not None and instante == pacote.df.index[-1]:
        # Ao vivo: a previsão da API. Só na última leitura; antes dela seria espiar o futuro
        forcantes = externa.reindex(futuro)
    else:
        # Vento e sol: mesmo valor da mesma hora no dia anterior. Chuva: continua como está
        forcantes = pacote.df.reindex(futuro - pd.Timedelta(hours=24)).assign(
            precipitation=gemeo.estado.leitura["precipitation"])
    previsto = pd.DataFrame({
        "temperature": pacote.temperatura.previsto.loc[instante],
        "humidity": pacote.umidade.previsto.loc[instante],
        "wind_speed": forcantes["wind_speed"].to_numpy(),
        "solar_radiation": forcantes["solar_radiation"].to_numpy(),
        "precipitation": forcantes["precipitation"].to_numpy(),
    }, index=horizontes)
    if previsto.isna().any().any():
        raise ValueError(f"Não há histórico suficiente para simular a partir de {instante}.")

    chaves = pd.MultiIndex.from_arrays([futuro.month, futuro.hour])
    return Contexto(instante, gemeo, previsto, pacote.temperatura.margem, pacote.persistencia,
                    pacote.teto_solar.reindex(chaves).fillna(0).to_numpy())


def aplicar_mudancas(ctx, mudancas):
    """Ar externo previsto para as próximas horas depois das mudanças do usuário."""
    desconhecidas = set(mudancas) - set(CONTROLES)
    if desconhecidas:
        raise ValueError(f"Variáveis que o What-If não controla: {sorted(desconhecidas)}")

    atual, ar = ctx.estado.leitura, ctx.previsto.copy()
    diferenca = {c: v - atual[c] for c, v in mudancas.items() if v != atual[c]}

    if "temperature" in diferenca:
        ar["temperature"] += diferenca["temperature"] * ctx.persistencia["temperature"]
    if "humidity" in diferenca:
        ar["humidity"] = (ar["humidity"] + diferenca["humidity"] * ctx.persistencia["humidity"]).clip(0, 100)
    if "wind_speed" in diferenca:
        ar["wind_speed"] = (ar["wind_speed"] + diferenca["wind_speed"]).clip(lower=0)
    if "precipitation" in diferenca:
        ar["precipitation"] = mudancas["precipitation"]
    if "solar_radiation" in diferenca:
        if atual["solar_radiation"] < SOL_MINIMO:
            raise ValueError("Não há sol neste horário: a radiação não pode ser alterada.")
        # Proporcional: metade do sol agora é metade nas próximas horas, sem passar do
        # máximo já observado para o mês e a hora
        razao = mudancas["solar_radiation"] / atual["solar_radiation"]
        teto = np.maximum(ctx.teto_solar, ar["solar_radiation"])
        ar["solar_radiation"] = np.minimum(ar["solar_radiation"] * razao, teto)
    return ar


@dataclass
class Resultado:
    """Trajetória da instalação; a linha h=0 é o instante atual, igual em todo cenário."""

    tabela: pd.DataFrame

    @property
    def pico(self):
        """Linha com a maior sensação térmica nas próximas horas."""
        futuro = self.tabela.iloc[1:]
        return futuro.loc[futuro["indice_calor"].idxmax()]

    @property
    def risco(self):
        return classificar_risco(self.pico["indice_calor"])


def simular(ctx, mudancas=None, operacao=OPERACAO_NORMAL, instalacao=GALPAO):
    """Simula as próximas horas da instalação sob um cenário."""
    ar = aplicar_mudancas(ctx, mudancas or {})
    e = ctx.estado
    ti = ti_min = ti_max = e.temperatura_interna
    linhas = [{"h": 0, "temperature": e.leitura["temperature"], "temp_interna": ti,
               "temp_interna_min": ti, "temp_interna_max": ti,
               "umid_interna": e.umidade_interna, "indice_calor": e.indice_calor}]

    for h, x in ar.iterrows():
        condicoes = (x["wind_speed"], x["solar_radiation"], x["precipitation"], operacao, instalacao)
        margem = ctx.margem_temperatura[h]
        ti = passo(ti, x["temperature"], *condicoes)
        # A faixa leva para dentro do galpão a incerteza da previsão do ar externo
        ti_min = passo(ti_min, x["temperature"] - margem, *condicoes)
        ti_max = passo(ti_max, x["temperature"] + margem, *condicoes)
        ui = umidade_interna(x["temperature"], x["humidity"], ti)
        linhas.append({"h": h, "temperature": x["temperature"], "temp_interna": ti,
                       "temp_interna_min": ti_min, "temp_interna_max": ti_max,
                       "umid_interna": ui, "indice_calor": float(indice_de_calor(ti, ui))})

    tabela = pd.DataFrame(linhas).set_index("h")
    tabela.insert(0, "instante", ctx.instante + pd.to_timedelta(tabela.index, unit="h"))
    tabela["risco"] = [classificar_risco(i) for i in tabela["indice_calor"]]
    return Resultado(tabela)


def probabilidade_de_anomalia(pacote, ctx, mudancas=None):
    """Quão incomum é o estado atual, já com as mudanças, para o mês e a hora (0 a 1)."""
    estado = {**ctx.estado.leitura, **(mudancas or {})}
    return float(pacote.raridade.probabilidade(pd.DataFrame([estado], index=[ctx.instante]))[0])

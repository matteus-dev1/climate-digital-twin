"""Detecção de anomalias.

Duas perguntas diferentes:

- `detectar`: a leitura que chegou bate com o que o modelo previa uma hora antes?
- `Raridade`: este estado (real ou de um cenário) se parece com algo já observado?
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from climate_twin.config import (
    DURACAO_MINIMA, PRIOR_ANOMALIA, QUANTIL_ANOMALIA, QUANTIL_ATENCAO,
)

STATUS = ("NORMAL", "ATENÇÃO", "ANOMALIA")


def _erros(real, previsto_1h):
    """Cada leitura ao lado da previsão de +1h feita uma hora antes."""
    d = pd.DataFrame({"real": real, "previsto": previsto_1h.shift(1)})
    d["erro"] = d["real"] - d["previsto"]
    return d


def calibrar_limites(real, previsto_1h, i_calib, i_teste):
    """Quantis do erro na calibração, por hora do dia: o meio-dia é naturalmente menos
    previsível que a madrugada."""
    # A 1ª leitura da calibração foi prevista ainda no treino
    absoluto = _erros(real, previsto_1h)["erro"].iloc[i_calib + 1:i_teste].abs()
    por_hora = absoluto.groupby(absoluto.index.hour)
    return pd.DataFrame({"limite_atencao": por_hora.quantile(QUANTIL_ATENCAO),
                         "limite_anomalia": por_hora.quantile(QUANTIL_ANOMALIA)})


def detectar(real, previsto_1h, limites):
    """Classifica cada leitura pelo erro da previsão, segundo os limites da hora do dia."""
    d = _erros(real, previsto_1h).dropna()
    for coluna in limites:
        d[coluna] = limites[coluna].reindex(d.index.hour).to_numpy()
    absoluto = d["erro"].abs()
    d["status"] = np.select(
        [absoluto > d["limite_anomalia"], absoluto > d["limite_atencao"]],
        [STATUS[2], STATUS[1]], default=STATUS[0])
    return d


def agrupar_eventos(instantes, duracao_minima=DURACAO_MINIMA):
    """Junta horas consecutivas em eventos e descarta os mais curtos que `duracao_minima`."""
    instantes = pd.Series(pd.DatetimeIndex(instantes).sort_values())
    if instantes.empty:
        return []
    grupo = (instantes.diff() > pd.Timedelta(hours=1)).cumsum()
    return [list(g) for _, g in instantes.groupby(grupo) if len(g) >= duracao_minima]


def testar_falhas(deteccao, desvios=(0.5, 1.0, 1.5, 2.0, 3.0)):
    """Simula um sensor que passa a ler `desvio` °C a mais e mede quantas vezes é pego.

    Desvio 0 é a taxa de alarme sem falha nenhuma.
    """
    t = deteccao
    linhas = []
    for desvio in (0.0, *desvios):
        # Metade das falhas para cima, metade para baixo
        erros = np.concatenate([(t["erro"] + desvio).abs(), (t["erro"] - desvio).abs()])
        linhas.append({
            "Desvio (°C)": desvio,
            "Atenção ou anomalia": (erros > np.tile(t["limite_atencao"], 2)).mean(),
            "Anomalia": (erros > np.tile(t["limite_anomalia"], 2)).mean(),
        })
    return pd.DataFrame(linhas).set_index("Desvio (°C)")


class Raridade:
    """Probabilidade de um estado ser anormal, dado o mês e a hora.

    Um classificador aprende a separar os estados reais do histórico de estados sorteados ao
    acaso dentro de `FAIXAS`. Onde os sorteados dominam, o estado é incomum. A probabilidade
    parte da suposição de que PRIOR_ANOMALIA dos estados são anormais, e de que um estado
    anormal pode estar em qualquer ponto das faixas.
    """

    FAIXAS = {
        "temperature": (15.0, 45.0),
        "humidity": (10.0, 100.0),
        "wind_speed": (0.0, 60.0),
        "solar_radiation": (0.0, 1200.0),
        "precipitation": (0.0, 30.0),
    }

    def __init__(self, treino, semente=0):
        rng = np.random.default_rng(semente)
        n = len(treino)
        sorteados = pd.DataFrame({c: rng.uniform(a, b, n) for c, (a, b) in self.FAIXAS.items()})
        # Metade sem chuva: tempo seco sozinho não pode parecer sinal de estado real
        sorteados.loc[rng.random(n) < 0.5, "precipitation"] = 0.0
        sorteados["hora"] = rng.integers(0, 24, n)
        sorteados["mes"] = rng.integers(1, 13, n)

        X = pd.concat([self._entrada(treino), sorteados], ignore_index=True)
        y = np.r_[np.zeros(n), np.ones(n)]
        pesos = np.r_[np.full(n, 1 - PRIOR_ANOMALIA), np.full(n, PRIOR_ANOMALIA)]
        self.modelo = HistGradientBoostingClassifier(max_iter=200, random_state=semente)
        self.modelo.fit(X, y, sample_weight=pesos)

    def _entrada(self, df):
        return df[list(self.FAIXAS)].assign(hora=df.index.hour, mes=df.index.month)

    def probabilidade(self, df):
        """Probabilidade (0 a 1) para cada linha de um DataFrame indexado pelo tempo."""
        return self.modelo.predict_proba(self._entrada(df))[:, 1]

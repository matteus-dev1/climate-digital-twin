"""Previsão de temperatura, umidade e chuva, com margem de erro calibrada.

Convenção de tempo: "leitura" é o instante em que a previsão é feita e "alvo" é o instante
previsto (leitura + h horas).

A série é dividida em ordem cronológica: treino (ajusta os modelos), calibração (mede o erro
esperado e define margens e limites) e teste (avalia; nenhum modelo ou limite o utiliza).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from climate_twin.config import CHUVA_RELEVANTE, COBERTURA, JANELA_CHUVA
from climate_twin.ml.features import anomalia_sazonal, mesma_hora_ontem


@dataclass
class Previsao:
    """Previsões de uma variável em todos os horizontes."""

    previsto: pd.DataFrame   # linha = leitura, coluna = horizonte (h)
    margem: pd.Series        # por horizonte: faixa = previsto ± margem
    metricas: pd.DataFrame   # erro médio absoluto no teste e cobertura da faixa
    modelos: dict            # por horizonte, para prever leituras novas
    limites: tuple           # menor e maior valor possível da variável

    def prever(self, X, serie):
        """Previsões para leituras novas, no mesmo formato de `previsto`."""
        return pd.DataFrame({h: _prever(m, _entrada(X, serie, h), self.limites)
                             for h, m in self.modelos.items()})


def _entrada(X, serie, h):
    return X.assign(ontem=mesma_hora_ontem(serie, h))


def _prever(modelo, Xh, limites):
    """Previsão de cada linha; NaN onde ainda não há passado suficiente."""
    validas = Xh.notna().all(axis=1).to_numpy()
    p = pd.Series(np.nan, index=Xh.index)
    if validas.any():
        p[validas] = np.clip(modelo.predict(Xh[validas]), *limites)
    return p


def treinar_variavel(X, serie, horizontes, i_calib, i_teste, limites=(-np.inf, np.inf)):
    """Treina um modelo por horizonte e o compara com três referências."""
    n = len(serie)
    previsto, margem, metricas, modelos = {}, {}, {}, {}

    for h in horizontes:
        y = serie.shift(-h)
        Xh = _entrada(X, serie, h)
        validas = Xh.notna().all(axis=1).to_numpy()
        posicao = np.arange(n)
        # Cada parte termina h linhas antes da seguinte: nenhum alvo cai na parte de outra
        treino = validas & (posicao < i_calib - h)
        calib = (posicao >= i_calib) & (posicao < i_teste - h)
        teste = (posicao >= i_teste) & (posicao < n - h)

        modelo = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0)
        modelo.fit(Xh[treino], y[treino])
        modelos[h] = modelo
        p = _prever(modelo, Xh, limites)

        linear = LinearRegression().fit(Xh[treino], y[treino])

        # Margem conformal: o erro que a fração COBERTURA da calibração não ultrapassa
        erro = (y - p).abs()
        nivel = min(1.0, np.ceil((calib.sum() + 1) * COBERTURA) / calib.sum())
        margem[h] = float(erro[calib].quantile(nivel, interpolation="higher"))
        previsto[h] = p
        metricas[h] = {
            "Persistência": (y - serie)[teste].abs().mean(),
            "Mesma hora ontem": (y - Xh["ontem"])[teste].abs().mean(),
            "Regressão linear": np.abs(y[teste] - linear.predict(Xh[teste])).mean(),
            "Gradient boosting": erro[teste].mean(),
            "Cobertura da faixa": (erro[teste] <= margem[h]).mean(),
        }

    tabela = pd.DataFrame(metricas).T
    tabela.index.name = "h"
    return Previsao(pd.DataFrame(previsto), pd.Series(margem), tabela, modelos, limites)


@dataclass
class PrevisaoChuva:
    probabilidade: pd.Series   # chance de chuva relevante na próxima janela
    brier: float               # erro quadrático médio da probabilidade no teste (menor é melhor)
    brier_referencia: float    # idem, prevendo sempre a frequência do treino
    frequencia: float          # frequência de chuva relevante no treino
    modelo: object             # classificador, para prever leituras novas

    def prever(self, X):
        return _probabilidade(self.modelo, X)


def _probabilidade(modelo, X):
    validas = X.notna().all(axis=1).to_numpy()
    p = pd.Series(np.nan, index=X.index)
    p[validas] = modelo.predict_proba(X[validas])[:, 1]
    return p


def treinar_chuva(X, chuva, i_calib, i_teste, janela=JANELA_CHUVA, minimo=CHUVA_RELEVANTE):
    """Probabilidade de acumular ao menos `minimo` mm nas próximas `janela` horas."""
    acumulado = chuva.rolling(janela).sum().shift(-janela)
    y = (acumulado >= minimo).astype(int)
    posicao = np.arange(len(X))
    validas = X.notna().all(axis=1).to_numpy()
    treino = validas & (posicao < i_calib - janela)
    teste = (posicao >= i_teste) & (posicao < len(X) - janela)

    modelo = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, random_state=0)
    modelo.fit(X[treino], y[treino])
    p = _probabilidade(modelo, X)
    frequencia = float(y[treino].mean())
    return PrevisaoChuva(
        probabilidade=p,
        brier=float(((p - y)[teste] ** 2).mean()),
        brier_referencia=float(((frequencia - y)[teste] ** 2).mean()),
        frequencia=frequencia,
        modelo=modelo,
    )


def estimar_persistencia(serie, horizontes, i_calib):
    """Quanto de um desvio de hoje ainda resta h horas depois (0 a 1), medido no treino.

    Ex.: 0,6 em h=3 quer dizer que um ar 1 °C acima do normal para o mês e a hora costuma
    estar 0,6 °C acima três horas depois.
    """
    treino = serie.iloc[:i_calib]
    desvio = anomalia_sazonal(treino, treino)
    variancia = (desvio**2).mean()
    return pd.Series({h: float(np.clip((desvio * desvio.shift(-h)).mean() / variancia, 0, 1))
                      for h in horizontes})

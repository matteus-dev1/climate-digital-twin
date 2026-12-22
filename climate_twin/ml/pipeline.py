"""Orquestra o pipeline: treina tudo uma vez e devolve um pacote pronto para uso."""

from dataclasses import dataclass, replace

import pandas as pd

from climate_twin.config import (
    CAMINHO_CSV, FRACAO_CALIBRACAO, FRACAO_TREINO, HORIZONTES,
)
from climate_twin.data import carregar_serie
from climate_twin.ml.anomalies import Raridade, calibrar_limites, detectar
from climate_twin.ml.features import criar_features, dividir
from climate_twin.ml.model import (
    Previsao, PrevisaoChuva, estimar_persistencia, treinar_chuva, treinar_variavel,
)


@dataclass
class Pacote:
    """Dados, previsões e detectores, todos indexados pelo tempo."""

    df: pd.DataFrame
    temperatura: Previsao
    umidade: Previsao
    chuva: PrevisaoChuva
    persistencia: pd.DataFrame   # por horizonte, para temperatura e umidade
    teto_solar: pd.Series        # maior radiação já vista em cada (mês, hora)
    limites: pd.DataFrame        # erro tolerado em cada hora do dia
    deteccao: pd.DataFrame       # só do período que os modelos nunca viram
    raridade: Raridade
    inicio_teste: pd.Timestamp
    previsao_externa: pd.DataFrame | None = None  # previsão da API após a última leitura


def treinar(caminho=CAMINHO_CSV, horizontes=HORIZONTES):
    """Carrega os dados e treina previsões, detector e medidor de raridade."""
    df = carregar_serie(caminho)
    X = criar_features(df)
    i_calib, i_teste = dividir(len(df), FRACAO_TREINO, FRACAO_CALIBRACAO)
    treino, inicio_teste = df.iloc[:i_calib], df.index[i_teste]

    temperatura = treinar_variavel(X, df["temperature"], horizontes, i_calib, i_teste)
    umidade = treinar_variavel(X, df["humidity"], horizontes, i_calib, i_teste, limites=(0, 100))
    limites = calibrar_limites(df["temperature"], temperatura.previsto[1], i_calib, i_teste)
    return Pacote(
        df=df,
        temperatura=temperatura,
        umidade=umidade,
        chuva=treinar_chuva(X, df["precipitation"], i_calib, i_teste),
        persistencia=pd.DataFrame({c: estimar_persistencia(df[c], horizontes, i_calib)
                                   for c in ("temperature", "humidity")}),
        teto_solar=treino["solar_radiation"].groupby([treino.index.month, treino.index.hour]).max(),
        limites=limites,
        deteccao=detectar(df["temperature"], temperatura.previsto[1], limites).loc[inicio_teste:],
        raridade=Raridade(treino),
        inicio_teste=inicio_teste,
    )


def ao_vivo(pacote, leituras, previsao_externa=None):
    """Aplica os modelos já treinados a leituras novas, sem treinar nada de novo.

    O resultado é outro Pacote: tudo o que funciona com o histórico funciona com ele.
    """
    X = criar_features(leituras)
    temperatura = replace(pacote.temperatura,
                          previsto=pacote.temperatura.prever(X, leituras["temperature"]))
    return replace(
        pacote,
        df=leituras,
        temperatura=temperatura,
        umidade=replace(pacote.umidade, previsto=pacote.umidade.prever(X, leituras["humidity"])),
        chuva=replace(pacote.chuva, probabilidade=pacote.chuva.prever(X)),
        deteccao=detectar(leituras["temperature"], temperatura.previsto[1], pacote.limites),
        previsao_externa=previsao_externa,
    )

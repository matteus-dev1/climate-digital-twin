"""Orquestra o pipeline: treina tudo uma vez e devolve um pacote pronto para uso."""

from dataclasses import dataclass

import pandas as pd

from climate_twin.config import (
    CAMINHO_CSV, FRACAO_CALIBRACAO, FRACAO_TREINO, HORIZONTES,
)
from climate_twin.data import carregar_serie
from climate_twin.ml.anomalies import Raridade, detectar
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
    deteccao: pd.DataFrame
    raridade: Raridade
    inicio_teste: pd.Timestamp

    @property
    def deteccao_teste(self):
        return self.deteccao[self.deteccao["periodo"] == "teste"]


def treinar(caminho=CAMINHO_CSV, horizontes=HORIZONTES):
    """Carrega os dados e treina previsões, detector e medidor de raridade."""
    df = carregar_serie(caminho)
    X = criar_features(df)
    i_calib, i_teste = dividir(len(df), FRACAO_TREINO, FRACAO_CALIBRACAO)
    treino = df.iloc[:i_calib]

    temperatura = treinar_variavel(X, df["temperature"], horizontes, i_calib, i_teste)
    umidade = treinar_variavel(X, df["humidity"], horizontes, i_calib, i_teste, limites=(0, 100))
    return Pacote(
        df=df,
        temperatura=temperatura,
        umidade=umidade,
        chuva=treinar_chuva(X, df["precipitation"], i_calib, i_teste),
        persistencia=pd.DataFrame({c: estimar_persistencia(df[c], horizontes, i_calib)
                                   for c in ("temperature", "humidity")}),
        teto_solar=treino["solar_radiation"].groupby([treino.index.month, treino.index.hour]).max(),
        deteccao=detectar(df["temperature"], temperatura.previsto[1], i_calib, i_teste),
        raridade=Raridade(treino),
        inicio_teste=df.index[i_teste],
    )

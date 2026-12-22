"""Sensor virtual e estado do gêmeo."""

import pandas as pd
import pytest

from climate_twin.data import carregar_serie
from climate_twin.sensor import transmitir
from climate_twin.twin import GemeoDigital, classificar_status


def test_status_nos_limites():
    assert list(classificar_status(pd.Series([29.9, 30.0, 32.0]))) == ["NORMAL", "ALERTA", "CRÍTICO"]


def test_estado_acompanha_o_sensor(serie):
    gemeo = GemeoDigital()
    assert gemeo.estado is None
    for instante, leitura in transmitir(serie.head(5)):
        gemeo.receber(instante, leitura)
        assert gemeo.estado.instante == instante
        assert gemeo.estado.leitura["temperature"] == serie.at[instante, "temperature"]
    assert len(gemeo.historico) == 5


def test_leitura_repetida_e_recusada(serie):
    gemeo, (instante, leitura) = GemeoDigital(), next(transmitir(serie.head(1)))
    gemeo.receber(instante, leitura)
    with pytest.raises(ValueError, match="fora de ordem"):
        gemeo.receber(instante, leitura)


def test_partida_do_gemeo_e_esquecida(serie):
    """72 h de aquecimento bastam: começar bem antes dá o mesmo estado."""
    fim = serie.index[1000]
    curto, longo = GemeoDigital.ate(serie, fim), GemeoDigital.ate(serie, fim, horas=500)
    assert curto.estado.temperatura_interna == pytest.approx(longo.estado.temperatura_interna, abs=1e-6)


def test_serie_com_buraco_e_recusada(serie, tmp_path):
    caminho = tmp_path / "buraco.csv"
    serie.head(10).drop(serie.index[4]).to_csv(caminho)
    with pytest.raises(ValueError, match="contínua"):
        carregar_serie(caminho)

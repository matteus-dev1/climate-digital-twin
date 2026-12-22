"""Gêmeo digital: mantém o estado atual da instalação e o atualiza a cada leitura recebida.

Uso:
    python -m climate_twin.twin --inicio 2026-03-31 -n 24 --pausa 0.2
"""

import sys
from collections import deque
from dataclasses import dataclass

import numpy as np

from climate_twin.config import ID_SENSOR, LIMITE_ALERTA, LIMITE_CRITICO
from climate_twin.data import carregar_serie
from climate_twin.instalacao import (
    GALPAO, OPERACAO_NORMAL, classificar_risco, equilibrio, indice_de_calor, passo, umidade_interna,
)
from climate_twin.sensor import argumentos, transmitir

AQUECIMENTO = 72  # horas repassadas ao gêmeo antes do instante pedido


def classificar_status(temperaturas, limite_alerta=LIMITE_ALERTA, limite_critico=LIMITE_CRITICO):
    """Status térmico do ar externo (a primeira condição verdadeira vence)."""
    return np.select(
        [temperaturas >= limite_critico, temperaturas >= limite_alerta],
        ["CRÍTICO", "ALERTA"],
        default="NORMAL",
    )


@dataclass(frozen=True)
class Estado:
    """Fotografia da instalação em um instante."""

    instante: object
    leitura: dict               # o que o sensor mediu (ar externo)
    temperatura_interna: float  # calculada pela física, não medida
    umidade_interna: float
    indice_calor: float
    status: str                 # NORMAL, ALERTA ou CRÍTICO, pela temperatura externa
    risco: str                  # risco térmico para quem está dentro


class GemeoDigital:
    """Recebe leituras do sensor e responde "como está a instalação agora?"."""

    def __init__(self, instalacao=GALPAO, operacao=OPERACAO_NORMAL, memoria=AQUECIMENTO):
        self.instalacao = instalacao
        self.operacao = operacao
        self.historico = deque(maxlen=memoria)

    @property
    def estado(self):
        """Estado mais recente, ou None se nada chegou ainda."""
        return self.historico[-1] if self.historico else None

    def receber(self, instante, leitura):
        """Atualiza o estado com uma nova leitura horária e o devolve."""
        if self.estado is not None and instante <= self.estado.instante:
            raise ValueError(f"Leitura fora de ordem: {instante} chegou depois de {self.estado.instante}")

        ar = (leitura["temperature"], leitura["wind_speed"],
              leitura["solar_radiation"], leitura["precipitation"])
        if self.estado is None:  # sem passado, supõe o galpão em equilíbrio com o ar externo
            ti = equilibrio(*ar, self.operacao, self.instalacao)
        else:
            horas = (instante - self.estado.instante).total_seconds() / 3600
            ti = passo(self.estado.temperatura_interna, *ar, self.operacao, self.instalacao, horas)

        ui = umidade_interna(leitura["temperature"], leitura["humidity"], ti)
        indice = float(indice_de_calor(ti, ui))
        self.historico.append(Estado(
            instante=instante, leitura=leitura,
            temperatura_interna=float(ti), umidade_interna=float(ui), indice_calor=indice,
            status=str(classificar_status(leitura["temperature"])), risco=classificar_risco(indice),
        ))
        return self.estado

    @classmethod
    def ate(cls, df, instante, horas=AQUECIMENTO, **opcoes):
        """Gêmeo que recebeu as últimas `horas` leituras até `instante`."""
        gemeo = cls(memoria=horas, **opcoes)
        for quando, leitura in transmitir(df.loc[:instante].tail(horas)):
            gemeo.receber(quando, leitura)
        return gemeo


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = argumentos("python -m climate_twin.twin", "Gêmeo digital no terminal.", 24)
    df = carregar_serie().loc[args.inicio:].head(args.n)

    gemeo = GemeoDigital()
    for instante, leitura in transmitir(df, args.pausa):
        e = gemeo.receber(instante, leitura)
        print(f"[{ID_SENSOR}] {instante:%d/%m/%Y %H:%M} | externo {leitura['temperature']:.1f} °C "
              f"({e.status}) | interno {e.temperatura_interna:.1f} °C, "
              f"sensação {e.indice_calor:.1f} °C | risco {e.risco}", flush=True)


if __name__ == "__main__":
    main()

"""Modelo físico da instalação: um galpão industrial tratado como um único volume de ar.

Balanço de energia (a cada hora):

    C · dTi/dt = K · (Te - Ti) + Q

    Ti, Te  temperatura interna e externa (°C)
    C       capacidade térmica do galpão (J/K): quanto calor ele guarda por grau
    K       troca com o exterior (W/K): paredes e telhado + ar que entra e sai
    Q       calor que entra (W): sol no telhado + máquinas e pessoas

O vento entra em K (mais vento, mais renovação de ar) e o sol entra em Q. Com Te, K e Q
constantes durante a hora, a equação tem solução exata, usada em `passo`: não há erro nem
instabilidade de integração numérica.

Os parâmetros são valores típicos de um galpão metálico pequeno, NÃO medidos em uma
instalação real. Para usar em um prédio de verdade, ajuste-os com medições internas.
"""

from dataclasses import dataclass, replace

import numpy as np

CALOR_DO_AR = 1200.0  # J/(m³·K): densidade x calor específico do ar

# Índice de calor (°C) a partir do qual cada nível começa; faixas da NOAA
NIVEIS_DE_RISCO = [(-np.inf, "BAIXO"), (32.0, "MÉDIO"), (41.0, "ALTO"), (54.0, "EXTREMO")]
INDICE_MAXIMO = 60.0
RISCOS = [nome for _, nome in NIVEIS_DE_RISCO]
CONFORTO = {"BAIXO": "Confortável a levemente quente", "MÉDIO": "Desconfortável",
            "ALTO": "Perigoso para trabalho pesado", "EXTREMO": "Perigoso para qualquer atividade"}


@dataclass(frozen=True)
class Instalacao:
    """Parâmetros do galpão (200 m² de piso, 800 m³ de ar)."""

    troca_paredes: float = 1100.0      # W/K: 440 m² de telhado e paredes x 2,5 W/(m²·K)
    area_solar: float = 15.0           # m²: área que absorveria o mesmo calor com 100% do sol
    carga_interna: float = 5000.0      # W: máquinas, iluminação e pessoas
    capacidade: float = 1.0e7          # J/K: ar, estrutura e equipamentos
    area_abertura: float = 5.0         # m²: portas e janelas abertas
    efetividade_abertura: float = 0.3  # fração do vento que atravessa as aberturas
    vento_local: float = 0.6           # vento na altura do galpão / vento a 10 m
    infiltracao: float = 0.5           # m³/s: renovação de ar mesmo sem vento


@dataclass(frozen=True)
class Operacao:
    """O que o operador controla."""

    ventilacao_mecanica: float = 0.0   # m³/s
    fator_carga: float = 1.0           # 1 = carga interna normal
    fator_sol: float = 1.0             # 1 = telhado sem sombreamento

    def com(self, **mudancas):
        return replace(self, **mudancas)


GALPAO = Instalacao()
OPERACAO_NORMAL = Operacao()


def vazao_de_ar(vento_kmh, op=OPERACAO_NORMAL, inst=GALPAO):
    """Ar renovado por segundo (m³/s): infiltração + vento nas aberturas + ventiladores."""
    vento = vento_kmh / 3.6 * inst.vento_local
    return (inst.infiltracao + inst.efetividade_abertura * inst.area_abertura * vento
            + op.ventilacao_mecanica)


def troca_termica(vento_kmh, op=OPERACAO_NORMAL, inst=GALPAO):
    """K: watts trocados com o exterior por grau de diferença."""
    return inst.troca_paredes + CALOR_DO_AR * vazao_de_ar(vento_kmh, op, inst)


def ganhos_de_calor(solar, chuva=0.0, op=OPERACAO_NORMAL, inst=GALPAO):
    """(calor do sol, calor interno) em W. A chuva molha o telhado e corta até 60% do sol."""
    telhado_molhado = 1.0 - 0.6 * np.minimum(chuva / 2.0, 1.0)
    return inst.area_solar * solar * telhado_molhado * op.fator_sol, inst.carga_interna * op.fator_carga


def equilibrio(te, vento, solar, chuva=0.0, op=OPERACAO_NORMAL, inst=GALPAO):
    """Temperatura interna que o galpão atingiria se as condições não mudassem mais."""
    return te + sum(ganhos_de_calor(solar, chuva, op, inst)) / troca_termica(vento, op, inst)


def passo(ti, te, vento, solar, chuva=0.0, op=OPERACAO_NORMAL, inst=GALPAO, horas=1.0):
    """Temperatura interna depois de `horas` sob condições constantes (solução exata)."""
    alvo = equilibrio(te, vento, solar, chuva, op, inst)
    k = troca_termica(vento, op, inst)
    return alvo + (ti - alvo) * np.exp(-k * horas * 3600.0 / inst.capacidade)


# ===== Umidade, conforto e risco =====
def pressao_de_saturacao(t):
    """Pressão de vapor saturado (hPa), fórmula de Magnus."""
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def umidade_interna(te, ue, ti):
    """O ar que entra traz o mesmo vapor; mais quente, a umidade relativa dele cai."""
    return np.minimum(100.0, ue * pressao_de_saturacao(te) / pressao_de_saturacao(ti))


def indice_de_calor(t, u):
    """Sensação térmica (°C) por temperatura e umidade: algoritmo do Heat Index da NOAA.

    A fórmula não foi feita para calor e umidade extremos juntos, então o resultado para em
    INDICE_MAXIMO, que já é o nível de risco mais alto.
    """
    f, u = np.asarray(t, dtype=float) * 9 / 5 + 32, np.asarray(u, dtype=float)
    simples = 0.5 * (f + 61.0 + (f - 68.0) * 1.2 + u * 0.094)
    completo = (-42.379 + 2.04901523 * f + 10.14333127 * u - 0.22475541 * f * u
                - 6.83783e-3 * f**2 - 5.481717e-2 * u**2 + 1.22874e-3 * f**2 * u
                + 8.5282e-4 * f * u**2 - 1.99e-6 * f**2 * u**2)
    seco = (u < 13) & (f >= 80) & (f <= 112)
    completo = completo - np.where(
        seco, (13 - u) / 4 * np.sqrt(np.maximum(17 - np.abs(f - 95), 0) / 17), 0)
    umido = (u > 85) & (f >= 80) & (f <= 87)
    completo = completo + np.where(umido, (u - 85) / 10 * (87 - f) / 5, 0)
    hi = np.where((simples + f) / 2 >= 80, completo, (simples + f) / 2)
    return np.minimum((hi - 32) * 5 / 9, INDICE_MAXIMO)


def classificar_risco(indice):
    """Nível de risco térmico para um índice de calor (°C)."""
    return [nome for limite, nome in NIVEIS_DE_RISCO if indice >= limite][-1]

"""Recomendações: cada ação é testada no gêmeo digital antes de ser sugerida.

Em vez de um texto fixo para cada situação, o sistema simula todas as combinações de ações
e indica a menor que leva ao menor risco possível.
"""

from dataclasses import dataclass
from itertools import combinations

from climate_twin.cenarios import simular
from climate_twin.instalacao import GALPAO, OPERACAO_NORMAL, RISCOS

GANHO_MINIMO = 0.5  # °C de sensação térmica: abaixo disso a ação não compensa


@dataclass(frozen=True)
class Acao:
    nome: str
    instrucao: str
    campo: str      # campo de Operacao que a ação altera
    valor: float


ACOES = (
    Acao("Ventilação mecânica", "ligar os exaustores (5 m³/s)", "ventilacao_mecanica", 5.0),
    Acao("Redução de carga", "adiar o uso de metade das máquinas", "fator_carga", 0.5),
    Acao("Sombreamento", "cobrir o telhado (corta 50% do sol)", "fator_sol", 0.5),
)


@dataclass
class Avaliacao:
    acoes: tuple
    resultado: object   # cenarios.Resultado
    ganho: float        # queda no pico de sensação térmica (°C)

    @property
    def nome(self):
        return " + ".join(a.nome for a in self.acoes)


@dataclass
class Recomendacao:
    nivel: str               # risco sem nenhuma ação
    titulo: str
    texto: str
    escolhida: Avaliacao | None
    avaliacoes: list


def _aplicar(operacao, acoes):
    return operacao.com(**{a.campo: a.valor for a in acoes})


def avaliar_acoes(ctx, mudancas=None, operacao=OPERACAO_NORMAL, instalacao=GALPAO):
    """Simula toda combinação das ações ainda não adotadas, das menores para as maiores."""
    base = simular(ctx, mudancas, operacao, instalacao)
    livres = [a for a in ACOES
              if getattr(operacao, a.campo) == getattr(OPERACAO_NORMAL, a.campo)]
    avaliacoes = []
    for tamanho in range(1, len(livres) + 1):
        for acoes in combinations(livres, tamanho):
            r = simular(ctx, mudancas, _aplicar(operacao, acoes), instalacao)
            avaliacoes.append(Avaliacao(
                acoes, r, float(base.pico["indice_calor"] - r.pico["indice_calor"])))
    return base, avaliacoes


def recomendar(ctx, mudancas=None, operacao=OPERACAO_NORMAL, instalacao=GALPAO):
    """Escolhe a menor combinação de ações que atinge o menor risco possível."""
    base, avaliacoes = avaliar_acoes(ctx, mudancas, operacao, instalacao)
    pico = base.pico
    quando = f"{pico['instante']:%H:%M}"

    if base.risco == RISCOS[0]:
        return Recomendacao(
            base.risco, "Nenhuma ação necessária",
            f"A sensação térmica interna chega a no máximo {pico['indice_calor']:.1f} °C "
            f"({quando}), dentro da faixa de risco baixo.", None, avaliacoes)

    uteis = [a for a in avaliacoes if a.ganho >= GANHO_MINIMO]
    if not uteis:
        return Recomendacao(
            base.risco, "Proteger as pessoas",
            f"A sensação térmica chega a {pico['indice_calor']:.1f} °C às {quando} e nenhuma "
            "ação disponível no galpão muda isso de forma relevante. Programe pausas, "
            "hidratação e tarefas leves nesse período.", None, avaliacoes)

    menor_risco = min(RISCOS.index(a.resultado.risco) for a in uteis)
    if menor_risco < RISCOS.index(base.risco):
        candidatas = [a for a in uteis if RISCOS.index(a.resultado.risco) == menor_risco]
    else:  # nenhuma muda o nível: fica com a melhor ação isolada
        candidatas = uteis
    menor_tamanho = min(len(a.acoes) for a in candidatas)
    escolhida = max((a for a in candidatas if len(a.acoes) == menor_tamanho),
                    key=lambda a: a.ganho)

    depois = escolhida.resultado
    instrucao = " e ".join(a.instrucao for a in escolhida.acoes)
    efeito = (f"o risco cai de {base.risco} para {depois.risco}"
              if depois.risco != base.risco
              else f"o risco continua {base.risco}, então programe também pausas e hidratação")
    texto = (f"Até as {quando}: {instrucao}. No gêmeo digital, o pico de sensação térmica cai "
             f"de {pico['indice_calor']:.1f} para {depois.pico['indice_calor']:.1f} °C e {efeito}.")
    return Recomendacao(base.risco, escolhida.nome, texto, escolhida, avaliacoes)

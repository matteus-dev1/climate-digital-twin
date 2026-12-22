"""Treina os modelos e resume previsão, anomalias e recomendação no terminal.

Uso:
    python -m climate_twin.ml                               # métricas e pior dia
    python -m climate_twin.ml --dia 2026-03-31              # anomalias de um dia
    python -m climate_twin.ml --instante "2026-03-01 12:00" # recomendação para um momento
    python -m climate_twin.ml --ao-vivo                     # recomendação para agora
"""

import argparse
import sys

import pandas as pd

from climate_twin.cenarios import montar_contexto, simular
from climate_twin.collector import ErroDeColeta, baixar_recentes
from climate_twin.ml.anomalies import agrupar_eventos, testar_falhas
from climate_twin.ml.insights import dia_com_mais_anomalias, filtrar_periodo, montar_insights
from climate_twin.ml.pipeline import ao_vivo, treinar
from climate_twin.recomendacoes import recomendar
from climate_twin.situacao import gerar_insights


def data(texto):
    """Data inválida vira erro do argparse, sem traceback."""
    try:
        return pd.Timestamp(texto)
    except ValueError:
        raise argparse.ArgumentTypeError(f"data inválida: {texto!r} (use AAAA-MM-DD)")


def mostrar_metricas(pacote):
    print("\nTEMPERATURA: erro médio absoluto no teste (°C)")
    print(pacote.temperatura.metricas.round(2).to_string())
    print("\nUMIDADE: erro médio absoluto no teste (pontos percentuais)")
    print(pacote.umidade.metricas.round(2).to_string())
    c = pacote.chuva
    print(f"\nCHUVA: Brier {c.brier:.3f} (referência {c.brier_referencia:.3f})")
    print("\nDETECTOR: fração das horas sinalizadas com o sensor desviado")
    print(testar_falhas(pacote.deteccao).round(3).to_string())


def mostrar_anomalias(pacote, dia):
    insights = montar_insights(pacote)
    eventos = agrupar_eventos(insights["instante"])
    print(f"\nANOMALIAS NO TESTE: {len(insights)} | eventos com horas seguidas: {len(eventos)}")
    if insights.empty:
        return
    dia = dia_com_mais_anomalias(insights) if dia is None else dia.normalize()
    do_dia = filtrar_periodo(insights, dia, dia)
    print(f"{dia:%d/%m/%Y}: {len(do_dia)} anomalia(s)")
    for a in do_dia.itertuples():
        print(f"  [{a.severidade}] {a.frase}")


def mostrar_instante(pacote, instante):
    ctx = montar_contexto(pacote, instante)
    print(f"\nSITUAÇÃO EM {instante:%d/%m/%Y %H:%M}")
    for pergunta, frases in gerar_insights(pacote, ctx, simular(ctx)).items():
        print(f"  {pergunta}")
        for frase in frases:
            print(f"    - {frase}")
    r = recomendar(ctx)
    print(f"  Recomendação: {r.titulo}\n    {r.texto}")


def main():
    # No Windows, a saída redirecionada usa cp1252, que não tem caracteres como "→"
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m climate_twin.ml", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dia", type=data, help="dia das anomalias (AAAA-MM-DD)")
    parser.add_argument("--instante", type=data, help="momento a analisar")
    parser.add_argument("--ao-vivo", action="store_true", help="busca e analisa as condições atuais")
    args = parser.parse_args()

    print("Treinando os modelos (cerca de 20 segundos)...")
    pacote = treinar()
    if args.ao_vivo:
        try:
            atual = ao_vivo(pacote, *baixar_recentes())
        except ErroDeColeta as erro:
            raise SystemExit(str(erro))
        mostrar_instante(atual, atual.df.index[-1])
    elif args.instante is not None:
        if not pacote.inicio_teste <= args.instante <= pacote.df.index[-1]:
            parser.error(f"--instante precisa estar entre {pacote.inicio_teste} e {pacote.df.index[-1]}")
        mostrar_instante(pacote, args.instante.floor("h"))
    else:
        mostrar_metricas(pacote)
        mostrar_anomalias(pacote, args.dia)


if __name__ == "__main__":
    main()

"""Sensor virtual: transmite as leituras do CSV uma por vez, como se chegassem em tempo real."""

import argparse
import sys
import time

from climate_twin.config import ID_SENSOR
from climate_twin.data import carregar_serie


def transmitir(df, pausa=0.0):
    """Gera (instante, leitura) para cada linha, esperando `pausa` segundos entre elas."""
    for i, (instante, leitura) in enumerate(df.iterrows()):
        if i and pausa:
            time.sleep(pausa)
        yield instante, leitura.to_dict()


def argumentos(prog, descricao, n_padrao):
    """Opções comuns aos programas de terminal que consomem o sensor."""
    parser = argparse.ArgumentParser(prog=prog, description=descricao)
    parser.add_argument("--inicio", help="primeira leitura (AAAA-MM-DD ou 'AAAA-MM-DD HH:MM')")
    parser.add_argument("-n", type=int, default=n_padrao, help="quantidade de leituras")
    parser.add_argument("--pausa", type=float, default=1.0, help="segundos entre leituras")
    return parser.parse_args()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = argumentos("python -m climate_twin.sensor", "Sensor virtual.", 5)
    df = carregar_serie().loc[args.inicio:].head(args.n)

    for instante, x in transmitir(df, args.pausa):
        print(f"{ID_SENSOR} | {instante:%Y-%m-%d %H:%M} | {x['temperature']:.1f} °C | "
              f"{x['humidity']:.0f} % | {x['pressure']:.1f} hPa | "
              f"{x['wind_speed']:.1f} km/h a {x['wind_direction']:.0f}° | "
              f"{x['precipitation']:.1f} mm | {x['solar_radiation']:.0f} W/m²", flush=True)
    print(f"\n[{ID_SENSOR}] {len(df)} leituras enviadas.")


if __name__ == "__main__":
    main()

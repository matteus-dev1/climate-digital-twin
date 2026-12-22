"""Desenho da instalação em SVG, refletindo o estado atual do gêmeo."""

import base64
import math
import random

from estilo import NIVEIS, TINTA, TINTA_SECUNDARIA

LARGURA, ALTURA, CHAO = 640, 340, 285


def _ceu(hora, solar):
    if 6 <= hora < 18:
        # O sol percorre um arco de leste a oeste; o brilho segue a radiação medida
        angulo = math.pi * (hora - 5.5) / 12.5
        x, y = 320 - 270 * math.cos(angulo), 150 - 105 * math.sin(angulo)
        brilho = 0.25 + 0.75 * min(solar / 900, 1)
        astro = (f'<circle cx="{x:.0f}" cy="{y:.0f}" r="38" fill="#f2a600" opacity="{0.18 * brilho:.2f}"/>'
                 f'<circle cx="{x:.0f}" cy="{y:.0f}" r="20" fill="#f2a600" opacity="{brilho:.2f}"/>')
        return "#1d3a5c", "#141d29", astro
    estrelas = random.Random(7)
    pontos = "".join(
        f'<circle cx="{estrelas.randint(10, 630)}" cy="{estrelas.randint(10, 130)}" r="1" '
        f'fill="{TINTA}" opacity="0.5"/>' for _ in range(35))
    lua = '<circle cx="545" cy="55" r="17" fill="#cfd6df"/><circle cx="553" cy="50" r="15" fill="#10151f"/>'
    return "#10151f", "#0d1016", pontos + lua


def _vento(velocidade):
    """Linhas que atravessam a cena; mais vento, mais linhas e mais rápidas."""
    if velocidade < 1:
        return ""
    duracao = max(1.2, 40 / velocidade)
    linhas = []
    for i in range(min(8, 2 + int(velocidade / 4))):
        y = 95 + (i * 47) % 170
        linhas.append(
            f'<path d="M0 {y} q18 -7 36 0 t36 0" fill="none" stroke="{TINTA}" stroke-width="1.5" '
            f'stroke-linecap="round" opacity="0.4" transform="translate({(i * 83) % 560} 0)">'
            f'<animateTransform attributeName="transform" type="translate" from="660 0" to="-90 0" '
            f'dur="{duracao:.1f}s" begin="-{i * duracao / 8:.1f}s" repeatCount="indefinite"/></path>')
    return "".join(linhas)


def _chuva(mm):
    if mm < 0.1:
        return ""
    sorteio, gotas = random.Random(3), []
    for _ in range(min(70, 15 + int(mm * 12))):
        x, y = sorteio.randint(0, LARGURA), sorteio.randint(0, CHAO - 20)
        gotas.append(
            f'<line x1="{x}" y1="{y}" x2="{x - 3}" y2="{y + 11}" stroke="#84b9f3" stroke-width="1.3" '
            f'opacity="0.6"><animateTransform attributeName="transform" type="translate" '
            f'from="0 -{y + 15}" to="0 {CHAO - y}" dur="0.8s" begin="-{sorteio.random():.2f}s" '
            f'repeatCount="indefinite"/></line>')
    return "".join(gotas)


def _exaustor(ligado):
    giro = ('<animateTransform attributeName="transform" type="rotate" from="0" to="360" '
            'dur="0.7s" repeatCount="indefinite"/>' if ligado else "")
    pas = "".join(f'<ellipse cx="0" cy="-8" rx="3.5" ry="8" transform="rotate({a})"/>'
                  for a in (0, 120, 240))
    return (f'<g transform="translate(455 210)"><circle r="19" fill="#0b0b0b" stroke="#474747" '
            f'stroke-width="2"/><g fill="{TINTA if ligado else "#5a5a5a"}">{giro}{pas}</g></g>')


def desenhar(estado, ventilacao_ligada=False):
    """Imagem da instalação em HTML. A cor do interior indica o risco térmico."""
    x, cor = estado.leitura, NIVEIS[estado.risco][0]
    topo, base, astro = _ceu(estado.instante.hour, x["solar_radiation"])
    descricao = (f"Galpão a {estado.temperatura_interna:.1f} graus por dentro, com risco "
                 f"{estado.risco.lower()}; {x['temperature']:.1f} graus do lado de fora.")

    def texto(px, py, conteudo, tamanho, tinta=TINTA, peso=400, ancora="middle"):
        return (f'<text x="{px}" y="{py}" font-size="{tamanho}" fill="{tinta}" font-weight="{peso}" '
                f'text-anchor="{ancora}">{conteudo}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LARGURA} {ALTURA}"
     font-family="system-ui, 'Segoe UI', sans-serif">
  <defs>
    <linearGradient id="ceu" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{topo}"/><stop offset="1" stop-color="{base}"/>
    </linearGradient>
  </defs>
  <rect width="{LARGURA}" height="{ALTURA}" fill="url(#ceu)"/>
  {astro}{_vento(x["wind_speed"])}{_chuva(x["precipitation"])}
  <rect y="{CHAO}" width="{LARGURA}" height="{ALTURA - CHAO}" fill="#1f2421"/>
  <rect x="150" y="150" width="340" height="135" fill="#22262b"/>
  <rect x="150" y="150" width="340" height="135" fill="{cor}" opacity="0.16"/>
  <polygon points="132,152 320,98 508,152" fill="#3a4048"/>
  <rect x="150" y="150" width="340" height="135" fill="none" stroke="{cor}" stroke-width="2"/>
  <rect x="162" y="229" width="36" height="56" fill="#0f1113"/>
  {_exaustor(ventilacao_ligada)}
  {texto(320, 137, "ENV-01", 13, TINTA_SECUNDARIA, 600)}
  {texto(320, 214, f"{estado.temperatura_interna:.1f} °C", 40, TINTA, 700)}
  {texto(320, 238, f"dentro do galpão · {estado.umidade_interna:.0f}% de umidade", 13, "#c9c9c9")}
  {texto(320, 262, f"sensação {estado.indice_calor:.1f} °C · risco {estado.risco}", 14, TINTA, 600)}
  {texto(20, 318, f"Fora: {x['temperature']:.1f} °C · {x['humidity']:.0f}%", 14, TINTA, 600, "start")}
  {texto(620, 318, f"Vento {x['wind_speed']:.0f} km/h · Sol {x['solar_radiation']:.0f} W/m²", 14, TINTA, 600, "end")}
</svg>"""
    # O st.html remove tags <svg>; como imagem, o desenho e as animações passam
    dados = base64.b64encode(svg.encode()).decode()
    return (f'<img src="data:image/svg+xml;base64,{dados}" alt="{descricao}" '
            'style="width:100%;border-radius:10px;display:block">')

# -*- coding: utf-8 -*-
"""
Simulação de Eventos Discretos (SED) do fluxo logístico e fiscal de expedição
de madeira da Tucano Florestal (Apiaí, Barra do Chapéu e Nova Campina - SP).

Entidade dinâmica : Caminhão Florestal (carga), disciplina FIFO.
Etapas            : 1) Carregamento -> 2) Solicitação de NF (atraso sem recurso)
                    -> 3) Emissão da NF-e + subnotas (faturista) -> 4) Expedição.
Bibliotecas       : simpy, numpy, pandas, scipy.stats, matplotlib.
Execução          : python simulacao_tucano_florestal.py   (100% autocontido)

Decisões metodológicas importantes
----------------------------------
* Distribuições triangulares seguem a notação TRIA(mínimo, moda, máximo) e são
  convertidas para random.triangular(low=mín, high=máx, mode=moda). A chamada
  literal random.triangular(14.0, 18.0, 23.0) interpretaria 23 como a moda e
  18 como o máximo (moda fora do intervalo), o que distorceria o modelo.
* Fim de turno em t = 480 min com corte rígido. Caminhões ainda em fila ou em
  atendimento nesse instante são contabilizados (não são descartados):
    - Ocupação  = tempo ocupado até 480 min / (capacidade x 480). O tempo
      ocupado de cada atendimento é truncado em 480, então o denominador não
      é distorcido.
    - Espera na fila da NF e lead time dos caminhões não concluídos entram
      com o tempo observado até 480 min (dado censurado à direita), para não
      subestimar a congestão por "sobrevivência". Isso pode ser desligado
      com INCLUIR_CENSURADOS = False.
    - Tamanho médio da fila = (soma de todas as esperas, inclusive as
      parciais) / 480. Isso é exatamente a integral no tempo do nº de
      veículos na fila (Lei de Little aplicada ao intervalo [0, 480]).
* Números aleatórios comuns: cada caminhão traz todos os seus tempos
  pré-sorteados com semente própria e as chegadas dependem só da semente da
  replicação. Assim, os 4 cenários enfrentam exatamente a mesma demanda e o
  mesmo clima em cada replicação, e as diferenças entre cenários refletem as
  intervenções e não ruído amostral.
"""

import random
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # só grava arquivos .png (sem abrir janelas)
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import simpy
from scipy import stats

# =============================================================================
# 1. PARÂMETROS GLOBAIS (todos embutidos; nenhuma planilha externa)
# =============================================================================
DURACAO_TURNO = 480.0        # minutos (8 h contínuas)
N_REPLICACOES = 30           # replicações independentes por cenário
SEMENTE_BASE = 2026          # reprodutibilidade (replicação r usa SEMENTE_BASE + r)
NIVEL_CONFIANCA = 0.95

CAP_CARREGAMENTO = 3         # equipes/EPS atuando simultaneamente
CAP_EXPEDICAO = 1            # posto de expedição

P_CHUVA = 0.45               # fração de dias com precipitação >= 5 mm/dia
FATOR_CHUVA = 1.20           # +20% no tempo de carregamento em dia chuvoso

MEDIA_ATRASO_INTERNET = 4.5  # min, EXP (média) - instabilidade de sinal no campo
P_RETRABALHO_MANUAL = 0.15   # fluxo manual via WhatsApp (CC-e / reentrada fiscal)
P_RETRABALHO_APP = 0.015     # app offline-first com validação dos 8 campos

# Tempos de processo (min). TRIA = (mínimo, moda, máximo); UNIF = (mínimo, máximo)
TEMPOS_PADRAO = {
    "carreg": (14.0, 18.0, 23.0),     # TRIA  - Etapa 1 (carregamento)
    "inspetor": (2.0, 4.0),           # UNIF  - Etapa 2 (coleta manual dos 8 dados)
    "nf_manual": (2.0, 3.0, 4.5),     # TRIA  - Etapa 3 (emissão da NF-e)
    "subnota": (1.8, 3.2),            # UNIF  - Etapa 3 (grupo da fazenda + subnotas no App)
    "solic_app": (1.0, 1.5),          # UNIF  - Etapa 2 (solicitação direta no app)
    "nf_app": (1.8, 2.5, 3.5),        # TRIA  - Etapa 3 (NF-e + subnota integradas)
    "retrabalho": (14.0, 24.0),       # UNIF  - Etapa 3 (CC-e / reentrada fiscal)
    "expedicao": (1.8, 2.5, 4.0),     # TRIA  - Etapa 4 (conferência e liberação)
}
TEMPOS = dict(TEMPOS_PADRAO)         # valores em uso (o painel pode alterá-los)

INCLUIR_CENSURADOS = True    # ver nota no cabeçalho
USAR_VIRGULA = True          # formato brasileiro nas tabelas e gráficos

# Regimes de chegada (intervalo médio entre chegadas, exponencial, em min)
REGIMES = {
    "Normal": 28.0,          # 17,2 cargas/dia (média realizada)
    "Pico": 10.4,            # 46 cargas/dia (dia crítico)
}
ROTULO_REGIME = {
    "Normal": "Regime Normal (17,2 cargas/dia)",
    "Pico": "Regime de Pico (46 cargas/dia)",
}

# Mix real de atributos dos caminhões
ORIGENS = (["Fazenda América do Sul", "Alegre do Rio Claro", "Pinhalzinho P&M", "Butiatuba"],
           [78.0, 8.4, 7.8, 5.8])
SORTIMENTOS = (["08-18", "25-34", "18-25"], [63.4, 21.4, 15.2])
ESPECIES = (["Pinus spp", "Eucalipto spp"], [90.6, 9.4])
CLIENTES = (["Klingele", "Mercado"], [70.6, 29.4])


@dataclass
class Cenario:
    nome: str
    rotulo_grafico: str
    n_faturistas: int
    app_offline: bool


CENARIOS = [
    Cenario("Base (As-Is)", "Base\n(As-Is)", 1, False),
    Cenario("Cenário 1 (2 faturistas)", "Cenário 1\n(2 faturistas)", 2, False),
    Cenario("Cenário 2 (App offline-first)", "Cenário 2\n(App offline-first)", 1, True),
    Cenario("Cenário 3 (App + 2 faturistas)", "Cenário 3\n(App + 2 faturistas)", 2, True),
]


# =============================================================================
# 2. ENTIDADE E GERAÇÃO DE DEMANDA / TEMPOS
# =============================================================================
@dataclass
class Caminhao:
    idx: int
    t_chegada: float
    origem: str
    sortimento: str
    especie: str
    cliente: str
    # Tempos pré-sorteados (números aleatórios comuns entre cenários), em min
    d_carreg: float
    d_inspetor: float
    d_internet: float
    d_nf_manual: float
    d_subnota_manual: float
    d_solic_app: float
    d_nf_app: float
    u_erro: float            # uniforme(0,1) comparada à prob. de retrabalho
    d_retrabalho: float
    d_expedicao: float
    # Marcas de tempo registradas durante a simulação
    t_nf_solic: Optional[float] = None
    t_nf_inicio: Optional[float] = None
    t_liberacao: Optional[float] = None
    retrabalho: bool = False


def tria(rng, minimo, moda, maximo):
    """TRIA(mín, moda, máx) -> random.triangular(low, high, mode)."""
    return rng.triangular(minimo, maximo, moda)


def sorteia_tempos(semente_caminhao):
    """Sorteia, numa ordem fixa, todos os tempos que o caminhão pode usar."""
    r = random.Random(semente_caminhao)
    T = TEMPOS
    return dict(
        d_carreg=tria(r, *T["carreg"]),                          # Etapa 1
        d_inspetor=r.uniform(*T["inspetor"]),                    # Etapa 2 (manual)
        d_internet=r.expovariate(1.0 / MEDIA_ATRASO_INTERNET),   # Etapa 2 (manual)
        d_nf_manual=tria(r, *T["nf_manual"]),                    # Etapa 3 (manual)
        d_subnota_manual=r.uniform(*T["subnota"]),               # Etapa 3 (manual)
        d_solic_app=r.uniform(*T["solic_app"]),                  # Etapa 2 (app)
        d_nf_app=tria(r, *T["nf_app"]),                          # Etapa 3 (app)
        u_erro=r.random(),                                       # Etapa 3 (erro?)
        d_retrabalho=r.uniform(*T["retrabalho"]),                # Etapa 3 (CC-e)
        d_expedicao=tria(r, *T["expedicao"]),                    # Etapa 4
    )


def gera_demanda(semente, media_chegada):
    """Gera o clima do dia e a lista de caminhões que chegam em [0, 480).
    Depende apenas da semente e do regime, então é idêntica entre cenários."""
    rng = random.Random(semente)
    chuva = rng.random() < P_CHUVA
    caminhoes, t, i = [], 0.0, 0
    while True:
        t += rng.expovariate(1.0 / media_chegada)
        if t >= DURACAO_TURNO:
            break
        caminhoes.append(Caminhao(
            idx=i, t_chegada=t,
            origem=rng.choices(*ORIGENS)[0],
            sortimento=rng.choices(*SORTIMENTOS)[0],
            especie=rng.choices(*ESPECIES)[0],
            cliente=rng.choices(*CLIENTES)[0],
            **sorteia_tempos(semente * 100_000 + i)))
        i += 1
    return chuva, caminhoes


# =============================================================================
# 3. MODELO SimPy DE UM TURNO
# =============================================================================
def simula_turno(cen, media_chegada, semente):
    env = simpy.Environment()
    carreg = simpy.Resource(env, capacity=CAP_CARREGAMENTO)    # FIFO
    faturista = simpy.Resource(env, capacity=cen.n_faturistas)  # FIFO
    expedicao = simpy.Resource(env, capacity=CAP_EXPEDICAO)    # FIFO

    chuva, caminhoes = gera_demanda(semente, media_chegada)
    ocupado = {"carreg": 0.0, "fat": 0.0, "exp": 0.0}  # min-recurso ocupados
    contador = {"retrabalhos": 0}

    def registra_uso(recurso, duracao):
        # Atendimento que ultrapassa o fim do turno é truncado em 480 min.
        ocupado[recurso] += min(duracao, DURACAO_TURNO - env.now)

    def fluxo(c):
        yield env.timeout(c.t_chegada)

        # ETAPA 1 - Carregamento (EPS), efeito da chuva sobre o tempo
        with carreg.request() as req:
            yield req
            dur = c.d_carreg * (FATOR_CHUVA if chuva else 1.0)
            registra_uso("carreg", dur)
            yield env.timeout(dur)

        # ETAPA 2 - Solicitação de NF (atraso, sem recurso fixo)
        if cen.app_offline:   # app offline-first: 8 campos validados, sem esperar sinal
            yield env.timeout(c.d_solic_app)
        else:                 # coleta manual + WhatsApp com instabilidade de internet
            yield env.timeout(c.d_inspetor + c.d_internet)

        # ETAPA 3 - Emissão da NF-e e subnotas (faturista)
        c.t_nf_solic = env.now
        with faturista.request() as req:
            yield req
            c.t_nf_inicio = env.now
            p_erro = P_RETRABALHO_APP if cen.app_offline else P_RETRABALHO_MANUAL
            c.retrabalho = c.u_erro < p_erro
            if cen.app_offline:
                dur = c.d_nf_app                       # NF-e + subnota integradas
            else:
                dur = c.d_nf_manual + c.d_subnota_manual  # NF-e + grupo/App manual
            if c.retrabalho:
                dur += c.d_retrabalho                  # CC-e / reentrada fiscal
                contador["retrabalhos"] += 1
            registra_uso("fat", dur)
            yield env.timeout(dur)

        # ETAPA 4 - Controle de expedição
        with expedicao.request() as req:
            yield req
            registra_uso("exp", c.d_expedicao)
            yield env.timeout(c.d_expedicao)
        c.t_liberacao = env.now

    for c in caminhoes:
        env.process(fluxo(c))
    env.run(until=DURACAO_TURNO)   # corte rígido no fim do turno

    # ---- Indicadores do turno -------------------------------------------------
    H = DURACAO_TURNO
    esperas_exatas, esperas_reportadas = [], []
    for c in caminhoes:
        if c.t_nf_solic is None:           # ainda não chegou à fila da NF
            continue
        if c.t_nf_inicio is not None:      # já iniciou atendimento
            w = c.t_nf_inicio - c.t_nf_solic
            esperas_exatas.append(w)
            esperas_reportadas.append(w)
        else:                              # ainda na fila às 480 min (censurado)
            w = H - c.t_nf_solic
            esperas_exatas.append(w)
            if INCLUIR_CENSURADOS:
                esperas_reportadas.append(w)

    lead_times = []
    for c in caminhoes:
        if c.t_liberacao is not None:
            lead_times.append(c.t_liberacao - c.t_chegada)
        elif INCLUIR_CENSURADOS:
            lead_times.append(H - c.t_chegada)

    return {
        "chegadas": len(caminhoes),
        "occ_carreg": 100.0 * ocupado["carreg"] / (CAP_CARREGAMENTO * H),
        "occ_fat": 100.0 * ocupado["fat"] / (cen.n_faturistas * H),
        "occ_exp": 100.0 * ocupado["exp"] / (CAP_EXPEDICAO * H),
        "espera_nf": np.mean(esperas_reportadas) if esperas_reportadas else np.nan,
        "fila_nf": sum(esperas_exatas) / H,   # integral exata de Lq(t) / H
        "lead_time": np.mean(lead_times) if lead_times else np.nan,
        "liberadas": sum(c.t_liberacao is not None for c in caminhoes),
        "retrabalhos": contador["retrabalhos"],
    }


# =============================================================================
# 4. ESTATÍSTICA E FORMATAÇÃO
# =============================================================================
def media_ic95(valores):
    """Média e meia-amplitude do IC 95% (t de Student) entre replicações."""
    x = np.asarray(pd.Series(valores).dropna(), dtype=float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    if n == 1:
        return float(x[0]), np.nan
    meia = stats.t.ppf(0.5 + NIVEL_CONFIANCA / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(meia)


def fmt(x, casas=2):
    s = f"{x:.{casas}f}"
    return s.replace(".", ",") if USAR_VIRGULA else s


def fmt_ic(m, h):
    return f"{fmt(m)} ± {fmt(h)}"


def roda_replicacoes(cen, media_chegada):
    linhas = [simula_turno(cen, media_chegada, SEMENTE_BASE + r)
              for r in range(N_REPLICACOES)]
    return pd.DataFrame(linhas)


# =============================================================================
# 5. VERIFICAÇÃO DA GERAÇÃO DE DEMANDA (apoio à validação do modelo)
# =============================================================================
def verifica_demanda():
    print("=" * 100)
    print("VERIFICAÇÃO DA GERAÇÃO DE DEMANDA (%d replicações)" % N_REPLICACOES)
    print("=" * 100)
    for regime, media in REGIMES.items():
        todas, chuvosos = [], 0
        for r in range(N_REPLICACOES):
            chuva, cams = gera_demanda(SEMENTE_BASE + r, media)
            todas.append(cams)
            chuvosos += chuva
        n = [len(c) for c in todas]
        planos = [c for lista in todas for c in lista]
        print(f"\n{ROTULO_REGIME[regime]}: cargas/dia esperadas = "
              f"{fmt(DURACAO_TURNO / media, 1)} | simuladas (média) = {fmt(np.mean(n), 1)} "
              f"| dias com chuva = {chuvosos}/{N_REPLICACOES}")
        for nome, atributo, (cats, pesos) in [("Sortimento", "sortimento", SORTIMENTOS),
                                              ("Espécie", "especie", ESPECIES),
                                              ("Cliente", "cliente", CLIENTES),
                                              ("Origem", "origem", ORIGENS)]:
            obs = pd.Series([getattr(c, atributo) for c in planos]).value_counts(normalize=True) * 100
            txt = " | ".join(f"{k}: {fmt(obs.get(k, 0.0), 1)}% (alvo {fmt(p, 1)}%)"
                             for k, p in zip(cats, pesos))
            print(f"  {nome:<11}: {txt}")
    print()


# =============================================================================
# 6. EXECUÇÃO DOS EXPERIMENTOS E TABELAS
# =============================================================================
def executa_experimentos():
    resultados = {}   # (regime, nome_cenario) -> dict de (média, meia-IC) por indicador
    tabelas = {}
    reducoes = {}
    for regime, media in REGIMES.items():
        linhas = []
        for cen in CENARIOS:
            df = roda_replicacoes(cen, media)
            r = {k: media_ic95(df[k]) for k in df.columns}
            resultados[(regime, cen.nome)] = r
            linhas.append({
                "Cenário": cen.nome,
                "Ocupação Carregamento (%)": fmt(r["occ_carreg"][0]),
                "Ocupação Faturista (%)": fmt(r["occ_fat"][0]),
                "Ocupação Expedição (%)": fmt(r["occ_exp"][0]),
                "Espera Fila NF (min) [Média ± IC95%]": fmt_ic(*r["espera_nf"]),
                "Tamanho Médio Fila NF (veículos)": fmt(r["fila_nf"][0]),
                "Lead Time Total (min) [Média ± IC95%]": fmt_ic(*r["lead_time"]),
                "Cargas Liberadas/Turno": fmt(r["liberadas"][0]),
                "Retrabalhos/CC-e (média/turno)": fmt(r["retrabalhos"][0]),
            })
        tabelas[regime] = pd.DataFrame(linhas)

        base = resultados[(regime, CENARIOS[0].nome)]
        red = []
        for cen in CENARIOS[1:]:
            r = resultados[(regime, cen.nome)]
            red.append({
                "Cenário": cen.nome,
                "Redução Espera Fila NF (%)": fmt(100 * (1 - r["espera_nf"][0] / base["espera_nf"][0])),
                "Redução Lead Time Total (%)": fmt(100 * (1 - r["lead_time"][0] / base["lead_time"][0])),
            })
        reducoes[regime] = pd.DataFrame(red)
    return resultados, tabelas, reducoes


def imprime_tabelas(tabelas, reducoes):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    titulos = {"Normal": "TABELA 1 - Resultados no Regime Normal (17,2 cargas/dia)",
               "Pico": "TABELA 2 - Resultados no Regime de Pico (46 cargas/dia)"}
    for regime in REGIMES:
        print("=" * 100)
        print(titulos[regime])
        print("=" * 100)
        print(tabelas[regime].to_string(index=False))
        print("\nReduções percentuais em relação ao Cenário Base:")
        print(reducoes[regime].to_string(index=False))
        print()
    nota = ("Médias de %d replicações (turno de %d min); IC 95%% pela distribuição t de Student. "
            % (N_REPLICACOES, DURACAO_TURNO))
    if INCLUIR_CENSURADOS:
        nota += ("Espera e lead time incluem, com o tempo observado até o fim do turno, "
                 "os veículos ainda em fila ou em atendimento aos %d min." % DURACAO_TURNO)
    print(nota)


# =============================================================================
# 7. GRÁFICOS (PNG, 300 DPI, fundo branco, sem título interno: o título
#    e a fonte vão no texto do relatório, conforme a ABNT)
# =============================================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
CORES = ["#3C3C3C", "#7A7A7A", "#B0B0B0", "#E0E0E0"]   # legíveis também em P&B
HACHURAS = ["", "//", "xx", ".."]
FORMATA_EIXO = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",") if USAR_VIRGULA else f"{v:g}")


def _salva(fig, arquivo):
    fig.savefig(arquivo, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Gráfico salvo: {arquivo}")


def grafico_ocupacao_base(resultados):
    recursos = [("Carregamento", "occ_carreg"), ("Faturista", "occ_fat"), ("Expedição", "occ_exp")]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor="white")
    x, larg = np.arange(len(recursos)), 0.36
    for k, regime in enumerate(["Normal", "Pico"]):
        r = resultados[(regime, CENARIOS[0].nome)]
        medias = [r[ch][0] for _, ch in recursos]
        meias = [r[ch][1] for _, ch in recursos]
        pos = x + (k - 0.5) * larg
        ax.bar(pos, medias, larg, yerr=meias, capsize=3, color=(CORES[1], CORES[3])[k],
               edgecolor="black", hatch=("", "//")[k], linewidth=0.8,
               error_kw={"elinewidth": 0.9}, label=ROTULO_REGIME[regime])
        for xi, m, h in zip(pos, medias, meias):
            ax.text(xi, m + h + 1.5, fmt(m, 1) + "%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in recursos])
    ax.set_ylabel("Taxa de ocupação (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(FORMATA_EIXO)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="gray")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    _salva(fig, "grafico_1_ocupacao_base.png")


def _grafico_barras_cenarios(resultados, chave, ylabel, arquivo, casas=1):
    medias = [resultados[("Pico", c.nome)][chave][0] for c in CENARIOS]
    meias = [resultados[("Pico", c.nome)][chave][1] for c in CENARIOS]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor="white")
    x = np.arange(len(CENARIOS))
    ax.bar(x, medias, 0.6, yerr=meias, capsize=4, color=CORES, edgecolor="black",
           linewidth=0.8, error_kw={"elinewidth": 0.9})
    for patch, h in zip(ax.patches, HACHURAS):
        patch.set_hatch(h)
    topo = max(m + h for m, h in zip(medias, meias))
    for xi, m, h in zip(x, medias, meias):
        ax.text(xi, m + h + 0.015 * topo, fmt(m, casas), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([c.rotulo_grafico for c in CENARIOS])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, topo * 1.12)
    ax.yaxis.set_major_formatter(FORMATA_EIXO)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="gray")
    ax.set_axisbelow(True)
    _salva(fig, arquivo)


def gera_graficos(resultados):
    grafico_ocupacao_base(resultados)
    _grafico_barras_cenarios(resultados, "espera_nf",
                             "Tempo médio de espera na fila da NF-e (min)",
                             "grafico_2_comparacao_fila_nf.png", casas=2)
    _grafico_barras_cenarios(resultados, "lead_time",
                             "Lead time total no sistema (min)",
                             "grafico_3_comparacao_lead_time.png")


# =============================================================================
# 8. PROGRAMA PRINCIPAL
# =============================================================================
if __name__ == "__main__":
    verifica_demanda()
    resultados, tabelas, reducoes = executa_experimentos()
    imprime_tabelas(tabelas, reducoes)
    gera_graficos(resultados)

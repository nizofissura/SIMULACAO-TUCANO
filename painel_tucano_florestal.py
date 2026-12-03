# -*- coding: utf-8 -*-
"""
Painel interativo (Streamlit) da simulação de NF-e da Tucano Florestal.

Como executar (com o ambiente do Anaconda ativo):
    pip install streamlit            # uma única vez
    streamlit run painel_tucano_florestal.py

Este arquivo precisa estar na MESMA pasta de simulacao_tucano_florestal.py.
O painel não reimplementa o modelo: ele altera os parâmetros do script
original, roda as replicações e mostra os resultados em cartões, gráficos e
tabelas. Tudo o que está na barra lateral pode ser editado.
"""

import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import simulacao_tucano_florestal as sim

NOMES = ["Base (As-Is)", "Cenário 1 (Ampliação)",
         "Cenário 2 (App offline-first)", "Cenário 3 (App + Ampliação)"]
ROTULOS = ["Base", "Cenário 1", "Cenário 2", "Cenário 3"]
USA_APP = [False, False, True, True]
FAT_PADRAO = [1, 2, 1, 2]

CORES_CEN = ["#455A64", "#F9A825", "#2E7D32", "#1565C0"]
RECURSOS = [("Carregamento", "occ_carreg", "#90A4AE"),
            ("Faturista", "occ_fat", "#C62828"),
            ("Expedição", "occ_exp", "#5C6BC0")]

CSS = """
<style>
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.08);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    padding: 12px 16px;
}
</style>
"""


# =============================================================================
# CÁLCULO (com cache: só roda de novo quando algum parâmetro muda)
# =============================================================================
def monta_cenarios(faturistas):
    return [sim.Cenario(n, r, f, app)
            for n, r, f, app in zip(NOMES, ROTULOS, faturistas, USA_APP)]


@st.cache_data(show_spinner="Rodando as replicações...")
def executa(p):
    """Aplica os parâmetros ao script original e roda os 4 cenários nos 2 regimes."""
    sim.DURACAO_TURNO = float(p["turno"])
    sim.N_REPLICACOES = int(p["n_rep"])
    sim.SEMENTE_BASE = int(p["semente"])
    sim.INCLUIR_CENSURADOS = bool(p["censurados"])
    sim.CAP_CARREGAMENTO = int(p["cap_carreg"])
    sim.CAP_EXPEDICAO = int(p["cap_exp"])
    sim.P_CHUVA = float(p["p_chuva"])
    sim.FATOR_CHUVA = float(p["fator_chuva"])
    sim.MEDIA_ATRASO_INTERNET = float(p["media_net"])
    sim.P_RETRABALHO_MANUAL = float(p["p_manual"])
    sim.P_RETRABALHO_APP = float(p["p_app"])
    sim.TEMPOS = {k: tuple(v) for k, v in p["tempos"].items()}

    cenarios = monta_cenarios(p["faturistas"])
    saida = {}
    for regime, media in (("Normal", p["int_normal"]), ("Pico", p["int_pico"])):
        saida[regime] = {c.nome: sim.roda_replicacoes(c, float(media)) for c in cenarios}
    return saida


def resume(dfs, cenarios):
    """Uma linha por cenário com a média e a meia-amplitude do IC 95% de cada indicador."""
    linhas = []
    for cen in cenarios:
        df = dfs[cen.nome]
        linha = {"Cenário": cen.nome, "Rótulo": cen.rotulo_grafico,
                 "Faturistas": cen.n_faturistas}
        for k in df.columns:
            m, h = sim.media_ic95(df[k])
            linha[k], linha[k + "_ic"] = m, h
        linhas.append(linha)
    return pd.DataFrame(linhas)


def reducao(base, valor):
    return 100.0 * (1.0 - valor / base) if base and base > 0 else float("nan")


def tabela_formatada(res):
    f = sim.fmt
    return pd.DataFrame({
        "Cenário": res["Cenário"],
        "Faturistas": res["Faturistas"],
        "Ocupação Carregamento (%)": res["occ_carreg"].map(f),
        "Ocupação Faturista (%)": res["occ_fat"].map(f),
        "Ocupação Expedição (%)": res["occ_exp"].map(f),
        "Espera Fila NF (min) [Média ± IC95%]":
            [sim.fmt_ic(m, h) for m, h in zip(res["espera_nf"], res["espera_nf_ic"])],
        "Tamanho Médio Fila NF (veículos)": res["fila_nf"].map(f),
        "Lead Time Total (min) [Média ± IC95%]":
            [sim.fmt_ic(m, h) for m, h in zip(res["lead_time"], res["lead_time_ic"])],
        "Cargas Liberadas/Turno": res["liberadas"].map(f),
        "Retrabalhos/CC-e (média/turno)": res["retrabalhos"].map(f),
    })


def tabela_reducoes(res):
    base = res.iloc[0]
    linhas = []
    for i in range(1, len(res)):
        r = res.iloc[i]
        linhas.append({
            "Cenário": r["Cenário"],
            "Redução Espera Fila NF (%)": sim.fmt(reducao(base["espera_nf"], r["espera_nf"])),
            "Redução Lead Time Total (%)": sim.fmt(reducao(base["lead_time"], r["lead_time"])),
        })
    return pd.DataFrame(linhas)


# =============================================================================
# GRÁFICOS (matplotlib)
# =============================================================================
def _estilo(ax, ylabel):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(sim.FORMATA_EIXO)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="gray")
    ax.set_axisbelow(True)


def graf_ocupacao_base(res_normal, res_pico):
    """Ocupação dos recursos no Base: Normal x Pico (gargalo)."""
    fig, ax = plt.subplots(figsize=(7, 4.4), facecolor="white")
    x, larg = np.arange(len(RECURSOS)), 0.36
    for k, (rotulo, res, cor) in enumerate([("Regime Normal", res_normal, "#B0BEC5"),
                                            ("Regime de Pico", res_pico, "#C62828")]):
        base = res.iloc[0]
        medias = [base[ch] for _, ch, _ in RECURSOS]
        meias = [base[ch + "_ic"] for _, ch, _ in RECURSOS]
        pos = x + (k - 0.5) * larg
        ax.bar(pos, medias, larg, yerr=meias, capsize=3, color=cor,
               edgecolor="white", label=rotulo)
        for xi, m, h in zip(pos, medias, meias):
            ax.text(xi, m + h + 1.5, sim.fmt(m, 1) + "%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _, _ in RECURSOS])
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="upper left")
    _estilo(ax, "Taxa de ocupação (%)")
    return fig


def graf_ocupacao_cenarios(res):
    """Ocupação dos 3 recursos em cada cenário (regime escolhido)."""
    fig, ax = plt.subplots(figsize=(7, 4.4), facecolor="white")
    x, larg = np.arange(len(res)), 0.26
    topo = 100.0
    for i, (nome, ch, cor) in enumerate(RECURSOS):
        pos = x + (i - 1) * larg
        ax.bar(pos, res[ch], larg, yerr=res[ch + "_ic"], capsize=2, color=cor,
               edgecolor="white", label=nome)
        for xi, m, h in zip(pos, res[ch], res[ch + "_ic"]):
            ax.text(xi, m + h + 1.2, sim.fmt(m, 0), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(res["Rótulo"])
    ax.set_ylim(0, topo * 1.1)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    _estilo(ax, "Taxa de ocupação (%)")
    return fig


def graf_barras_ic(res, chave, ylabel, casas=1):
    medias, meias = res[chave].to_numpy(), res[chave + "_ic"].fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.4), facecolor="white")
    x = np.arange(len(res))
    ax.bar(x, medias, 0.6, yerr=meias, capsize=4, color=CORES_CEN[:len(res)],
           edgecolor="white", error_kw={"elinewidth": 1.0})
    topo = max(float(np.max(medias + meias)), 1e-9)
    for xi, m, h in zip(x, medias, meias):
        ax.text(xi, m + h + 0.015 * topo, sim.fmt(m, casas), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(res["Rótulo"])
    ax.set_ylim(0, topo * 1.12)
    _estilo(ax, ylabel)
    return fig


def graf_variabilidade(dfs, cenarios, chave, ylabel):
    """Boxplot das 30 (ou N) replicações, com os pontos individuais."""
    dados = [dfs[c.nome][chave].dropna().to_numpy() for c in cenarios]
    fig, ax = plt.subplots(figsize=(7, 4.4), facecolor="white")
    caixas = ax.boxplot(dados, patch_artist=True, widths=0.5, showfliers=False,
                        medianprops={"color": "black"})
    rng = np.random.default_rng(0)
    for i, (caixa, y) in enumerate(zip(caixas["boxes"], dados), start=1):
        caixa.set_facecolor(CORES_CEN[i - 1])
        caixa.set_alpha(0.55)
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(y)), y, s=12, color="black", alpha=0.45)
    ax.set_xticks(range(1, len(cenarios) + 1))
    ax.set_xticklabels([c.rotulo_grafico for c in cenarios])
    _estilo(ax, ylabel)
    return fig


def png_300dpi(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, facecolor="white", bbox_inches="tight")
    return buf.getvalue()


def mostra(fig, arquivo, chave):
    st.pyplot(fig)
    st.download_button("⬇ Baixar PNG (300 DPI)", png_300dpi(fig), file_name=arquivo,
                       mime="image/png", key=chave)
    plt.close(fig)


# =============================================================================
# BARRA LATERAL: PARÂMETROS
# =============================================================================
def entrada_tria(rotulo, chave, padrao):
    st.caption(rotulo + "  (TRIA: mín, moda, máx)")
    c1, c2, c3 = st.columns(3)
    a = c1.number_input("mín", min_value=0.0, value=float(padrao[0]), step=0.1,
                        format="%.2f", key=chave + "_a")
    m = c2.number_input("moda", min_value=0.0, value=float(padrao[1]), step=0.1,
                        format="%.2f", key=chave + "_m")
    b = c3.number_input("máx", min_value=0.0, value=float(padrao[2]), step=0.1,
                        format="%.2f", key=chave + "_b")
    return (a, m, b)


def entrada_unif(rotulo, chave, padrao):
    st.caption(rotulo + "  (UNIF: mín, máx)")
    c1, c2 = st.columns(2)
    a = c1.number_input("mín", min_value=0.0, value=float(padrao[0]), step=0.1,
                        format="%.2f", key=chave + "_a")
    b = c2.number_input("máx", min_value=0.0, value=float(padrao[1]), step=0.1,
                        format="%.2f", key=chave + "_b")
    return (a, b)


def painel_parametros():
    T = sim.TEMPOS_PADRAO
    with st.sidebar:
        st.header("⚙️ Parâmetros")
        st.caption("Edite os campos e clique em **Rodar simulação**.")
        with st.form("form_parametros"):
            with st.expander("Simulação", expanded=True):
                turno = st.number_input("Duração do turno (min)", 60, 1440, 480, 30)
                n_rep = st.slider("Replicações por cenário", 5, 100, 30)
                semente = st.number_input("Semente base", 0, 1000000, 2026)
                censurados = st.checkbox("Incluir veículos não concluídos no fim do turno", True)
            with st.expander("Demanda (chegadas de caminhões)"):
                int_normal = st.number_input("Intervalo médio, Regime Normal (min)",
                                             1.0, 240.0, 28.0, 0.5)
                int_pico = st.number_input("Intervalo médio, Regime de Pico (min)",
                                           1.0, 240.0, 10.4, 0.1)
            with st.expander("Recursos"):
                cap_carreg = st.number_input("Equipes de carregamento", 1, 10, 3)
                cap_exp = st.number_input("Postos de expedição", 1, 5, 1)
                st.caption("Faturistas por cenário")
                faturistas = [int(st.number_input(n, 1, 6, d, key="fat_" + str(i)))
                              for i, (n, d) in enumerate(zip(NOMES, FAT_PADRAO))]
            with st.expander("Clima"):
                p_chuva = st.slider("Dias com chuva ≥ 5 mm (%)", 0, 100, 45)
                acresc = st.slider("Aumento do TEMPO de carregamento em dia chuvoso (%) (carregamento mais lento)", 0, 100, 20)
            with st.expander("Internet e retrabalho"):
                media_net = st.number_input("Atraso médio de internet no campo (min)",
                                            0.1, 60.0, 4.5, 0.1)
                p_manual = st.slider("Retrabalho / CC-e, fluxo manual (%)", 0.0, 50.0, 15.0, 0.5)
                p_app = st.slider("Retrabalho / CC-e, app offline-first (%)", 0.0, 50.0, 1.5, 0.5)
            with st.expander("Tempos de processo (min)"):
                tempos = {
                    "carreg": entrada_tria("Carregamento", "carreg", T["carreg"]),
                    "inspetor": entrada_unif("Coleta manual dos 8 dados", "inspetor", T["inspetor"]),
                    "nf_manual": entrada_tria("Emissão da NF-e (manual)", "nf_manual", T["nf_manual"]),
                    "subnota": entrada_unif("Grupo da fazenda + subnotas (manual)", "subnota", T["subnota"]),
                    "solic_app": entrada_unif("Solicitação no app", "solic_app", T["solic_app"]),
                    "nf_app": entrada_tria("NF-e + subnota (app)", "nf_app", T["nf_app"]),
                    "retrabalho": entrada_unif("Retrabalho / CC-e", "retrabalho", T["retrabalho"]),
                    "expedicao": entrada_tria("Expedição", "expedicao", T["expedicao"]),
                }
            st.form_submit_button("▶ Rodar simulação", type="primary")

    return {
        "turno": turno, "n_rep": n_rep, "semente": semente, "censurados": censurados,
        "int_normal": int_normal, "int_pico": int_pico,
        "cap_carreg": cap_carreg, "cap_exp": cap_exp, "faturistas": faturistas,
        "p_chuva": p_chuva / 100.0, "fator_chuva": 1.0 + acresc / 100.0,
        "media_net": media_net, "p_manual": p_manual / 100.0, "p_app": p_app / 100.0,
        "tempos": tempos,
    }


def valida_tempos(tempos):
    erros = []
    for chave, v in tempos.items():
        if len(v) == 3 and not (v[0] <= v[1] <= v[2]):
            erros.append(f"{chave}: precisa valer mín ≤ moda ≤ máx (atual: {v})")
        if len(v) == 2 and v[0] > v[1]:
            erros.append(f"{chave}: precisa valer mín ≤ máx (atual: {v})")
    return erros


# =============================================================================
# PÁGINA PRINCIPAL
# =============================================================================
TEXTO_MODELO = """
**Entidade:** caminhão florestal, em fila FIFO nas quatro etapas.

1. **Carregamento** (equipes em paralelo): tempo triangular, com acréscimo em dias de chuva.
2. **Solicitação de NF** (sem recurso fixo): no fluxo manual, coleta dos 8 dados + atraso
   de internet (exponencial) para enviar o WhatsApp; no app offline-first, solicitação direta.
3. **Emissão da NF-e e subnotas** (faturista): emissão, envio no grupo da fazenda e
   preenchimento das subnotas; uma fração das cargas exige retrabalho (CC-e / reentrada fiscal).
4. **Controle de expedição** (posto): conferência final e liberação.

**Como o fim do turno é tratado:** corte rígido aos 480 min (ou à duração escolhida).
A ocupação usa o tempo ocupado até o corte; veículos ainda em fila ou em atendimento
entram com o tempo observado até o corte (desligue na barra lateral para ver apenas os
concluídos). O tamanho médio da fila é a integral exata do número de veículos na fila.

**Mesma demanda nos 4 cenários:** em cada replicação, chegadas, clima e tempos sorteados são
idênticos entre os cenários; as diferenças vêm das intervenções, não do acaso.

**Onde alterar o que não está na barra lateral:** abra a aba *Código*; a estrutura das
etapas está em `simula_turno` e as regras de cada cenário em `CENARIOS` / `monta_cenarios`.
"""


def main():
    st.set_page_config(page_title="Tucano Florestal | Simulação de NF-e",
                       page_icon="🌲", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("🌲 Simulação de Eventos Discretos: emissão e expedição de NF-e")
    st.caption("Tucano Florestal · Equipe 2 · Python + SimPy")

    p = painel_parametros()
    erros = valida_tempos(p["tempos"])
    if erros:
        st.error("Corrija os tempos de processo na barra lateral:\n\n- " + "\n- ".join(erros))
        st.stop()

    dfs = executa(p)
    cenarios = monta_cenarios(p["faturistas"])
    res = {regime: resume(dfs[regime], cenarios) for regime in ("Normal", "Pico")}

    regime = st.radio(
        "Regime de demanda",
        ["Normal", "Pico"], index=1, horizontal=True,
        format_func=lambda r: (f"Normal (≈ {sim.fmt(p['turno'] / p['int_normal'], 1)} cargas/turno)"
                               if r == "Normal"
                               else f"Pico (≈ {sim.fmt(p['turno'] / p['int_pico'], 1)} cargas/turno)"))
    r = res[regime]
    base = r.iloc[0]

    abas = st.tabs(["📊 Visão geral", "🎯 Gargalo (Base)", "⏱️ Fila e lead time",
                    "🎲 Variabilidade", "📋 Tabelas", "🧾 Código", "ℹ️ Sobre o modelo"])

    # ---- Visão geral ----------------------------------------------------------
    with abas[0]:
        i_melhor = int(r["lead_time"].astype(float).idxmin())
        melhor = r.iloc[i_melhor]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ocupação do faturista (Base)", sim.fmt(base["occ_fat"], 1) + "%")
        c2.metric("Espera na fila da NF (Base)", sim.fmt(base["espera_nf"], 1) + " min")
        c3.metric("Lead time (Base)", sim.fmt(base["lead_time"], 1) + " min")
        delta = None
        if i_melhor != 0:
            delta = f"{-reducao(base['lead_time'], melhor['lead_time']):+.1f}% vs Base"
        c4.metric(f"Menor lead time: {melhor['Rótulo']}",
                  sim.fmt(melhor["lead_time"], 1) + " min", delta, delta_color="inverse")

        ocupacoes = {nome: base[ch] for nome, ch, _ in RECURSOS}
        mais_carregado = max(ocupacoes, key=ocupacoes.get)
        st.info(f"No cenário Base, o recurso mais carregado é **{mais_carregado}** "
                f"({sim.fmt(ocupacoes[mais_carregado], 1)}% de ocupação).")

        esq, dir_ = st.columns([3, 2])
        with esq:
            st.subheader("Ocupação dos recursos por cenário")
            mostra(graf_ocupacao_cenarios(r), f"ocupacao_cenarios_{regime.lower()}.png", "dl_ocup")
        with dir_:
            st.subheader("Reduções em relação ao Base")
            st.dataframe(tabela_reducoes(r), hide_index=True)

    # ---- Gargalo ----------------------------------------------------------------
    with abas[1]:
        st.subheader("Ocupação dos recursos no cenário Base: Normal x Pico")
        mostra(graf_ocupacao_base(res["Normal"], res["Pico"]), "grafico_1_ocupacao_base.png", "dl_g1")
        st.caption("O recurso com a maior ocupação, e que cresce mais do regime Normal para o "
                   "de Pico, é o candidato a gargalo.")

    # ---- Fila e lead time ------------------------------------------------------
    with abas[2]:
        esq, dir_ = st.columns(2)
        with esq:
            st.subheader("Espera na fila da NF-e (min)")
            mostra(graf_barras_ic(r, "espera_nf", "Tempo médio de espera na fila da NF-e (min)", 2),
                   f"grafico_2_fila_nf_{regime.lower()}.png", "dl_g2")
        with dir_:
            st.subheader("Lead time total (min)")
            mostra(graf_barras_ic(r, "lead_time", "Lead time total no sistema (min)", 1),
                   f"grafico_3_lead_time_{regime.lower()}.png", "dl_g3")
        st.caption("Barras de erro: IC 95% (t de Student) entre as replicações.")

    # ---- Variabilidade ----------------------------------------------------------
    with abas[3]:
        esq, dir_ = st.columns(2)
        with esq:
            st.subheader("Lead time por replicação")
            mostra(graf_variabilidade(dfs[regime], cenarios, "lead_time", "Lead time médio do turno (min)"),
                   f"variabilidade_lead_time_{regime.lower()}.png", "dl_v1")
        with dir_:
            st.subheader("Espera na fila da NF por replicação")
            mostra(graf_variabilidade(dfs[regime], cenarios, "espera_nf", "Espera média na fila da NF (min)"),
                   f"variabilidade_espera_nf_{regime.lower()}.png", "dl_v2")
        st.caption("Cada ponto é uma replicação (um turno simulado); a caixa mostra mediana e quartis.")

    # ---- Tabelas ----------------------------------------------------------------
    with abas[4]:
        for nome_regime in ("Normal", "Pico"):
            st.subheader(f"Regime {nome_regime}")
            tab = tabela_formatada(res[nome_regime])
            st.dataframe(tab, hide_index=True)
            st.download_button(f"⬇ Baixar tabela ({nome_regime}) em CSV",
                               tab.to_csv(index=False, sep=";").encode("utf-8-sig"),
                               file_name=f"tabela_{nome_regime.lower()}.csv", mime="text/csv",
                               key="csv_" + nome_regime)
        st.caption(f"Médias de {p['n_rep']} replicações; IC 95% pela distribuição t de Student.")

    # ---- Código -----------------------------------------------------------------
    with abas[5]:
        caminho = sim.__file__
        with open(caminho, encoding="utf-8") as f:
            codigo = f.read()
        st.write(f"Código do modelo: `{os.path.basename(caminho)}`")
        st.download_button("⬇ Baixar o código (.py)", codigo.encode("utf-8"),
                           file_name=os.path.basename(caminho), mime="text/x-python", key="dl_code")
        st.code(codigo, language="python")

    # ---- Sobre ------------------------------------------------------------------
    with abas[6]:
        st.markdown(TEXTO_MODELO)


if __name__ == "__main__":
    main()

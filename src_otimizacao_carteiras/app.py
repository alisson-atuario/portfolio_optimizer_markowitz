# app.py — Dashboard Streamlit interativo
# Otimizador de Portfólio: Markowitz vs ML-Restrito
#
# Como executar:
#   pip install streamlit plotly yfinance scipy scikit-learn pandas numpy
#   streamlit run app.py
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster import hierarchy
from sklearn.manifold import MDS

from models import settings
from models.clustering import calcular_distancia, clusterizar, knn_ativo
from models.monte_carlo import simular_portfolios
from models.optimize import otimizar_baseline, otimizar_ml
from src_otimizacao_carteiras.data import preparar_dados

# ─────────────────────────────────────────────────────────────────────────────
# Configuração da página
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Otimizador de Portfólio — Markowitz + ML",
    page_icon=":material/finance_mode:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {font-size: 1.5rem;}
    .small-muted {color: #888; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Configurações
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title(":material/settings: Configurações")

run_btn = st.sidebar.button(":material/rocket:  Rodar pipeline", type="primary", use_container_width=True)

with st.sidebar.expander(":material/box:  Universo de ativos", expanded=True):
    tickers_str = st.text_area(
        "Tickers (separados por vírgula)",
        value=", ".join(settings.DEFAULT_TICKERS),
        height=100,
        help="Ex.: AAPL, MSFT, GOOGL, JPM, ...",
    )
    tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]

with st.sidebar.expander(":material/calendar_month:  Janela histórica", expanded=True):
    start = st.date_input("Início", value=pd.to_datetime(settings.DEFAULT_START))
    end = st.date_input("Fim", value=pd.to_datetime(settings.DEFAULT_END))

with st.sidebar.expander(":material/attach_money:  Otimização", expanded=True):
    rf = st.slider(
        "Taxa livre de risco (anual)", 0.0, 0.15,
        float(settings.RISK_FREE_RATE), step=0.005, format="%.3f",
    )
    limite_cluster = st.slider(
        "Limite por cluster", 0.10, 1.0,
        float(settings.LIMITE_CLUSTER), step=0.05,
        help="Peso máximo agregado permitido por cluster",
    )

with st.sidebar.expander(":material/genetics:  Clusterização", expanded=True):
    metodo_distancia = st.selectbox(
        "Métrica de distância",
        options=["pearson", "spearman", "mutual_info"],
        index=["pearson", "spearman", "mutual_info"].index(settings.METODO_DISTANCIA),
    )
    n_clusters = st.slider(
        "Número de clusters", 2, max(2, len(tickers) - 1),
        int(settings.N_CLUSTERS),
    )

with st.sidebar.expander(":material/casino:  Monte Carlo", expanded=True):
    n_sim = st.slider("Número de simulações", 500, 20000, int(settings.N_SIM), step=500)
    horizonte = st.slider("Horizonte (dias úteis)", 21, 504, int(settings.HORIZONTE), step=21)
    alpha = st.slider("α (VaR/CVaR)", 0.01, 0.20, float(settings.ALPHA), step=0.01)

st.sidebar.divider()
st.sidebar.markdown("### :material/alternate_email: Contato")
st.sidebar.markdown(
    """
- :material/link: [LinkedIn](https://www.linkedin.com/in/alisson-ursulino-a746471a4)
- :material/work: [Portfolio](https://alisson-atuario.github.io/)
- :material/stacked_email: [Email](mailto:alisson.atuario@gmail.com)
- :material/nest_heat_link_gen_3: [Instagram](https://www.instagram.com/atualisson/)
"""
)

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline cacheado
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def rodar_pipeline(tickers, start, end, rf, metodo_distancia, n_clusters,
                   limite_cluster, n_sim, horizonte, alpha):
    precos, retornos = preparar_dados(tickers, str(start), str(end))
    tickers_v = list(retornos.columns)

    w_b, sharpe_b, mu, sigma, vol = otimizar_baseline(retornos, rf)
    D = calcular_distancia(retornos, metodo=metodo_distancia)
    clusters, Z = clusterizar(D, n_clusters)
    w_ml, sharpe_ml = otimizar_ml(retornos, clusters, rf, limite_cluster)
    mc = simular_portfolios(mu, sigma, w_b, w_ml, n_sim, horizonte, alpha)

    return {
        "precos": precos, "retornos": retornos, "tickers": tickers_v,
        "w_b": w_b, "w_ml": w_ml, "sharpe_b": sharpe_b, "sharpe_ml": sharpe_ml,
        "mu": mu, "sigma": sigma, "vol": vol,
        "D": D, "clusters": clusters, "Z": Z, "mc": mc,
        "rf": rf, "limite_cluster": limite_cluster, "alpha": alpha,
    }

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.title(":material/finance_mode: Otimizador de Portfólio — Markowitz vs ML-Restrito")
st.caption(
    "Pipeline completo: download de dados → Markowitz baseline → clusterização hierárquica → "
    "otimização restrita por cluster → simulação Monte Carlo com VaR/CVaR."
)

if not run_btn and "resultado" not in st.session_state:
    st.info(":material/keyboard_double_arrow_left: Configure os parâmetros na barra lateral e clique em **Rodar pipeline** para começar.")
    st.stop()

if run_btn:
    with st.spinner("Rodando pipeline (download, otimização, Monte Carlo)..."):
        st.session_state["resultado"] = rodar_pipeline(
            tuple(tickers), start, end, rf, metodo_distancia, n_clusters,
            limite_cluster, n_sim, horizonte, alpha,
        )

R = st.session_state["resultado"]
tickers_v = R["tickers"]
w_b, w_ml = R["w_b"], R["w_ml"]
mc = R["mc"]
clusters = R["clusters"]

# ─────────────────────────────────────────────────────────────────────────────
# KPIs principais
# ─────────────────────────────────────────────────────────────────────────────
def _max_cluster(w, clusters):
    return max(w[clusters == c].sum() for c in np.unique(clusters))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sharpe Baseline", f"{R['sharpe_b']:.3f}")
c2.metric("Sharpe ML", f"{R['sharpe_ml']:.3f}",
          delta=f"{(R['sharpe_ml']-R['sharpe_b']):+.3f}")
c3.metric(f"VaR {1-R['alpha']:.0%} (ML)", f"{mc['var_ml']:.2%}",
          delta=f"{(mc['var_ml']-mc['var_baseline']):+.2%}", delta_color="inverse")
c4.metric(f"CVaR {1-R['alpha']:.0%} (ML)", f"{mc['cvar_ml']:.2%}",
          delta=f"{(mc['cvar_ml']-mc['cvar_baseline']):+.2%}", delta_color="inverse")
c5.metric("Max cluster (ML)", f"{_max_cluster(w_ml, clusters):.1%}",
          delta=f"{(_max_cluster(w_ml,clusters)-_max_cluster(w_b,clusters)):+.1%}",
          delta_color="inverse")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_carteiras, tab_cluster, tab_mc, tab_frontier, tab_dados = st.tabs(
    [":material/finance_mode: Carteiras", ":material/genetics: Clusters", ":material/casino: Monte Carlo", ":material/bar_chart: Fronteira Eficiente", ":material/folder:  Dados"]
)

# ── Carteiras ────────────────────────────────────────────────────────────────
with tab_carteiras:
    col1, col2 = st.columns([3, 2])

    with col1:
        df_w = pd.DataFrame({
            "Ativo": tickers_v,
            "Baseline": w_b,
            "ML-Restrito": w_ml,
            "Cluster": clusters,
        })
        df_long = df_w.melt(id_vars=["Ativo", "Cluster"],
                            value_vars=["Baseline", "ML-Restrito"],
                            var_name="Carteira", value_name="Peso")
        fig = px.bar(df_long, x="Ativo", y="Peso", color="Carteira",
                     barmode="group",
                     title="Pesos por ativo — Baseline vs ML-Restrito",
                     color_discrete_sequence=["#636EFA", "#EF553B"])
        fig.update_layout(yaxis_tickformat=".0%", height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Contribuição por cluster")
        df_cl = pd.DataFrame({
            "Cluster": [f"C{c}" for c in clusters],
            "Baseline": w_b,
            "ML-Restrito": w_ml,
        }).groupby("Cluster").sum().reset_index()
        df_cl_long = df_cl.melt(id_vars="Cluster", var_name="Carteira", value_name="Peso")
        fig2 = px.bar(df_cl_long, x="Cluster", y="Peso", color="Carteira",
                      barmode="group",
                      color_discrete_sequence=["#636EFA", "#EF553B"])
        fig2.add_hline(y=R["limite_cluster"], line_dash="dash", line_color="red",
                       annotation_text=f"Limite {R['limite_cluster']:.0%}")
        fig2.update_layout(yaxis_tickformat=".0%", height=420)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Tabela detalhada")
    df_show = df_w.copy()
    df_show["Baseline"] = (df_show["Baseline"] * 100).round(2)
    df_show["ML-Restrito"] = (df_show["ML-Restrito"] * 100).round(2)
    df_show = df_show.rename(columns={"Baseline": "Baseline %", "ML-Restrito": "ML %"})
    st.dataframe(df_show.sort_values("ML %", ascending=False),
                 use_container_width=True, hide_index=True)
    st.download_button("⬇️ Baixar pesos (CSV)",
                       data=df_show.to_csv(index=False).encode(),
                       file_name="pesos_carteiras.csv", mime="text/csv")

# ── Clusters ─────────────────────────────────────────────────────────────────
with tab_cluster:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Heatmap de distância")
        D_df = pd.DataFrame(R["D"], index=tickers_v, columns=tickers_v)
        fig = px.imshow(D_df, color_continuous_scale="Viridis", aspect="auto",
                        title=f"Distância ({metodo_distancia})")
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Dendrograma hierárquico")
        Z = R["Z"]
        ddata = hierarchy.dendrogram(Z, labels=tickers_v, no_plot=True)
        fig = go.Figure()
        for i, d in zip(ddata["icoord"], ddata["dcoord"]):
            fig.add_trace(go.Scatter(x=i, y=d, mode="lines",
                                     line=dict(color="#636EFA", width=1.5),
                                     showlegend=False, hoverinfo="skip"))
        fig.update_layout(
            title="Linkage (Ward)",
            xaxis=dict(tickmode="array",
                       tickvals=[5 + 10 * i for i in range(len(ddata["ivl"]))],
                       ticktext=ddata["ivl"], tickangle=-45),
            yaxis_title="Distância", height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔎 K-vizinhos mais próximos")
    col1, col2 = st.columns([1, 1])
    with col1:
        ativo = st.selectbox("Ativo", tickers_v)
        k = st.slider("k", 1, min(10, len(tickers_v) - 1), 3)
    with col2:
        vizinhos = knn_ativo(R["D"], tickers_v, ativo, k=k)
        df_v = pd.DataFrame(vizinhos, columns=["Vizinho", "Distância"])
        st.dataframe(df_v, hide_index=True, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)

    # MDS 2D dos clusters
    with col1:
        st.subheader("Clusters em 2D (MDS)")
        D_arr = np.asarray(R["D"])
        if D_arr.shape[0] >= 2:
            mds = MDS(n_components=2, dissimilarity="precomputed",
                      random_state=42, normalized_stress="auto")
            coords = mds.fit_transform(D_arr)
            df_mds = pd.DataFrame({
                "Dim 1": coords[:, 0], "Dim 2": coords[:, 1],
                "Ativo": tickers_v,
                "Cluster": [f"C{int(c)}" for c in clusters],
            })
            fig_mds = px.scatter(df_mds, x="Dim 1", y="Dim 2", color="Cluster",
                                 text="Ativo",
                                 color_discrete_sequence=px.colors.qualitative.Set2)
            fig_mds.update_traces(textposition="top center",
                                  marker=dict(size=14, line=dict(color="white", width=1)))
            fig_mds.update_layout(height=480)
            st.plotly_chart(fig_mds, use_container_width=True)

    # Correlação/Distância (ordenada pelo dendrograma)
    with col2:
        if metodo_distancia in ("pearson", "spearman"):
            st.subheader(f"Correlação {metodo_distancia.capitalize()} (ordenada)")
        else:
            st.subheader(f"Distância ({metodo_distancia}) ordenada")
        retornos = R["retornos"]
        Zlk = R["Z"]
        order = (hierarchy.leaves_list(Zlk)
                 if Zlk.shape[0] > 0 else np.arange(len(tickers_v)))
        tickers_ord = [tickers_v[i] for i in order]
        if metodo_distancia in ("pearson", "spearman"):
            corr = retornos.loc[:, tickers_ord].corr(method=metodo_distancia)
            fig_corr = px.imshow(
                corr,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
                title=f"Correlação {metodo_distancia} reordenada por linkage",
            )
        else:
            dist = pd.DataFrame(R["D"], index=tickers_v, columns=tickers_v).loc[tickers_ord, tickers_ord]
            fig_corr = px.imshow(
                dist,
                color_continuous_scale="Viridis",
                zmin=0,
                zmax=float(np.nanmax(dist.to_numpy())),
                aspect="auto",
                title=f"Distância ({metodo_distancia}) reordenada por linkage",
            )
        fig_corr.update_layout(height=480)
        st.plotly_chart(fig_corr, use_container_width=True)

    # Contribuição de risco por cluster
    st.subheader("Contribuição de risco por cluster (aprox.)")
    sigma_ann = retornos.loc[:, tickers_v].cov().to_numpy() * 252

    def _rc(sigma, w):
        w = np.asarray(w)
        var_p = float(w @ sigma @ w)
        if var_p <= 0:
            return np.zeros_like(w)
        return (w * (sigma @ w)) / var_p

    rc_b = _rc(sigma_ann, w_b)
    rc_ml = _rc(sigma_ann, w_ml)
    ids = np.unique(clusters)
    df_rc = pd.DataFrame({
        "Cluster": [f"C{int(c)}" for c in ids],
        "Baseline": [rc_b[clusters == c].sum() for c in ids],
        "ML-Restrito": [rc_ml[clusters == c].sum() for c in ids],
    })
    df_rc_long = df_rc.melt(id_vars="Cluster", var_name="Carteira", value_name="Risco")
    fig_rc = px.bar(df_rc_long, x="Cluster", y="Risco", color="Carteira",
                    barmode="group",
                    color_discrete_sequence=["#636EFA", "#EF553B"],
                    title="Fração do risco total absorvida por cluster")
    fig_rc.update_layout(yaxis_tickformat=".0%", height=400)
    st.plotly_chart(fig_rc, use_container_width=True)

# ── Monte Carlo ──────────────────────────────────────────────────────────────
with tab_mc:
    col1, col2 = st.columns(2)
    ret_b = mc["ret_baseline"]
    ret_ml = mc["ret_ml"]

    with col1:
        st.subheader(f"Distribuição de retornos ({horizonte} dias)")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=ret_b, name="Baseline", opacity=0.6,
                                   nbinsx=60, marker_color="#636EFA"))
        fig.add_trace(go.Histogram(x=ret_ml, name="ML-Restrito", opacity=0.6,
                                   nbinsx=60, marker_color="#EF553B"))
        fig.add_vline(x=mc["var_return_baseline"], line_dash="dash",
                      line_color="#636EFA",
                      annotation_text=f"VaR Baseline")
        fig.add_vline(x=mc["var_return_ml"], line_dash="dash",
                      line_color="#EF553B",
                      annotation_text=f"VaR ML")
        fig.update_layout(barmode="overlay", height=450,
                          xaxis_title="Retorno acumulado (log)",
                          yaxis_title="Frequência")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Boxplot comparativo")
        df_box = pd.DataFrame({
            "Retorno": np.concatenate([ret_b, ret_ml]),
            "Carteira": ["Baseline"] * len(ret_b) + ["ML-Restrito"] * len(ret_ml),
        })
        fig = px.box(df_box, x="Carteira", y="Retorno", color="Carteira",
                     color_discrete_sequence=["#636EFA", "#EF553B"], points=False)
        fig.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tabela de risco")
    conf = 1 - R["alpha"]
    df_risk = pd.DataFrame({
        "Métrica": ["Retorno médio", "Volatilidade",
                    f"VaR {conf:.0%} (perda)", f"CVaR {conf:.0%} (perda)",
                    "Pior cenário", "Melhor cenário"],
        "Baseline": [ret_b.mean(), ret_b.std(), mc["var_baseline"], mc["cvar_baseline"],
                     ret_b.min(), ret_b.max()],
        "ML-Restrito": [ret_ml.mean(), ret_ml.std(), mc["var_ml"], mc["cvar_ml"],
                        ret_ml.min(), ret_ml.max()],
    })
    df_risk["Baseline"] = df_risk["Baseline"].apply(lambda x: f"{x:.2%}")
    df_risk["ML-Restrito"] = df_risk["ML-Restrito"].apply(lambda x: f"{x:.2%}")
    st.dataframe(df_risk, hide_index=True, use_container_width=True)

# ── Fronteira Eficiente ──────────────────────────────────────────────────────
with tab_frontier:
    st.subheader("Fronteira Eficiente (Monte Carlo de pesos)")
    n_pf = st.slider("Portfólios amostrados", 500, 10000, 4000, step=500)

    rng = np.random.default_rng(42)
    mu, sigma = R["mu"], R["sigma"]
    n = len(mu)
    W = rng.dirichlet(np.ones(n), size=n_pf)
    rets = W @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, sigma, W))
    sharpe = (rets - R["rf"]) / np.where(vols == 0, np.nan, vols)

    vol_b = float(np.sqrt(w_b @ sigma @ w_b))
    ret_b_e = float(w_b @ mu)
    vol_ml = float(np.sqrt(w_ml @ sigma @ w_ml))
    ret_ml_e = float(w_ml @ mu)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=vols, y=rets, mode="markers",
                             marker=dict(color=sharpe, colorscale="Viridis",
                                         size=5, showscale=True,
                                         colorbar=dict(title="Sharpe", x=1.15,
                                                       xpad=10, len=0.85,
                                                       thickness=15)),
                             name="Amostras", hovertemplate="σ=%{x:.2%}<br>μ=%{y:.2%}"))
    fig.add_trace(go.Scatter(x=[vol_b], y=[ret_b_e], mode="markers+text",
                             marker=dict(color="#636EFA", size=18, symbol="star",
                                         line=dict(color="white", width=2)),
                             text=["Baseline"], textposition="top center",
                             name="Baseline"))
    fig.add_trace(go.Scatter(x=[vol_ml], y=[ret_ml_e], mode="markers+text",
                             marker=dict(color="#EF553B", size=18, symbol="star",
                                         line=dict(color="white", width=2)),
                             text=["ML-Restrito"], textposition="top center",
                             name="ML-Restrito"))
    fig.update_layout(height=550,
                      xaxis_title="Volatilidade anualizada",
                      yaxis_title="Retorno anualizado",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                      legend=dict(x=1.25, y=1, xanchor="left"),
                      margin=dict(r=180))
    st.plotly_chart(fig, use_container_width=True)

# ── Dados ────────────────────────────────────────────────────────────────────
with tab_dados:
    st.subheader("Preços (normalizados)")
    precos = R["precos"]
    precos_norm = precos / precos.iloc[0] * 100
    fig = px.line(precos_norm, title="Evolução dos ativos (base 100)")
    fig.update_layout(height=450, yaxis_title="Índice (base 100)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Matriz de correlação")
    if metodo_distancia in ("pearson", "spearman"):
        corr = R["retornos"].corr(method=metodo_distancia)
        title = f"Correlação ({metodo_distancia})"
        fig = px.imshow(
            corr,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            text_auto=".2f",
            title=title,
        )
    else:
        dist = pd.DataFrame(R["D"], index=tickers_v, columns=tickers_v)
        title = "Distância (mutual_info)"
        fig = px.imshow(
            dist,
            color_continuous_scale="Viridis",
            zmin=0,
            zmax=float(np.nanmax(dist.to_numpy())),
            aspect="auto",
            text_auto=".2f",
            title=title,
        )
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Retornos diários (primeiras linhas)"):
        st.dataframe(R["retornos"].head(50), use_container_width=True)
        st.download_button("⬇️ Baixar retornos (CSV)",
                           data=R["retornos"].to_csv().encode(),
                           file_name="retornos.csv", mime="text/csv")

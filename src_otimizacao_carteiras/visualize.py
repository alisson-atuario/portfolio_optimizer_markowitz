# visualize.py — Fase 5: gráficos comparativos

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from sklearn.manifold import MDS


def _cor_cluster(labels, n_clusters):
    cmap = plt.cm.get_cmap("tab10", n_clusters)
    return [cmap(int(c)) for c in labels]


def _serie_portfolio_log(retornos, w, tickers):
    r = retornos.loc[:, tickers].copy()
    s = r.to_numpy() @ np.asarray(w)
    return r.index, s


def _wealth_from_log_returns(log_returns):
    log_returns = np.asarray(log_returns)
    wealth = np.exp(np.cumsum(log_returns))
    wealth = wealth / wealth[0]
    return wealth


def _drawdown_from_wealth(wealth):
    wealth = np.asarray(wealth)
    peak = np.maximum.accumulate(wealth)
    return wealth / peak - 1.0


def _risk_contribuicoes(sigma, w):
    w = np.asarray(w)
    var_p = float(w @ sigma @ w)
    if var_p <= 0:
        return np.zeros_like(w)
    marginal = sigma @ w
    return (w * marginal) / var_p


def _parametros_markowitz(retornos):
    mu = retornos.mean().to_numpy() * 252
    sigma = retornos.cov().to_numpy() * 252
    return mu, sigma


def _amostrar_frontier(mu, sigma, rf, n_portfolios=4000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(mu)
    W = rng.dirichlet(np.ones(n), size=n_portfolios)
    rets = W @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, sigma, W))
    sharpe = (rets - rf) / np.where(vols == 0, np.nan, vols)
    return vols, rets, sharpe


def _cluster_mds(D, random_state=42):
    n = int(D.shape[0])
    if n < 2:
        return np.zeros((n, 2))
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=random_state)
    return mds.fit_transform(D)


def plotar_tudo(tickers, w_baseline, w_ml, clusters, Z_linkage, mc_results, output_path="resultado.png"):
    retornos = mc_results.get("retornos", None)
    limite_cluster = mc_results.get("limite_cluster", 0.35)
    alpha = mc_results.get("alpha", 0.05)
    conf = 1 - alpha
    rf = mc_results.get("rf", 0.0)
    D = mc_results.get("D", None)

    fig_exec = plt.figure(figsize=(18, 14))
    fig_exec.suptitle(
        "Painel Executivo — Markowitz vs ML-Restrito",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    gs_exec = gridspec.GridSpec(3, 2, figure=fig_exec, hspace=0.45, wspace=0.25)

    ax1 = fig_exec.add_subplot(gs_exec[0, 0])
    x = np.arange(len(tickers))
    width = 0.38
    cores = _cor_cluster(clusters, len(np.unique(clusters)))
    ax1.bar(x - width / 2, np.asarray(w_baseline) * 100, width, label="Baseline", color="steelblue", alpha=0.85)
    ax1.bar(x + width / 2, np.asarray(w_ml) * 100, width, label="ML-Restrito", color=cores, alpha=0.85)
    ax1.axhline(limite_cluster * 100, color="red", linestyle="--", linewidth=1, label=f"Limite {limite_cluster:.0%}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tickers, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Peso (%)")
    ax1.set_title("Alocação por Ativo")
    ax1.legend(fontsize=8)

    ax2 = fig_exec.add_subplot(gs_exec[0, 1])
    idx = None
    s_b = None
    s_ml = None
    wealth_b = None
    wealth_ml = None
    dd_b = None
    dd_ml = None
    if retornos is None:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "Retornos históricos não fornecidos", ha="center", va="center")
    else:
        idx, s_b = _serie_portfolio_log(retornos, w_baseline, tickers)
        _, s_ml = _serie_portfolio_log(retornos, w_ml, tickers)
        wealth_b = _wealth_from_log_returns(s_b)
        wealth_ml = _wealth_from_log_returns(s_ml)
        ax2.plot(idx, wealth_b, label="Baseline", color="steelblue")
        ax2.plot(idx, wealth_ml, label="ML-Restrito", color="darkorange")
        ax2.set_title("Crescimento do Portfólio (base 1.0)")
        ax2.set_ylabel("Wealth")
        ax2.legend(fontsize=8)

    ax3 = fig_exec.add_subplot(gs_exec[1, 0])
    if retornos is None or wealth_b is None or wealth_ml is None:
        ax3.axis("off")
        ax3.text(0.5, 0.5, "Retornos históricos não fornecidos", ha="center", va="center")
    else:
        dd_b = _drawdown_from_wealth(wealth_b)
        dd_ml = _drawdown_from_wealth(wealth_ml)
        ax3.plot(idx, dd_b, label="Baseline", color="steelblue")
        ax3.plot(idx, dd_ml, label="ML-Restrito", color="darkorange")
        ax3.set_title("Drawdown")
        ax3.set_ylabel("Drawdown")
        ax3.axhline(0, color="black", linewidth=0.8)
        ax3.legend(fontsize=8)

    ax4 = fig_exec.add_subplot(gs_exec[1, 1])
    if retornos is None or idx is None or s_b is None or s_ml is None:
        ax4.axis("off")
        ax4.text(0.5, 0.5, "Retornos históricos não fornecidos", ha="center", va="center")
    else:
        s_b_s = pd.Series(s_b, index=idx)
        s_ml_s = pd.Series(s_ml, index=idx)
        vol21_b = s_b_s.rolling(21).std() * np.sqrt(252)
        vol21_ml = s_ml_s.rolling(21).std() * np.sqrt(252)
        vol63_b = s_b_s.rolling(63).std() * np.sqrt(252)
        vol63_ml = s_ml_s.rolling(63).std() * np.sqrt(252)
        ax4.plot(vol21_b.index, vol21_b, label="Baseline (21d)", color="steelblue", alpha=0.65)
        ax4.plot(vol21_ml.index, vol21_ml, label="ML (21d)", color="darkorange", alpha=0.65)
        ax4.plot(vol63_b.index, vol63_b, label="Baseline (63d)", color="steelblue", linewidth=2.0)
        ax4.plot(vol63_ml.index, vol63_ml, label="ML (63d)", color="darkorange", linewidth=2.0)
        ax4.set_title("Volatilidade Rolling (anualizada)")
        ax4.set_ylabel("Vol")
        ax4.legend(fontsize=8)

    ax5 = fig_exec.add_subplot(gs_exec[2, 0])
    ret_b = np.sort(np.asarray(mc_results["ret_baseline"]))
    ret_ml = np.sort(np.asarray(mc_results["ret_ml"]))
    y_b = np.linspace(0, 1, ret_b.size, endpoint=False)
    y_ml = np.linspace(0, 1, ret_ml.size, endpoint=False)
    ax5.plot(ret_b, y_b, label="Baseline", color="steelblue")
    ax5.plot(ret_ml, y_ml, label="ML-Restrito", color="darkorange")
    var_ret_b = mc_results.get("var_return_baseline", np.percentile(ret_b, alpha * 100))
    var_ret_ml = mc_results.get("var_return_ml", np.percentile(ret_ml, alpha * 100))
    ax5.axvline(var_ret_b, color="steelblue", linestyle="--", lw=1.5, label=f"q{alpha:.0%} Baseline")
    ax5.axvline(var_ret_ml, color="darkorange", linestyle="--", lw=1.5, label=f"q{alpha:.0%} ML")
    ax5.set_title(f"CDF (Monte Carlo) — Cauda q{alpha:.0%}")
    ax5.set_xlabel("Retorno Acumulado (log)")
    ax5.set_ylabel("Probabilidade")
    ax5.legend(fontsize=8)

    ax6 = fig_exec.add_subplot(gs_exec[2, 1])
    ax6.axis("off")
    max_cluster_b = float(max(np.asarray(w_baseline)[clusters == c].sum() for c in np.unique(clusters)))
    max_cluster_ml = float(max(np.asarray(w_ml)[clusters == c].sum() for c in np.unique(clusters)))
    vol_mc_b = float(np.std(mc_results["ret_baseline"]))
    vol_mc_ml = float(np.std(mc_results["ret_ml"]))
    dd_min_b = float(np.min(dd_b)) if dd_b is not None else float("nan")
    dd_min_ml = float(np.min(dd_ml)) if dd_ml is not None else float("nan")
    tabela = ax6.table(
        cellText=[
            ["Volatilidade (MC)", f"{vol_mc_b:.4f}", f"{vol_mc_ml:.4f}"],
            ["Max Cluster Weight", f"{max_cluster_b:.2%}", f"{max_cluster_ml:.2%}"],
            [f"VaR {conf:.0%} (loss)", f"{mc_results['var_baseline']:.4f}", f"{mc_results['var_ml']:.4f}"],
            [f"CVaR {conf:.0%} (loss)", f"{mc_results['cvar_baseline']:.4f}", f"{mc_results['cvar_ml']:.4f}"],
            ["Max Drawdown", f"{dd_min_b:.2%}" if dd_b is not None else "—", f"{dd_min_ml:.2%}" if dd_ml is not None else "—"],
        ],
        colLabels=["Métrica", "Baseline", "ML-Restrito"],
        cellLoc="center",
        loc="center",
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(10)
    tabela.scale(1.2, 1.6)
    ax6.set_title("Resumo (Negócio)", pad=20)

    fig_diag = plt.figure(figsize=(18, 16))
    fig_diag.suptitle(
        "Painel Técnico — Diagnóstico",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    gs_diag = gridspec.GridSpec(3, 2, figure=fig_diag, hspace=0.45, wspace=0.30)

    axd1 = fig_diag.add_subplot(gs_diag[0, 0])
    n_clusters = len(np.unique(clusters))
    n_assets = len(tickers)
    color_threshold = None
    if Z_linkage.shape[0] > 0 and 1 < n_clusters <= n_assets:
        idx_thr = -(n_clusters - 1)
        if abs(idx_thr) <= Z_linkage.shape[0]:
            color_threshold = Z_linkage[idx_thr, 2]
    dendro_kwargs = {
        "Z": Z_linkage,
        "labels": tickers,
        "ax": axd1,
        "leaf_rotation": 45,
        "leaf_font_size": 8,
    }
    if color_threshold is not None:
        dendro_kwargs["color_threshold"] = color_threshold
    hierarchy.dendrogram(**dendro_kwargs)
    axd1.set_title("Dendrograma — Ward Linkage")
    axd1.set_ylabel("Distância")

    axd2 = fig_diag.add_subplot(gs_diag[0, 1])
    if D is None:
        if retornos is None:
            axd2.axis("off")
            axd2.text(0.5, 0.5, "Distância/retornos não fornecidos", ha="center", va="center")
        else:
            rho = retornos.loc[:, tickers].corr(method="spearman").to_numpy()
            D = np.sqrt(2 * (1 - np.clip(rho, -1, 1)))
            np.fill_diagonal(D, 0.0)
    if D is not None:
        coords = _cluster_mds(np.asarray(D))
        axd2.scatter(coords[:, 0], coords[:, 1], c=_cor_cluster(clusters, n_clusters), s=80, alpha=0.9)
        for i, t in enumerate(tickers):
            axd2.text(coords[i, 0], coords[i, 1], f" {t}", fontsize=8, va="center")
        axd2.set_title("Clusters em 2D (MDS)")
        axd2.set_xlabel("Dim 1")
        axd2.set_ylabel("Dim 2")

    axd3 = fig_diag.add_subplot(gs_diag[1, 0])
    if retornos is None:
        axd3.axis("off")
        axd3.text(0.5, 0.5, "Retornos históricos não fornecidos", ha="center", va="center")
    else:
        order = hierarchy.leaves_list(Z_linkage) if Z_linkage.shape[0] > 0 else np.arange(len(tickers))
        tickers_ord = [tickers[i] for i in order]
        corr = retornos.loc[:, tickers].corr(method="spearman").loc[tickers_ord, tickers_ord].to_numpy()
        im = axd3.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        axd3.set_xticks(np.arange(len(tickers_ord)))
        axd3.set_yticks(np.arange(len(tickers_ord)))
        axd3.set_xticklabels(tickers_ord, rotation=45, ha="right", fontsize=8)
        axd3.set_yticklabels(tickers_ord, fontsize=8)
        axd3.set_title("Correlação Spearman (ordenada)")
        fig_diag.colorbar(im, ax=axd3, fraction=0.046, pad=0.04)

    axd4 = fig_diag.add_subplot(gs_diag[1, 1])
    if retornos is None:
        axd4.axis("off")
        axd4.text(0.5, 0.5, "Retornos históricos não fornecidos", ha="center", va="center")
    else:
        mu, sigma = _parametros_markowitz(retornos.loc[:, tickers])
        vols, rets, sharpe = _amostrar_frontier(mu, sigma, rf)
        axd4.scatter(vols, rets, c=sharpe, cmap="viridis", s=8, alpha=0.65)
        vol_b = float(np.sqrt(np.asarray(w_baseline) @ sigma @ np.asarray(w_baseline)))
        ret_b = float(mu @ np.asarray(w_baseline))
        vol_ml = float(np.sqrt(np.asarray(w_ml) @ sigma @ np.asarray(w_ml)))
        ret_ml = float(mu @ np.asarray(w_ml))
        axd4.scatter([vol_b], [ret_b], color="steelblue", s=120, marker="o", edgecolor="black", label="Baseline")
        axd4.scatter([vol_ml], [ret_ml], color="darkorange", s=120, marker="^", edgecolor="black", label="ML-Restrito")
        axd4.set_title("Fronteira Eficiente (amostrada)")
        axd4.set_xlabel("Volatilidade anualizada")
        axd4.set_ylabel("Retorno anualizado")
        axd4.legend(fontsize=8)

    axd5 = fig_diag.add_subplot(gs_diag[2, 0])
    ret_b_mc = mc_results["ret_baseline"]
    ret_ml_mc = mc_results["ret_ml"]
    axd5.hist(ret_b_mc, bins=60, alpha=0.55, color="steelblue", label="Baseline", density=True)
    axd5.hist(ret_ml_mc, bins=60, alpha=0.55, color="darkorange", label="ML-Restrito", density=True)
    var_ret_b = mc_results.get("var_return_baseline", np.percentile(ret_b_mc, alpha * 100))
    var_ret_ml = mc_results.get("var_return_ml", np.percentile(ret_ml_mc, alpha * 100))
    axd5.axvline(var_ret_b, color="steelblue", linestyle="--", lw=1.5, label=f"q{alpha:.0%} Baseline={var_ret_b:.3f}")
    axd5.axvline(var_ret_ml, color="darkorange", linestyle="--", lw=1.5, label=f"q{alpha:.0%} ML={var_ret_ml:.3f}")
    axd5.set_xlabel("Retorno Acumulado (log)")
    axd5.set_ylabel("Densidade")
    axd5.set_title(f"Monte Carlo — Distribuição (VaR {conf:.0%} loss)")
    axd5.legend(fontsize=8)

    axd6 = fig_diag.add_subplot(gs_diag[2, 1])
    if retornos is None:
        axd6.axis("off")
        axd6.text(0.5, 0.5, "Retornos históricos não fornecidos", ha="center", va="center")
    else:
        sigma = retornos.loc[:, tickers].cov().to_numpy() * 252
        rc_b = _risk_contribuicoes(sigma, w_baseline)
        rc_ml = _risk_contribuicoes(sigma, w_ml)
        ids = np.unique(clusters)
        rc_cluster_b = np.array([rc_b[clusters == c].sum() for c in ids])
        rc_cluster_ml = np.array([rc_ml[clusters == c].sum() for c in ids])
        xx = np.arange(len(ids))
        bw = 0.35
        axd6.bar(xx - bw / 2, rc_cluster_b, bw, label="Baseline", color="steelblue", alpha=0.85)
        axd6.bar(xx + bw / 2, rc_cluster_ml, bw, label="ML-Restrito", color="darkorange", alpha=0.85)
        axd6.set_xticks(xx)
        axd6.set_xticklabels([f"C{int(c)}" for c in ids])
        axd6.set_title("Contribuição de Risco por Cluster (aprox.)")
        axd6.set_ylabel("Fração do risco")
        axd6.legend(fontsize=8)

    output_path = str(output_path)
    fig_exec.savefig(output_path, dpi=150, bbox_inches="tight")
    p = Path(output_path)
    diag_path = str(p.with_name(f"{p.stem}_diagnostico{p.suffix}"))
    fig_diag.savefig(diag_path, dpi=150, bbox_inches="tight")
    print(f"[viz] Painel executivo salvo em: {output_path}")
    print(f"[viz] Painel técnico salvo em: {diag_path}")
    return fig_exec

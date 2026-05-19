# clustering.py — Fase 2: matriz de distância + clusterização hierárquica

import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import KBinsDiscretizer


# ── Fase 2A: Matrizes de distância ───────────────────────────────────────────

def _distancia_pearson(retornos):
    """d_ij = √(2 × (1 - ρ_ij))  — método de Mantegna (1999)."""
    rho = retornos.corr().values
    rho = np.clip(rho, -1, 1)
    return np.sqrt(2 * (1 - rho))


def _distancia_spearman(retornos):
    """Mesma fórmula, mas usando correlação de Spearman (rank)."""
    rho = retornos.rank().corr().values
    rho = np.clip(rho, -1, 1)
    return np.sqrt(2 * (1 - rho))


def _distancia_mutual_info(retornos, n_bins=10):
    """
    Variation of Information (VI) como distância:
        MI  = H(X) + H(Y) - H(X, Y)
        VI  = H(X, Y) - MI
        d   = √(VI)
    Discretiza retornos em bins para estimar MI.
    """
    n = retornos.shape[1]
    D = np.zeros((n, n))

    # Discretiza cada série em n_bins
    kbd = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")
    ret_disc = kbd.fit_transform(retornos).astype(int)

    for i in range(n):
        for j in range(i + 1, n):
            mi = mutual_info_score(ret_disc[:, i], ret_disc[:, j])
            # Entropia marginal via histograma
            hi = _entropia(ret_disc[:, i], n_bins)
            hj = _entropia(ret_disc[:, j], n_bins)
            vi = hi + hj - 2 * mi   # VI = H(X)+H(Y) - 2·MI
            vi = max(vi, 0)          # garante não-negativo
            D[i, j] = D[j, i] = np.sqrt(vi)

    return D


def _entropia(x, n_bins):
    """Entropia de Shannon de um vetor discreto."""
    counts = np.bincount(x, minlength=n_bins)
    probs  = counts / counts.sum()
    probs  = probs[probs > 0]
    return -np.sum(probs * np.log(probs))


def calcular_distancia(retornos, metodo="pearson"):
    """
    Calcula a matriz de distância conforme o método escolhido.
    Opções: 'pearson', 'spearman', 'mutual_info'
    """
    metodos = {
        "pearson":     _distancia_pearson,
        "spearman":    _distancia_spearman,
        "mutual_info": _distancia_mutual_info,
    }
    if metodo not in metodos:
        raise ValueError(f"Método inválido: {metodo}. Escolha entre {list(metodos)}")

    D = metodos[metodo](retornos)
    np.fill_diagonal(D, 0)            # diagonal zero
    D = (D + D.T) / 2                 # garante simetria
    print(f"[clustering] Distância ({metodo}): min={D[D>0].min():.3f} max={D.max():.3f}")
    return D


# ── Fase 2B: Clusterização hierárquica ───────────────────────────────────────

def clusterizar(D, n_clusters, metodo_linkage="ward"):
    """
    Clusterização hierárquica com Ward linkage.
    Retorna array de IDs de cluster (0-indexed) para cada ativo.
    """
    n = int(D.shape[0])
    n_clusters = max(1, min(int(n_clusters), n))

    # squareform converte matriz quadrada → vetor condensado para scipy
    condensed = squareform(D, checks=False)
    condensed = np.clip(condensed, 0, None)   # remove negativos numéricos

    Z = hierarchy.linkage(condensed, method=metodo_linkage)
    labels = hierarchy.fcluster(Z, t=n_clusters, criterion="maxclust") - 1  # 0-indexed

    for c in np.unique(labels):
        print(f"  Cluster {c}: {(labels == c).sum()} ativos")

    return labels, Z


# ── Fase 2C (Opcional): KNN de um ativo específico ───────────────────────────

def knn_ativo(D, tickers, ativo, k=3):
    """
    Retorna os k ativos mais próximos de `ativo` segundo a matriz D.
    """
    idx = tickers.index(ativo)
    distancias = D[idx, :].copy()
    distancias[idx] = np.inf          # exclui o próprio ativo
    vizinhos_idx = np.argsort(distancias)[:k]
    vizinhos = [(tickers[i], round(D[idx, i], 4)) for i in vizinhos_idx]
    print(f"[knn] {k} vizinhos de {ativo}: {vizinhos}")
    return vizinhos

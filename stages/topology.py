"""Persistent homology and pairwise linking of class cycles."""

def knn_hop_distances(X, k):
    """Shortest-path hop counts in the symmetrised k-NN graph (disconnected pairs → max + 1)."""
    graph = kneighbors_graph(X, n_neighbors=k, mode='connectivity', include_self=False)
    D = shortest_path(graph + graph.T, method='D', directed=False, unweighted=True)
    finite = np.isfinite(D)
    D[~finite] = (D[finite].max() if finite.any() else 0.0) + 1.0
    return D


def ph_distance_matrix(X):
    if FILTRATION_MODE == 'knn':
        return knn_hop_distances(X, K_NEIGHBORS)      # already scale-free
    D = pairwise_distances(X)
    if NORMALIZE_DISTANCES and D.max() > 0:
        D = D / D.max()
    return D


def ph_mask(r):
    c = None if PH_CLASS_SUBSET == 'all' else CLASS_NAMES.index(PH_CLASS_SUBSET)
    return class_mask(r, c)


_PH_CACHE = {}

def ph_for_run(r, layer):
    """Persistence diagrams of run r at `layer` (cached, keyed also by the PH parameters)."""
    key = (r, layer, PROJECTION_METHOD, N_PH_DIMS, FILTRATION_MODE, K_NEIGHBORS,
           NORMALIZE_DISTANCES, MAX_HOM_DIM, CORRECT_ONLY, PH_CLASS_SUBSET)
    if key not in _PH_CACHE:
        X = get_projection(r, layer, PROJECTION_METHOD, N_PH_DIMS)[ph_mask(r)]
        dgms = ripser.ripser(ph_distance_matrix(X), distance_matrix=True, maxdim=MAX_HOM_DIM)['dgms']
        _PH_CACHE[key] = dict(dgms=dgms, n_points=len(X),
                              median_dist=float(np.median(pdist(X))))   # scale diagnostic
    return _PH_CACHE[key]


def total_persistence(dgm):
    """Sum of lifetimes (death − birth) over the finite bars of one diagram."""
    finite = dgm[np.isfinite(dgm[:, 1])]
    return float((finite[:, 1] - finite[:, 0]).sum())


HOM_DIMS   = list(range(MAX_HOM_DIM + 1))
PROJ_LABEL = (f'{PROJECTION_METHOD.upper()}-{N_PH_DIMS}' if N_PH_DIMS else 'raw activations')
FILT_LABEL = ('Vietoris–Rips' + (', normalised distances' if NORMALIZE_DISTANCES else '')
              if FILTRATION_MODE == 'vr' else f'{K_NEIGHBORS}-NN hop distances')
SUBSET_LABEL = (('correctly classified ' if CORRECT_ONLY else 'all ')
                + ('samples' if PH_CLASS_SUBSET == 'all' else f'{PH_CLASS_SUBSET} samples'))
print(f"PH on {PROJ_LABEL} | {FILT_LABEL} | {SUBSET_LABEL} | H0..H{MAX_HOM_DIM}")


def build_filtered_knn_graph(X, k, eps_pct):
    """k-NN graph keeping only edges shorter than ε = eps_pct-th percentile of 1st-NN distances."""
    n = len(X)
    dists, inds = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(X).kneighbors(X)
    eps = np.percentile(dists[:, 1], eps_pct)
    rows, cols = np.nonzero(dists[:, 1:] <= eps)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(rows.tolist(), inds[:, 1:][rows, cols].tolist()))
    return G


def extract_fundamental_cycles(G, X, min_len, max_cycles):
    """Fundamental cycles w.r.t. a BFS spanning forest: each non-tree edge (u, v) closes the unique
    tree path u → v. Returns the coordinates (len_i, 3) of the `max_cycles` shortest cycles."""
    cycles = []
    for comp in nx.connected_components(G):
        if len(comp) < 3:
            continue
        sub  = G.subgraph(comp).copy()
        root = next(iter(comp))
        parent, depth = {}, {root: 0}
        for par, child in nx.bfs_edges(sub, root):
            parent[child], depth[child] = par, depth[par] + 1
        tree_edges = {frozenset(e) for e in parent.items()}
        for u, v in sub.edges():
            if frozenset((u, v)) in tree_edges:
                continue
            a, b, path_a, path_b = u, v, [u], [v]       # climb to the lowest common ancestor
            while depth[a] > depth[b]:
                a = parent[a]; path_a.append(a)
            while depth[b] > depth[a]:
                b = parent[b]; path_b.append(b)
            while a != b:
                a, b = parent[a], parent[b]
                path_a.append(a); path_b.append(b)
            path = path_a + path_b[-2::-1]
            if len(path) >= min_len:
                cycles.append(path)
    cycles.sort(key=len)                                 # shortest = geometrically tightest
    return [X[np.array(c)] for c in cycles[:max_cycles]]


def _cycle_edges(cycles):
    """Concatenate the edges of all cycles: start points, tangents and a (n_cycles, n_edges) indicator."""
    starts   = np.concatenate(cycles)
    tangents = np.concatenate([np.roll(c, -1, axis=0) - c for c in cycles])
    owner    = np.zeros((len(cycles), len(starts)))
    owner[np.repeat(np.arange(len(cycles)), [len(c) for c in cycles]), np.arange(len(starts))] = 1.0
    return starts, tangents, owner


def gauss_linking_matrix(cycles_a, cycles_b, n_sub=4, max_block=2_000_000):
    """Gauss linking integrals  lk(C1, C2) = 1/(4π) ∮∮ (x − y)·(dx × dy) / |x − y|³  for every pair
    (C1 in cycles_a, C2 in cycles_b) of closed polygonal curves in R³, by midpoint quadrature with
    n_sub points per edge. All pairs are computed at once on stacked edges (vectorised)."""
    PA, TA, SA = _cycle_edges(cycles_a)
    PB, TB, SB = _cycle_edges(cycles_b)
    fracs = (np.arange(n_sub) + 0.5) / n_sub
    YB    = PB[None] + fracs[:, None, None] * TB[None]       # quadrature points on B: (n_sub, EB, 3)
    link  = np.zeros((len(cycles_a), len(cycles_b)))
    step  = max(1, max_block // len(PB))                     # limit memory to ~max_block edge pairs
    for s in range(0, len(PA), step):
        sl    = slice(s, s + step)
        cross = np.cross(TA[sl, None, :], TB[None, :, :])     # dx × dy, constant per edge pair
        acc   = np.zeros(cross.shape[:2])
        for f in fracs:
            x = PA[sl] + f * TA[sl]
            for y in YB:
                diff = x[:, None, :] - y[None, :, :]
                d3   = np.einsum('ijk,ijk->ij', diff, diff) ** 1.5
                dots = np.einsum('ijk,ijk->ij', diff, cross)
                with np.errstate(divide='ignore', invalid='ignore'):
                    acc += np.where(d3 > 1e-20, dots / d3, 0.0)
        link += SA[:, sl] @ acc @ SB.T                       # sum edge pairs → cycle pairs
    return link / (4.0 * np.pi * n_sub ** 2)


CLASS_PAIRS  = list(itertools.combinations(range(NUM_LABELS), 2))
LINK_METRICS = {'sum_abs': 'Σ|lk| — total linking', 'max_abs': 'max|lk| — strongest link',
                'n_linked': 'Linked pairs (|lk| ≥ 1)', 'frac_linked': 'Fraction of linked pairs'}


def linking_for_run(r, layer):
    """Linking summary for every class pair of run r at `layer`."""
    X3  = get_projection(r, layer, PROJECTION_METHOD, 3)
    rng = np.random.default_rng(runs[r]['seed'])               # same sub-sample for every layer
    cycles = {}
    for c in range(NUM_LABELS):
        idx = np.flatnonzero(class_mask(r, c))
        idx = rng.choice(idx, min(N_LINK_SAMP, len(idx)), replace=False)
        cycles[c] = ([] if len(idx) < 3 else
                     extract_fundamental_cycles(build_filtered_knn_graph(X3[idx], K_LINK, EPS_PCT),
                                                X3[idx], MIN_CYCLE_LEN, MAX_CYCLES))
    out = {}
    for a, b in CLASS_PAIRS:
        res = dict(beta_a=len(cycles[a]), beta_b=len(cycles[b]), sum_abs=0.0, max_abs=0.0,
                   n_pairs=0, n_linked=0, frac_linked=0.0)
        if cycles[a] and cycles[b]:
            lk = np.abs(np.round(gauss_linking_matrix(cycles[a], cycles[b], N_SUB)))
            res.update(sum_abs=float(lk.sum()), max_abs=float(lk.max()), n_pairs=lk.size,
                       n_linked=int((lk >= 1).sum()), frac_linked=float((lk >= 1).mean()))
        out[(a, b)] = res
    return out

print(f"{len(CLASS_PAIRS)} class pair(s) | {PROJECTION_METHOD.upper()}-3 | k={K_LINK}, ε={EPS_PCT}th pct, "
      f"N_sub={N_SUB}, max β={MAX_CYCLES}, n_samp={N_LINK_SAMP}")

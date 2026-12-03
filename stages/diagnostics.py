"""Projection figures and dimension diagnostics for one sampled run."""

def axis_limits(coords, pad=0.08):
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    margin = (hi - lo) * pad
    margin[margin == 0] = 1e-3
    return lo - margin, hi + margin


def plot_layer_projections(method, n_components, run=0, point_size=4, opacity=0.7):
    is_3d   = n_components == 3
    n_rows  = len(ANALYSIS_LAYERS)
    Scatter = go.Scatter3d if is_3d else go.Scatter
    fig = make_subplots(rows=n_rows, cols=1,
                        specs=[[{'type': 'scene' if is_3d else 'xy'}] for _ in ANALYSIS_LAYERS],
                        subplot_titles=[f'Layer {l}' for l in ANALYSIS_LAYERS],
                        vertical_spacing=min(0.04, 1 / max(n_rows - 1, 1)))

    for row, l in enumerate(ANALYSIS_LAYERS, start=1):
        coords = get_projection(run, l, method, n_components)
        lo, hi = axis_limits(coords)
        for c, name in enumerate(CLASS_NAMES):
            pts = coords[class_mask(run, c)]
            xyz = dict(x=pts[:, 0], y=pts[:, 1], **({'z': pts[:, 2]} if is_3d else {}))
            fig.add_trace(Scatter(**xyz, mode='markers', name=name, legendgroup=name,
                                  showlegend=(row == 1),
                                  marker=dict(size=point_size, color=CLASS_COLORS[c], opacity=opacity,
                                              symbol=CLASS_SYMBOLS[c], line=dict(width=0))),
                          row=row, col=1)
        if is_3d:
            fig.update_scenes(xaxis=dict(range=[lo[0], hi[0]], title='Dim 1'),
                              yaxis=dict(range=[lo[1], hi[1]], title='Dim 2'),
                              zaxis=dict(range=[lo[2], hi[2]], title='Dim 3'),
                              bgcolor='#f2f2f2', row=row, col=1)
        else:
            fig.update_xaxes(range=[lo[0], hi[0]], title_text='Dim 1', gridcolor='white', row=row, col=1)
            fig.update_yaxes(range=[lo[1], hi[1]], title_text='Dim 2', gridcolor='white', row=row, col=1)

    subset = 'correctly classified only' if CORRECT_ONLY else 'all samples'
    fig.update_layout(height=380 * n_rows, width=700, paper_bgcolor='white', plot_bgcolor='#f2f2f2',
                      title_text=f'{method.upper()} — layer-wise {n_components}D projection '
                                 f'(run {run}, {subset})')
    return fig


def variance_diagnostics(run=0):
    fig_var = go.Figure()
    rows = []
    for l in ANALYSIS_LAYERS:
        cumvar = np.cumsum(PCA().fit(run_activations(run, l)).explained_variance_ratio_) * 100
        rows.append({'layer': l, 'dims for 90%': int(np.searchsorted(cumvar, 90)) + 1,
                     'dims for 95%': int(np.searchsorted(cumvar, 95)) + 1,
                     f'variance in {N_PH_DIMS or 3}D (%)': cumvar[(N_PH_DIMS or 3) - 1]})
        fig_var.add_trace(go.Scatter(x=np.arange(1, len(cumvar) + 1), y=cumvar, mode='lines+markers',
                                     name=f'Layer {l}', marker=dict(size=4)))

    fig_var.add_hline(y=90, line_dash='dash', line_color='gray', annotation_text='90%', annotation_position='right')
    fig_var.add_hline(y=95, line_dash='dot',  line_color='gray', annotation_text='95%', annotation_position='right')
    fig_var.update_layout(title='PCA — cumulative explained variance per layer',
                          xaxis_title='Number of PCA components', yaxis_title='Cumulative explained variance (%)',
                          yaxis_range=[0, 101], width=800, height=500, legend_title='Layer')
    return fig_var, pd.DataFrame(rows).set_index('layer')


def stress1(D_high, X_low):
    """Kruskal stress-1 between original distances D_high and the distances of embedding X_low."""
    D_low = pairwise_distances(X_low)
    return np.sqrt(((D_high - D_low) ** 2).sum() / (D_high ** 2).sum())


def stress_diagnostics(run=0):
    dims = list(range(1, MAX_STRESS_DIMS + 1))
    fig_stress = go.Figure()
    stress_rows = []
    for i, l in enumerate(ANALYSIS_LAYERS):
        X = run_activations(run, l)
        D = pairwise_distances(X)
        Z = PCA(n_components=min(MAX_STRESS_DIMS, *X.shape)).fit_transform(X)   # PCA embeddings are nested
        curves = {'PCA': [stress1(D, Z[:, :d]) for d in dims if d <= Z.shape[1]]}
        if COMPUTE_MDS_STRESS:
            print(f"  MDS stress, layer {l}...")
            curves['MDS'] = [stress1(D, make_mds(d, SEED, n_init=1, max_iter=200).fit_transform(X)) for d in dims]
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        for name, values in curves.items():
            fig_stress.add_trace(go.Scatter(x=dims, y=values, mode='lines+markers', name=f'Layer {l} — {name}',
                                            line=dict(color=color, dash='solid' if name == 'PCA' else 'dash'),
                                            marker=dict(size=5)))
            stress_rows += [{'layer': l, 'method': name, 'dims': d, 'stress': s} for d, s in zip(dims, values)]

    fig_stress.add_hline(y=0.10, line_dash='dash', line_color='green', annotation_text='Good (0.10)',
                         annotation_position='right')
    fig_stress.add_hline(y=0.20, line_dash='dot', line_color='orange', annotation_text='Acceptable (0.20)',
                         annotation_position='right')
    fig_stress.update_layout(title='Distance-preservation stress vs number of dimensions'
                                   + (' (solid: PCA, dashed: MDS)' if COMPUTE_MDS_STRESS else ' (PCA)'),
                             xaxis_title='Number of dimensions', yaxis_title='Kruskal stress-1',
                             xaxis=dict(tickmode='linear', dtick=1), width=900, height=500)
    return fig_stress, pd.DataFrame(stress_rows)

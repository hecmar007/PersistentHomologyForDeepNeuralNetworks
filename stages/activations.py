ANALYSIS_LAYERS = list(range(1, LAYERS + 1)) if LAYERS_TO_ANALYZE is None else sorted(LAYERS_TO_ANALYZE)
if not set(ANALYSIS_LAYERS) <= set(range(LAYERS + 1)):
    raise ValueError(f"LAYERS_TO_ANALYZE must be within 0..{LAYERS}")


def extract_activations(dataset, indices, layers, pooling, batch_size):
    """Forward pass over dataset[indices]; returns ({layer: (n, hidden)}, labels, predictions)."""
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_fn)
    acts, labels, preds = {l: [] for l in layers}, [], []
    model.eval()
    with torch.inference_mode():
        for b, batch in enumerate(loader, start=1):
            attention_mask = batch['attention_mask'].to(device)
            out = model(batch['input_ids'].to(device), attention_mask)
            preds.append(out['logits'].argmax(dim=1).cpu().numpy())
            labels.append(batch['label'].numpy())
            mask = attention_mask.unsqueeze(-1).float()
            for l in layers:
                hs = out['hidden_states'][l]
                emb = hs[:, 0, :] if pooling == 'cls' else (hs * mask).sum(1) / mask.sum(1)
                acts[l].append(emb.float().cpu().numpy())
            print(f"\r  batch {b}/{len(loader)}", end='')
    print()
    return {l: np.concatenate(v) for l, v in acts.items()}, np.concatenate(labels), np.concatenate(preds)


# A notebook rerun replaces the samples behind the cached projections.
_PROJ_CACHE.clear()

# 1. Sample of every run
n_test      = len(test_dataset)
n_per_run   = min(N_SAMPLES, n_test)
run_indices = [np.random.default_rng(SEED + r).choice(n_test, size=n_per_run, replace=False)
               for r in range(N_RUNS)]
pool_idx    = np.unique(np.concatenate(run_indices))

# 2. One forward pass over the union of all samples
print(f"Extracting '{POOLING}' activations of layers {ANALYSIS_LAYERS} for {len(pool_idx)} unique "
      f"test examples ({N_RUNS} run(s) × {n_per_run})...")
t0 = time.time()
pool_acts, pool_labels, pool_preds = extract_activations(
    test_dataset, pool_idx, ANALYSIS_LAYERS, POOLING, EXTRACT_BATCH_SIZE)
print(f"Done in {time.time() - t0:.1f}s")

# 3. Per-run views
runs = []
for r, idx in enumerate(run_indices):
    pos = np.searchsorted(pool_idx, idx)          # positions of this run's examples in the pool
    labels, preds = pool_labels[pos], pool_preds[pos]
    runs.append(dict(seed=SEED + r, pos=pos, labels=labels, preds=preds, correct=(labels == preds)))

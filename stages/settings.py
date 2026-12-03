# =============================================================================
# PARAMETERS — the only cell you should need to edit
# =============================================================================

# ── Dataset & model ──────────────────────────────────────────────────────────
DATASET = 'imdb'      # 'imdb'    : IMDB movie reviews, binary sentiment (Negative / Positive)
                      # 'ag_news' : AG News, 4-class topic (World / Sports / Business / Sci/Tech)
MODEL   = 'uncased'   # 'uncased' : bert-base-uncased (12 layers, 768-d hidden states)
                      # 'mini'    : bert-mini         (4 layers, 256-d hidden states)

# ── File locations (edit only if your files live elsewhere) ─────────────────
MODEL_DIRS  = {'uncased': './bert-base-uncased',   # local HuggingFace model folders
               'mini':    './bert-mini'}
IMDB_CSV    = 'movie_reviews.csv'                   # columns: review, sentiment
AG_NEWS_DIR = 'ag_news'                             # must contain train.csv and test.csv
CHECKPOINTS = {                                     # fine-tuned weights per (MODEL, DATASET)
    ('uncased', 'imdb'):    'checkpoint-uncased-IMDB.pt',
    ('uncased', 'ag_news'): 'checkpoint-uncased-agnews.pt',
    ('mini',    'imdb'):    'checkpoint_mini_IMDB.pt',
    ('mini',    'ag_news'): 'checkpoint_mini_agnews.pt',
}

# ── Training / checkpoint ────────────────────────────────────────────────────
TRAIN_MODEL     = False  # False: load the fine-tuned weights from the checkpoint above.
                         # True : fine-tune from the pretrained weights (slow), then optionally save.
EPOCHS          = 3      # } only used when TRAIN_MODEL = True
LEARNING_RATE   = 2e-5   # }
BATCH_SIZE      = 16     # }
SAVE_CHECKPOINT = False   # } overwrites the checkpoint file when training finishes

# ── Repeated experiments / sampling of the test set ─────────────────────────
N_RUNS    = 5     # how many times the experiments are repeated. Each run draws a fresh random
                  # subset of the test set and recomputes all projections on it.
                  # N_RUNS = 1 reproduces the original single-sample analysis.
N_SAMPLES = 750   # test examples drawn per run
SEED      = 20    # run r uses seed SEED + r (SEED = 20 → run 0 is the sample used originally)

# ── Representation ──────────────────────────────────────────────────────────
POOLING           = 'cls'  # 'cls' : hidden state of the [CLS] token
                           # 'mean': average over all non-padding tokens
LAYERS_TO_ANALYZE = None   # None → every encoder layer 1..L; or a list, e.g. [1, 4, 8, 12]
                           # (0 = embedding layer, before any transformer block)
CORRECT_ONLY      = True   # keep only test examples the model classifies correctly (all analyses)

# ── Projection used by persistent homology (C) and linking number (D) ──────
PROJECTION_METHOD = 'pca'  # 'pca' (default: fast, deterministic) | 'mds' (much slower)
N_PH_DIMS         = 3      # target dimension for persistent homology;
                           # None → PH on the raw activations. Linking always uses 3D.

# ── A. Projection visualisation ─────────────────────────────────────────────
VIZ_METHODS    = ['pca']   # any subset of ['pca', 'mds', 'tsne']
VIZ_COMPONENTS = 2         # 2 or 3

# ── B. Dimensionality diagnostics ───────────────────────────────────────────
MAX_STRESS_DIMS    = 15     # stress curves for 1..MAX_STRESS_DIMS dimensions
COMPUTE_MDS_STRESS = False  # True: also fit MDS for every (layer, dim) pair — several minutes

# ── C. Persistent homology ──────────────────────────────────────────────────
PH_CLASS_SUBSET     = 'all'  # 'all' or one class name, e.g. 'Positive' (IMDB) or 'Sports' (AG News)
FILTRATION_MODE     = 'vr'   # 'vr' : Vietoris–Rips on Euclidean distances
                             # 'knn': Vietoris–Rips on hop distances in a k-NN graph
K_NEIGHBORS         = 2      # k of the k-NN graph (FILTRATION_MODE = 'knn' only)
NORMALIZE_DISTANCES = True   # 'vr' only: divide by the max distance → filtration values in [0, 1]
MAX_HOM_DIM         = 2      # compute H0 … H_MAX_HOM_DIM (H2 is the expensive part)

# ── D. Linking number ───────────────────────────────────────────────────────
K_LINK        = 8    # k of the k-NN graph (6–15 recommended)
EPS_PCT       = 70   # keep edges shorter than ε = this percentile of 1st-NN distances
N_SUB         = 4    # midpoint-quadrature subdivisions per edge in the Gauss integral
MIN_CYCLE_LEN = 4    # discard shorter cycles (likely graph artefacts)
MAX_CYCLES    = 60   # keep at most this many cycles per class (shortest first)
N_LINK_SAMP   = 300  # sub-sample this many points per class before building the graphs

# ── Multi-run plots ─────────────────────────────────────────────────────────
SHOW_INDIVIDUAL_RUNS = True  # faint line for each run behind the mean ± std band
SHOW_BOXPLOTS        = True  # extra figure with the per-layer distribution across runs (needs N_RUNS ≥ 3)

# ── Advanced ────────────────────────────────────────────────────────────────
EXTRACT_BATCH_SIZE = 64  # batch size for activation extraction (lower it if you run out of memory)

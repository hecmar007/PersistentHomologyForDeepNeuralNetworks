Code for the final master's thesis titled "Evolution of the Topology of Datasets in Deep Neural Networks" by Héctor Balsells Roure.

For the cluster workflow, go to [Multi-seed Slurm grid](#multi-seed-slurm-grid).
The package list below records the original notebook environment.

## Requirements:

This code requires the IMDB review dataset (https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), as well as the BERT-base-uncased (https://huggingface.co/google-bert/bert-base-uncased) and BERT-mini (https://huggingface.co/boltuix/bert-mini) models stored in the same folder as the notebook. Code run and tested in Python 3.13.2 The following libraries are also needed. 

aiohappyeyeballs==2.6.2
aiohttp==3.14.0
aiosignal==1.4.0
annotated-doc==0.0.4
anyio==4.13.0
asttokens==3.0.1
attrs==26.1.0
certifi==2026.5.20
charset-normalizer==3.4.7
click==8.4.1
colorama==0.4.6
comm==0.2.3
contourpy==1.3.3
cycler==0.12.1
Cython==3.2.8
datasets==4.8.5
debugpy==1.8.21
decorator==5.3.1
Deprecated==1.3.1
dill==0.4.1
executing==2.2.1
fastjsonschema==2.21.2
filelock==3.29.1
fonttools==4.63.0
frozenlist==1.8.0
fsspec==2026.2.0
h11==0.16.0
hf-xet==1.5.0
hopcroftkarp==1.2.5
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==1.17.0
idna==3.18
ipykernel==7.2.0
ipython==9.14.0
ipython_pygments_lexers==1.1.1
jedi==0.20.0
Jinja2==3.1.6
joblib==1.5.3
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
jupyter_client==8.8.0
jupyter_core==5.9.1
kiwisolver==1.5.0
markdown-it-py==4.2.0
MarkupSafe==3.0.3
matplotlib==3.11.0
matplotlib-inline==0.2.2
mdurl==0.1.2
mpl-tools==0.4.2
mpmath==1.3.0
multidict==6.7.1
multiprocess==0.70.19
narwhals==2.22.0
nbformat==5.10.4
nest-asyncio==1.6.0
networkx==3.6.1
numpy==2.4.6
packaging==26.2
pandas==3.0.3
parso==0.8.7
persim==0.3.8
pillow==12.2.0
platformdirs==4.10.0
plotly==6.8.0
prompt_toolkit==3.0.52
propcache==0.5.2
psutil==7.2.2
pure_eval==0.2.3
pyarrow==24.0.0
Pygments==2.20.0
pyparsing==3.3.2
python-dateutil==2.9.0.post0
PyYAML==6.0.3
pyzmq==27.1.0
referencing==0.37.0
regex==2026.5.9
requests==2.34.2
rich==15.0.0
ripser==0.6.15
rpds-py==2026.5.1
safetensors==0.7.0
scikit-learn==1.9.0
scipy==1.17.1
setuptools==81.0.0
shellingham==1.5.4
six==1.17.0
stack-data==0.6.3
sympy==1.14.0
threadpoolctl==3.6.0
tokenizers==0.22.2
torch==2.12.0
tornado==6.5.6
tqdm==4.67.3
traitlets==5.15.1
transformers==5.10.1
typer==0.25.1
typing_extensions==4.15.0
tzdata==2026.2
urllib3==2.7.0
wcwidth==0.7.0
wrapt==2.2.2
xxhash==3.7.0
yarl==1.24.2

## Multi-seed Slurm grid

### Where to make changes

Run the notebook interactively or submit the grid with `submit-grid.sh`. Both use the same
six scripts in `stages/`. They share a Python namespace and run in the order set by the
notebook or `grid.py`. For a standard experiment, edit only `settings.py` and use the launch
options for the seed count, PH dimensions and TwoNN neighborhood size.

| File in stages/ | Responsibility |
|---|---|
| settings.py | Dataset paths, model, sampling and analysis parameters |
| setup.py | Validate settings and provide shared projections, sample views and reporting helpers |
| model.py | Split the data, build BERT and train or load the classifier |
| activations.py | Draw samples and extract pooled representations |
| diagnostics.py | Return projection, explained variance and stress figures |
| topology.py | Compute persistence diagrams, total persistence and linking numbers |

The grid driver handles TwoNN and seed aggregation. Edit `layer_plots.py` for the final PDFs.

### Python environment

Run from the repository root on a shared cluster filesystem. With uv installed, use a
managed Python so workers on different nodes can use the same interpreter.

```bash
uv python install 3.12
uv venv --managed-python --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements-grid.txt
uv pip check
```

This selects the CUDA 12.8 PyTorch build and the original notebook's other direct
dependencies. Activate the environment again in each new login shell before submission.
The launcher passes the active Python executable to all workers.

For the default IMDB experiment put movie_reviews.csv (review and sentiment columns),
bert-base-uncased/ and checkpoint-uncased-IMDB.pt in the repository root, or edit the
paths in stages/settings.py. Preserve the original CSV row order for the fixed split.
Download the base model and tokenizer on a machine with internet access if needed.

```bash
hf download google-bert/bert-base-uncased --local-dir bert-base-uncased --include '*.json' vocab.txt model.safetensors
```

### Fine-tune once before the first grid

With the CSV and pretrained model in place, activate the environment and submit one GPU job.

```bash
source .venv/bin/activate
bash submit-grid.sh --train
```

Set GPU_PARTITION and GPU_GRES if needed. Defaults are one GPU, four CPUs, TRAIN_MEM=32G
and TRAIN_TIME=12:00:00. Follow results/logs/train-JOBID.log for batch progress and validation
metrics. The job uses the notebook training settings and enables training and saving for this
job only. With the defaults it publishes checkpoint-uncased-IMDB.pt after epoch three.
An existing checkpoint is protected. To train another model, choose a different checkpoint path.
Once training succeeds, use the same CSV and checkpoint for every test-sampling seed.

Check CUDA and the imports on a GPU worker, adding your partition option if required.

```bash
srun --gres=gpu:1 --mem=8G --time=00:05:00 "$PWD/.venv/bin/python" -c 'import torch, ripser, plotly, networkx, pandas, matplotlib, IPython; from transformers import BertModel, BertTokenizer; print(torch.__version__, torch.cuda.get_device_name(0), torch.ones(1, device="cuda"))'
```

Start with a full-size pilot. Set GPU_PARTITION and CPU_PARTITION if your cluster requires them.

```bash
N_RUNS=3 MAX_PARALLEL=1 bash submit-grid.sh results/pilot
sacct -j ARRAY_JOB_ID --format=JobID,State,Elapsed,MaxRSS,AllocCPUS
du -sh results/pilot/pool results/pilot/seed-*
```

Set EXTRACT_TIME=01:00:00 to request one hour for GPU extraction only (default four hours).
Use the slowest successful seed and peak RSS to set PH_TIME and PH_MEM.
For a wall-clock budget of T hours, concurrency C and measured t hours per seed,
budget at most floor(C*T/t) seeds before queue delays, subject to disk quota and array limits.
The GPU pool costs roughly 4 bytes × unique reviews × hidden width × layers.
Each additional seed adds its diagrams and CSVs. Compare the standard error of a prespecified
paired contrast (e.g. layer 12 minus layer 1 mean LID) against the precision you need.
Across pilot seeds with contrast SD s, an approximate target for 95% Monte Carlo half-width h
is (1.96*s/h)^2. Three pilot seeds give only a rough variance estimate.

```bash
N_RUNS=30 MAX_PARALLEL=2 bash submit-grid.sh results/pilot --extend
```

After the pilot finishes, this adds seeds 23 through 49 to the original 20 through 22. N_RUNS is the target total.
Each array task processes one seed serially. PH_DIMS defaults to "3 5 10 20 full",
LID_NEIGHBORS to 64 for new Slurm runs. Linking always uses three dimensions. The default PH includes H2.
The same 750 sampled reviews are used across every layer and projection within a seed,
with the notebook's correct-only mask. These are test subsampling replicates conditional
on a fixed dataset and classifier. Assessing training variability requires independent fine-tunes.

The pool contains first-seed projection, PCA and stress diagnostics. Seed directories contain
PH diagrams (arr_0, arr_1, ... by homology degree), total persistence, median distance, class-pair
linking metrics and per-review local TwoNN estimates. For each anchor we select its nearest
L other eligible examples in the full representation, recompute the two nearest distances
within that neighborhood, and fit d = L / sum(log(r2/r1)). Degenerate neighborhoods produce
missing estimates. The summary records valid and total counts. The layer curve in
`lid-by-layer.pdf` uses one mean per seed. Compare dimensions and layers with paired seed rows.
Local neighborhoods follow [Section 3.4 of the paper](https://arxiv.org/abs/2506.01034);
here each point represents one review. An L of 128 covers a larger fraction of a 750-review
sample than of the paper's 60,000-token cloud. Use LID_NEIGHBORS=32 or 128 for a sensitivity run.

### Extending, retrying and plotting

Workers read the repository directly. Keep the code, input files and checkpoint stable across batches.
The root config.json records the seed ranges, PH dimensions, neighborhood size and settings file hash.
Wait for the previous submission to finish before extending or retrying. Extensions inherit the original
grid and use a separate activation pool (e.g. pool-23). Reviews shared across batches may be embedded
again. Completed seed directories are reused. Older pilot directories can be extended using the grid
in their first seed's CSVs. Keep the original settings when doing so.

After an interrupted submission, use `bash submit-grid.sh results/pilot --resume` to retry missing
seeds in the latest batch. The summary rebuilds combined CSVs from each seed exactly once.
Regenerate the plots for a completed experiment, including an older pilot, with

```bash
python grid.py summarize results/pilot
```

- `ph-by-layer.pdf` has one page per projection dimension, also saved separately as `ph-by-layer-<dimension>.pdf`. Each page shows total persistence in H0, H1, H2 and their within-seed sum. To redraw only these plots from the combined `ph.csv`, run `python layer_plots.py results/imdb`.
- `link-by-layer.pdf` has one page per class pair. It shows the sum and maximum absolute linking
  numbers, linked pair count, linked fraction and available pair count. The fraction plot omits
  seeds with zero available pairs at that layer. The raw CSV retains the notebook's zero convention.
- `lid-by-layer.pdf` uses the mean local dimension within each seed.

In all three PDFs the line is the layerwise mean across seeds. Shading spans one sample
standard deviation above and below it (ddof=1). A single valid seed gives a mean with
no band. Regenerate these plots from existing results with the summarize command above.

### Comparing LID neighborhood sizes on a completed grid

From the repository with the grid environment active, run

```bash
sbatch -p CPU -J lid-sweep -c 1 --mem=4G -t 01:00:00 -o results/imdb/logs/lid-%j.log \
  --wrap='MPLBACKEND=Agg python -u lid_sweep.py results/imdb --sizes 32 128'
```

Run the original summary first. The sweep retains the original estimates (normally
L=64) from the combined lid.csv and uses those same review IDs in each cached
activation pool for the additional sizes. It writes a combined lid.csv,
lid-seed-means.csv and lid-by-layer.pdf under results/imdb/lid-sweep/.
The bands show one sample standard deviation across seed means. Rerun the sweep
after extending the original grid. No training, extraction, PH or linking is needed.

### Review repeatability and sentiment

Run `python lid_icc.py` locally after downloading the sweep and ph.csv.
The output in results/imdb/lid-sweep/icc uses one crossed random-intercept
REML model per layer and L, omitting undefined LIDs. The review ICC divides
review variance by total variance. The conditional ICC removes seed variance
from the denominator. median_pair_r is the median Pearson correlation over
seed pairs sharing at least ten valid reviews. PH correlations are descriptive
Spearman correlations of layer summaries and their successive differences.
Neighbourhoods overlap, so observations can remain dependent within seeds.

For IMDB, run `.venv/bin/python lid_reviews.py` in the cluster checkout with
the original movie_reviews.csv, local BERT tokenizer and cached pools.
Copy results/imdb/lid-sweep/reviews.csv back to the same local directory,
then run `python lid_icc.py --metadata results/imdb/lid-sweep/reviews.csv`.
The export checks test labels against the pools and contains review excerpts.
Sentiment effects are positive minus negative in LID units. Both models
include review and seed intercepts. The adjusted model adds standardised
visible log token length, truncation, lexical diversity, selected negation
counts and punctuation counts. Examples are exploratory extremes of mean
seed-centred LID within sentiment among reviews with at least three estimates.
All estimates describe correctly classified reviews in mixed-class clouds.

### Full IMDB LID experiments A and C

From the cluster checkout with the trained IMDB checkpoint and original CSV,
activate .venv and run `bash submit-full-lid.sh`. One extraction feeds a
12-layer CPU array and a dependent summary job. MAX_PARALLEL defaults to 3.
After all jobs stop, use `bash submit-full-lid.sh --resume` to reuse the
pool and completed layer/size files. Keep the settings and checkpoint fixed.
Logs and outputs live in results/imdb-full-lid. Run test_full_lid.py for a
small synthetic check without BERT or Slurm.

* A recomputes neighbourhoods within each cloud (all or correct only).
  Sentiment and correctness curves stratify the all-cloud estimates.
  Summary bands span quartiles. Radius is the Euclidean distance to neighbour L.
  Undefined TwoNN values (including zero nearest distances) remain missing.
  Check valid/total before comparing layers.
* C holds out 250 anchors per true class, including prediction errors.
  Each of 20 permutations of the remaining reviews supplies nested reference
  sets of 750, 1500, 3000, 4750 and 7500. The first n entries form arm 0.
  Where possible the next n form a disjoint arm 1. Anchors never enter either
  reference set. The same design is used for every layer and neighbourhood.
  Crossed REML ICC uses arm 0 only. Reference overlap can inflate apparent
  repeatability as n grows. disjoint_rho is median paired Spearman correlation
  across draws, unavailable at 7500. These statistics measure different things.
* Download summary/ for results.pdf, A.csv, C.csv, reviews.csv.gz and design.npz.
  Raw C estimates remain in layers/. Review IDs index the original test split.
  Compare against the earlier correct-only ICC cautiously because C includes errors.

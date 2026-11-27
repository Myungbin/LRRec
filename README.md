# LRRec

LRRec is a PyTorch library for **language-representation (LR)-based recommendation**: recommenders built on
frozen item embeddings from a language model (for example OpenAI text-embedding-3-large or LLaMA-3-8B) instead of,
or in addition to, learned item IDs.

- **Code structure from [MMRec](https://github.com/enoche/MMRec):** layered YAML configs, models looked up by
  name, `GeneralRecommender` + `Trainer`, built-in grid search.
- **Data and protocol from [AlphaFree](https://github.com/Minseojeonn/AlphaFree) (WWW'26):** the 7 AlphaFree
  datasets in their original on-disk format, the same training sampler and the same full-ranking evaluation.

The official AlphaFree checkpoints reproduce the official test numbers when evaluated with LRRec (see
[Verification](#verification-against-the-official-alphafree-release)).

## Contents

- [Models](#models)
- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Command-line usage](#command-line-usage)
- [Outputs](#outputs)
- [Configuration](#configuration)
- [Training and evaluation protocol](#training-and-evaluation-protocol)
- [Model hyper-parameters](#model-hyper-parameters)
- [Verification against the official AlphaFree release](#verification-against-the-official-alphafree-release)
- [Code structure](#code-structure)
- [Adding a model](#adding-a-model)
- [Differences from the source repositories](#differences-from-the-source-repositories)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Models

| `-m` | Type | Idea | Loss | Paper |
|---|---|---|---|---|
| `AlphaFree` | LR-based | No user embeddings, no item IDs, no GNN. User LR = weighted sum of history LRs; an MLP maps LRs to the recommendation space; co-occurrence + LR-similarity augmentation gives a second view | InfoNCE (original + augmented view) + alignment | Jeon et al., *AlphaFree: Recommendation Free from Users, IDs, and GNNs*, WWW 2026 |
| `AlphaFreePost` | LR-based (post-processing) | AlphaFree's checkpoint with an inference-time score change: + `lambda_text` x LR kNN score (cosine of ZCA-whitened LRs, history mean as the user), + `shift_out` for candidates outside AlphaFree's augmented interactions I+_u (collaboratively unreachable) | AlphaFree's | - |
| `AlphaRec` | LR-based | User LR = mean of history LRs; shared MLP on LRs, then LightGCN propagation | InfoNCE on cosine scores | Sheng et al., *Language Representations Can be What Recommenders Need: Findings and Potentials*, ICLR 2025 |
| `RLMRec` | LR-aligned ID-based | A LightGCN / SimGCL / XSimGCL backbone whose final embeddings are aligned with the LRs: contrastive (`con`) or masked reconstruction (`gen`) | backbone loss + alignment InfoNCE | Ren et al., *Representation Learning with Large Language Models for Recommendation*, WWW 2024 |
| `MF` | ID-based baseline | Matrix factorization, score = e_u · e_i | BPR + L2 | Rendle et al., UAI 2009 |
| `LightGCN` | ID-based baseline | ID embeddings + LightGCN propagation (mean of layers 0..L) | BPR + L2 | He et al., SIGIR 2020 |
| `SimGCL` | ID-based baseline | LightGCN + contrastive learning between two noise-perturbed views | BPR + InfoNCE + L2 | Yu et al., SIGIR 2022 |
| `XSimGCL` | ID-based baseline | SimGCL with one perturbed propagation and cross-layer contrast | BPR + InfoNCE + L2 | Yu et al., TKDE 2023 |

Each model is a single file in [`src/models/`](src/models) with the equations in its docstring.

## Installation

Requirements: Linux, one CUDA GPU, Python 3.10, PyTorch 2.1.2. Pinned versions are in
[`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/Myungbin/LRRec.git
cd LRRec

conda create -n lrrec python=3.10 -y
conda activate lrrec
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121   # pick the CUDA build for your driver
pip install -r requirements.txt
```

## Data

### Download

[`scripts/download_data.sh`](scripts/download_data.sh) downloads the AlphaFree datasets and the official AlphaFree
checkpoints from Google Drive (the file ids of the official script). It needs `unzip` and either `gdown` or `uvx`.

```bash
scripts/download_data.sh                           # all 7 datasets + checkpoints
scripts/download_data.sh --dataset Movie,Video     # selected datasets (paper names, see the table below)
DATA_DIR=/path/to/storage scripts/download_data.sh # download somewhere else
```

By default the files go to `LRRec/data/`. All 7 datasets take about 35 GB, most of it Beauty and Health. To keep
them on another disk, download with `DATA_DIR` and link the directory:

```bash
ln -s /path/to/storage LRRec/data       # or set data_path in src/configs/overall.yaml
```

### Datasets

| `-d` | Paper name | #Users | #Items | #Interactions | Item LR (`lm_model`, dimension) |
|---|---|--:|--:|--:|---|
| `amazon_movie` | Movie | 26,073 | 12,464 | 875,906 | text-embedding-3-large (`v3`, 3072) |
| `amazon_book_2014` | Book | 71,306 | 40,523 | 2,206,865 | text-embedding-3-large (`v3`, 3072) |
| `amazon_video` | Video | 94,762 | 25,612 | 814,586 | LLaMA-3-8B (`llama`, 4096) |
| `amazon_baby` | Baby | 150,777 | 36,013 | 1,241,083 | LLaMA-3-8B (`llama`, 4096) |
| `steam` | Steam | 334,730 | 15,068 | 4,216,781 | LLaMA-3-8B (`llama`, 4096) |
| `amazon_beauty_personal` | Beauty | 729,576 | 207,649 | 6,624,441 | LLaMA-3-8B (`llama`, 4096) |
| `amazon_health` | Health | 796,054 | 184,346 | 7,176,552 | LLaMA-3-8B (`llama`, 4096) |

The Movie and Book LRs come from AlphaRec; the other five were generated by the AlphaFree authors.

### On-disk format

LRRec reads the AlphaFree files as they are and never writes to `cf_data/` or `item_info/`:

```
data/
├── <dataset>/
│   ├── cf_data/
│   │   ├── train.txt                    "<user> <item> <item> ..." one line per user, 0-based ids
│   │   ├── valid.txt                    same format
│   │   └── test.txt                     same format
│   ├── item_info/
│   │   └── item_cf_embeds_*_array.npy   item LRs, row i = item i (large3 = v3, LLAMA = llama)
│   └── preprocessed/                    AlphaFree augmentation caches (shipped, and built by LRRec on first use)
└── pretrained/<dataset>.pth.tar         official AlphaFree checkpoints
```

[`RecDataset`](src/utils/dataset.py) turns the three split files into one MMRec-style table
`[userID, itemID, x_label]` with `x_label` 0 / 1 / 2 = train / valid / test. The number of users is the largest
user id + 1, and the number of items is the largest item id + 1 (or `cf_data/n_items.txt`, if present). For
models with `is_lr_model: True`, `GeneralRecommender` loads the LR file named in `configs/dataset/<dataset>.yaml`
as `self.lr_feat` (`n_items × d`, float32, on the GPU); this replaces MMRec's `v_feat` / `t_feat`.

### Splits

By default LRRec uses the split of the files (`split_ratio: ~`), which is about **4 : 3 : 3**
(train / valid / test) by interactions, as in the AlphaFree paper.

`split_ratio` re-splits the data instead, for example 8 : 1 : 1:

```bash
python main.py -m AlphaFree -d amazon_movie -g 0 --split_ratio "[0.8,0.1,0.1]"
```

The three files are merged in memory and every user's interactions are shuffled with `split_seed` (default 2026)
and divided:

- valid and test each get `round(share × n)` of the user's `n` interactions, at least 1;
- train gets the rest, at least 1 (a user with 2 interactions gets 1 train + 1 test, valid empty).

For example, a user with 5 interactions gets 3 / 1 / 1 and a user with 15 gets 11 / 2 / 2. The files have no
timestamps, so the split is random, not temporal. `split_seed` is separate from the training `seed`, so a seed
sweep trains every seed on the same split.

The resulting shares (%) on each dataset. The re-split evaluates every user. Many users of the Amazon datasets
and Steam have only 5 to 10 interactions, so their valid and test shares are above 10%.

| Dataset | Files (`split_ratio: ~`) | `split_ratio: [0.8, 0.1, 0.1]` |
|---|---|---|
| Movie | 40.0 / 30.0 / 30.0 | 79.7 / 10.2 / 10.2 |
| Book | 40.0 / 30.0 / 30.0 | 79.2 / 10.3 / 10.4 |
| Video | 37.7 / 31.2 / 31.2 | 73.2 / 13.4 / 13.4 |
| Baby | 37.6 / 31.2 / 31.2 | 72.8 / 13.6 / 13.6 |
| Steam | 38.4 / 30.8 / 30.8 | 76.3 / 11.8 / 11.8 |
| Beauty | 37.8 / 31.1 / 31.1 | 73.8 / 13.1 / 13.1 |
| Health | 37.8 / 31.1 / 31.1 | 73.8 / 13.1 / 13.1 |

Things to know when you re-split:

- The official AlphaFree checkpoints and the tuned `dataset_params` belong to the file split. A checkpoint
  trained on the file split has seen most of the re-split valid and test items, so do not evaluate it on a
  re-split (`--eval_only` logs a warning when `split_ratio` is set).
- The results are not comparable with the AlphaFree paper.
- Caches that depend on the training split get the suffix `_split<train>-<valid>-<test>_seed<split_seed>`
  (for example `preprocessed/v3_Kc5_simbraw_selfexcl0_split0.8-0.1-0.1_seed2026/`), so different splits never
  share a cache.
- `summary.json` records the split (`"split": "files"` or `{"ratio": [...], "seed": ...}`).

## Quick start

```bash
cd src     # every command runs from src/

# 1. check the setup: evaluate the official AlphaFree checkpoint on Movie (test Recall@20 must be 0.1263)
python main.py -m AlphaFree -d amazon_movie -g 0 --eval_only --model_path ../data/pretrained/amazon_movie.pth.tar

# 2. a 2-epoch smoke test
python main.py -m AlphaFree -d amazon_movie -g 0 --epochs 2 --eval_step 1 --tag smoke

# 3. a full training run with the tuned hyper-parameters
python main.py -m AlphaFree -d amazon_movie -g 0
```

The other models run the same way:

```bash
python main.py -m AlphaRec -d amazon_movie -g 0
python main.py -m LightGCN -d amazon_video -g 0
python main.py -m XSimGCL  -d amazon_video -g 0
python main.py -m RLMRec   -d amazon_movie -g 0 --backbone SimGCL --align gen
```

## Command-line usage

```
python main.py -m <MODEL> -d <DATASET> [-g GPU] [-s] [-t TAG] [--eval_only --model_path PATH] [--<key> <value> ...]
```

| Argument | Default | Meaning |
|---|---|---|
| `-m`, `--model` | `AlphaFree` | model class name (`AlphaFree`, `AlphaFreePost`, `AlphaRec`, `RLMRec`, `MF`, `LightGCN`, `SimGCL`, `XSimGCL`) |
| `-d`, `--dataset` | `amazon_movie` | dataset directory name under `data/` |
| `-g`, `--gpu_id` | `0` | GPU index (sets `CUDA_VISIBLE_DEVICES`) |
| `-s`, `--save_model` | off | save the best checkpoint (by validation score) in the run directory |
| `-t`, `--tag` | none | label appended to the run directory name |
| `--eval_only` | off | evaluate `--model_path` on valid and test without training |
| `--model_path` | none | a LRRec `state_dict` or an official AlphaFree `{'epoch', 'state_dict'}` checkpoint |
| `--<key> <value>` | | override any config key; the value is parsed as YAML |

Examples of overrides:

```bash
# scalars
python main.py -m AlphaFree -d amazon_video -g 0 --tau_r 0.15 --learning_rate 1e-3

# a list value + hyper_parameters = grid search (cartesian product, best combination chosen on validation)
python main.py -m AlphaRec -d amazon_movie -g 0 --tau "[0.1,0.15,0.2]" --hyper_parameters "[tau]"
python main.py -m AlphaFree -d amazon_movie -g 0 --K_c "[3,5,10]" --lambda_align "[0.1,0.2]" \
    --hyper_parameters "[K_c,lambda_align]"

# several seeds (seed is always part of the grid)
python main.py -m AlphaFree -d amazon_movie -g 0 --seed "[2024,2025,2026]"

# re-split every user's interactions 8:1:1 instead of using the split of the files
python main.py -m AlphaFree -d amazon_movie -g 0 --split_ratio "[0.8,0.1,0.1]"

# MMRec's evaluation protocol instead of AlphaFree's
python main.py -m LightGCN -d amazon_movie -g 0 --eval_protocol mmrec
```

`--key=value` also works. A flag without a value is read as `true`.

## Outputs

Each process writes one directory, `src/log/<MODEL>/<dataset>/<YYYYMMDD-HHMMSS>[_<tag>]/` (time in KST):

| File | Content |
|---|---|
| `<MODEL>-<dataset>.log` | full config, dataset statistics, per-epoch loss and time, valid/test metrics at every evaluation, final summary |
| `<model>.py` | a copy of the model file used for the run |
| `summary.json` | best validation result, test result at that epoch and best epoch, for every hyper-parameter combination |
| `Best_<MODEL>_<hp><value>....pth` | with `--save_model`: `state_dict` of the best validation epoch (e.g. `Best_AlphaFree_seed2026.pth`) |

`summary.json` of the Movie run in [Verification](#verification-against-the-official-alphafree-release):

```json
{
  "model": "AlphaFree",
  "dataset": "amazon_movie",
  "split": "files",
  "best": {
    "params": {"seed": 2026},
    "best_epoch": 209,
    "valid": {"recall@10": 0.0883, "recall@20": 0.1272, "recall@50": 0.1975,
              "ndcg@10": 0.1078, "ndcg@20": 0.1202, "ndcg@50": 0.1455},
    "test":  {"recall@10": 0.087,  "recall@20": 0.1253, "recall@50": 0.1963,
              "ndcg@10": 0.1058, "ndcg@20": 0.1181, "ndcg@50": 0.1438}
  },
  "runs": ["... one entry per hyper-parameter combination ..."]
}
```

Checkpoints saved with `--save_model` can be evaluated again with `--eval_only --model_path <file>`.

## Configuration

A run's config is merged from five sources, later ones overriding earlier ones:

```
configs/overall.yaml                        global defaults
  < configs/dataset/<dataset>.yaml          LR file and language model of the dataset
  < configs/model/<MODEL>.yaml              model defaults
  < dataset_params[<dataset>]               tuned values for this dataset, inside the model yaml
  < command line (--key value)
```

A model whose yaml has a `backbone` key (RLMRec) first loads `configs/model/<backbone>.yaml` with its
`dataset_params`, then its own yaml on top; `--backbone` on the command line picks another backbone.

Models read values with `config['key']`, which returns `None` for missing keys.

Main keys of [`configs/overall.yaml`](src/configs/overall.yaml):

| Key | Default | Meaning |
|---|---|---|
| `seed` | `[2026]` | random seed(s) |
| `deterministic` | `True` | deterministic CUDA kernels (see [Reproducibility](#reproducibility)) |
| `data_path` | `'../data/'` | root of the datasets, relative to `src/` |
| `split_ratio` | `~` | `~` = split of the files; `[train, valid, test]` = per-user random re-split (see [Splits](#splits)) |
| `split_seed` | `2026` | seed of the re-split |
| `is_lr_model` | `True` | load the item LRs as `self.lr_feat` (`False` in the ID-based model configs) |
| `embedding_size` | `64` | output dimension of every model |
| `epochs` | `500` | maximum number of epochs |
| `train_batch_size` | `4096` | training batch size |
| `learner` | `adam` | `adam`, `adamw`, `sgd`, `adagrad` or `rmsprop` |
| `learning_rate` | `0.0005` | learning rate |
| `weight_decay` | `0.0` | optimizer weight decay |
| `learning_rate_scheduler` | `[1.0, 50]` | `lr × a^(epoch / b)`; `[1.0, 50]` keeps it constant |
| `clip_grad_norm` | `~` | e.g. `{max_norm: 5}` to clip gradients |
| `train_sampling` | `user` | training sampler, `user` or `interaction` |
| `neg_sample_num` | `1` | negatives per training sample; `0` = in-batch negatives |
| `eval_step` | `5` | evaluate every N epochs |
| `stopping_step` | `20` | stop after N evaluations without improvement |
| `eval_protocol` | `alphafree` | `alphafree` or `mmrec` |
| `mask_valid_for_test` | `False` | `mmrec` protocol only: also mask valid items when ranking for test |
| `metrics` / `topk` | `["Recall", "NDCG"]` / `[10, 20, 50]` | reported metrics |
| `valid_metric` | `Recall@20` | metric for early stopping and for picking the best combination |
| `eval_batch_size` | `4096` | users per full-ranking batch |
| `save_recommended_topk` | `False` | write the top-K lists of every test evaluation to `recommend_topk/` |
| `hyper_parameters` | `["seed"]` | keys to sweep |
| `show_progress` | `False` | tqdm bar per training epoch |

## Training and evaluation protocol

The defaults reproduce the AlphaFree repository.

### Training

- **Sampler (`train_sampling`)**
  - `user` (default): every epoch draws as many samples as there are training interactions. Samples are
    assigned to users cyclically through a random permutation, so every user is visited about equally often.
    The positive is drawn uniformly from the user's training items. The last incomplete batch is dropped.
  - `interaction` (MMRec): every training (user, item) pair appears once per epoch in random order.
- **Negatives (`neg_sample_num`):** drawn uniformly from all items except the user's training items (rejection
  sampling on the GPU). A training batch is `[users, pos_items, neg_items]`, where `neg_items` has shape `(B,)`
  for 1 negative and `(B, N)` for N negatives, and is absent for `0` (in-batch negatives).
- **Loss:** the mean over the batch, as returned by `calculate_loss`.
- **Early stopping:** valid and test are evaluated every `eval_step` epochs. Training stops after
  `stopping_step` evaluations without improvement in `valid_metric`. The reported test result is the one at the
  best validation epoch.
- **Grid search:** every combination is trained from scratch with its own seed. The best combination is chosen
  on **validation**; test is only reported.

### Evaluation

Full ranking over all items for every user who has at least one item in the evaluated split.

| `eval_protocol` | Valid ranks with these items removed | Test ranks with these items removed |
|---|---|---|
| `alphafree` (default) | train + test | train + valid |
| `mmrec` | train | train (+ valid with `mask_valid_for_test`) |

Under `alphafree`, a positive of the evaluated split is never removed, even if it also occurs in another split.
Removed items get the score `-1e10` before the top-K.

Metrics are averaged over the evaluated users, with the definitions of the AlphaFree evaluator. With `G` the
user's positives in the split and `rel_k = 1` if the item at rank k is in `G`:

- `Recall@K = |top-K ∩ G| / |G|`
- `NDCG@K = DCG@K / IDCG@K`, `DCG@K = Σ_{k=1..K} rel_k / log2(k + 1)`, IDCG over `min(|G|, K)` hits

### Reproducibility

`init_seed` seeds Python, NumPy and PyTorch. With `deterministic: True` it also calls
`torch.use_deterministic_algorithms(True, warn_only=True)`, and `main.py` sets `CUBLAS_WORKSPACE_CONFIG`.
Negative sampling uses a dedicated generator seeded at the start of every run. Two runs with the same seed and
config give identical losses and metrics on the same GPU type.

The graph models (LightGCN, SimGCL, XSimGCL, AlphaRec) multiply by the normalized adjacency at every step
([`SymmetricAdjacency`](src/utils/utils.py)). Because the matrix is symmetric, the backward pass is another
product with the same matrix. `deterministic` picks the kernel:

| `deterministic` | Kernel | LightGCN step on Book (3 layers, RTX A6000) | Repeatable |
|---|---|--:|---|
| `True` (default) | weighted `embedding_bag` over CSR rows | 14.6 ms | bit for bit |
| `False` | cuSPARSE CSR SpMM | 5.7 ms | no (differences around 1e-7) |

For comparison, PyTorch's COO `torch.sparse.mm`, which transposes and sorts the matrix at every backward pass,
takes 21.4 ms and is not repeatable either.

## Model hyper-parameters

### AlphaFree ([`configs/model/AlphaFree.yaml`](src/configs/model/AlphaFree.yaml))

The training settings are those of the official code: Adam, learning rate 5e-4, batch 4096, 256 negatives.

| Key | Default | Meaning |
|---|---|---|
| `tau_r` | 0.15 | temperature of the recommendation InfoNCE |
| `tau_a` | 0.2 | temperature of the alignment loss |
| `lambda_align` | 0.2 | weight of the alignment loss |
| `K_c` | 5 | co-occurring candidates per item for the augmentation |
| `sim_b` | `raw` | co-occurrence score: `raw` count, or `cosine` = count / sqrt(deg_i · deg_j) |
| `exclude_self` | `False` | drop the item itself from its candidates |
| `aug_mode` | `both` | input of the augmented view: `both`, `inter` (augmented interactions, original LRs), `rep` (original interactions, augmented LRs), `none` |

Both MLPs map `d_LR → hidden → 64`, with the hidden size `d_LR / 2` for `v3` and `9 · d_LR / 32` for `llama`
(`LM_MLP_RATIO` in [`common/abstract_recommender.py`](src/common/abstract_recommender.py)), as in the official
code. The values tuned for each dataset in the official repository are applied automatically:

| Dataset | `K_c` | `lambda_align` | `tau_a` | `tau_r` |
|---|--:|--:|--:|--:|
| Movie | 5 | 0.2 | 0.2 | 0.15 |
| Book | 5 | 0.2 | 0.1 | 0.15 |
| Video | 10 | 0.05 | 0.01 | 0.2 |
| Baby | 10 | 0.01 | 0.2 | 0.2 |
| Steam | 3 | 0.01 | 0.2 | 0.2 |
| Beauty | 10 | 0.01 | 0.1 | 0.2 |
| Health | 5 | 0.01 | 0.2 | 0.15 |

The augmentation is built once per (`lm_model`, `K_c`, `sim_b`, `exclude_self`) and cached in
`data/<dataset>/preprocessed/<lm_model>_Kc<K_c>_simb<sim_b>_selfexcl<0|1>/` (`user_interact_matrix.npz`,
`aug_user_interact_matrix.npz`, `item_cf_embeds_augmented.npy`; with `split_ratio` the directory name gets a
split suffix). The first run on Beauty or Health takes a few
minutes and about 18 GB of RAM for this step. Only `mlp_origin` is used at inference. The parameter names match
the official checkpoints, which therefore load with `strict=True`.

### AlphaRec ([`configs/model/AlphaRec.yaml`](src/configs/model/AlphaRec.yaml))

| Key | Default | Meaning |
|---|---|---|
| `n_layers` | 2 | LightGCN layers |
| `tau` | 0.15 | InfoNCE temperature (the AlphaRec value for Movies and Books; tune for other datasets) |

Learning rate 5e-4, batch 4096, 256 negatives. AlphaRec keeps a dense `n_users × d_LR` user-LR matrix and
propagates the full graph at every step; the AlphaFree paper reports it as out of GPU memory on Beauty and Health.

### RLMRec ([`configs/model/RLMRec.yaml`](src/configs/model/RLMRec.yaml))

A backbone of this library trained with its own loss plus an alignment with the LRs. The backbone's yaml
(training settings, tuned `dataset_params`) is loaded first, so `-m RLMRec --backbone SimGCL` is SimGCL with
SimGCL's tuned hyper-parameters plus the alignment term; with `--kd_weight 0` it reproduces SimGCL's numbers
exactly. Semantic representations: the dataset's item LRs and, for users, the mean LR of the training history.
The paper uses LLM-generated user / item profiles (GPT-3.5) encoded with text-embedding-ada-002 instead.

| Key | Default | Meaning |
|---|---|---|
| `backbone` | `LightGCN` | `LightGCN`, `SimGCL` or `XSimGCL` |
| `align` | `con` | `con` = RLMRec-Con, `gen` = RLMRec-Gen |
| `kd_weight`, `kd_temperature` | 0.01, 0.2 | `con`: InfoNCE from each user / positive / negative embedding to the MLP-projected LRs (all users, or the batch's items, as negatives) |
| `mask_ratio` | 0.15 | `gen`: share of all nodes whose layer-0 embedding is replaced by a learnable token at each step |
| `recon_weight`, `re_temperature` | 0.1, 0.5 | `gen`: InfoNCE from the MLP-decoded final embeddings of the masked nodes to their LRs |

The defaults are the official Amazon-book values (RLMRec-Gen on SimGCL: `mask_ratio` 0.05,
`re_temperature` 0.2). Like AlphaRec, RLMRec keeps a dense `n_users × d_LR` user-LR matrix; `con` also projects
all users' LRs at every step.

### ID-based baselines ([`MF`](src/configs/model/MF.yaml), [`LightGCN`](src/configs/model/LightGCN.yaml), [`SimGCL`](src/configs/model/SimGCL.yaml), [`XSimGCL`](src/configs/model/XSimGCL.yaml))

All four use ID embeddings only (`is_lr_model: False`), Xavier initialization, BPR with 1 negative, Adam with
learning rate 1e-3 and batch 2048. MF and LightGCN train for up to 1000 epochs ("1000 epochs are sufficient for
LightGCN to converge"), SimGCL and XSimGCL for up to 500.

| Key | Model | Default | Meaning |
|---|---|---|---|
| `reg_weight` | all | 1e-4 | L2 weight on the batch's layer-0 embeddings, `0.5 · ‖·‖² / batch size` as in LightGCN |
| `n_layers` | LightGCN, SimGCL, XSimGCL | 3 / 2 / 3 | propagation layers |
| `eps` | SimGCL, XSimGCL | 0.1 | magnitude of the signed uniform noise added after every layer |
| `lambda_cl` | SimGCL, XSimGCL | 0.2 | weight of the contrastive loss |
| `tau_cl` | SimGCL, XSimGCL | 0.2 | temperature of the contrastive loss |
| `layer_cl` | XSimGCL | 1 | layer contrasted with the final representation (1-indexed) |

The `dataset_params` of the four model files hold the best configuration of the
[tuning below](#tuning-the-baselines) for Movie, Book and Video. The other datasets use the defaults above, which
are not tuned.

### Tuning the baselines

[`scripts/tune_baselines.py`](scripts/tune_baselines.py) tunes MF, LightGCN, SimGCL and XSimGCL with the
search ranges of their papers. It runs one `main.py` process per configuration, with several per GPU, and
selects on validation Recall@20. A staged search starts its next stage as soon as the previous stage has
finished on that dataset.

```bash
python scripts/tune_baselines.py --gpus 0:4,1:4,2:2            # gpu:slots; resumes if started again
python scripts/tune_baselines.py --report                      # best configuration per model / dataset
python scripts/tune_baselines.py --merge                       # result/<MODEL>/<dataset>/: one log + model code
```

The tuning writes `src/log/tuning/<name>/`: `tune.log`, `results.jsonl` (one line per configuration) and
`best.md`. `--merge` writes `result/<MODEL>/<dataset>/`: `<MODEL>-<dataset>.log`, which puts all configurations
of a model and dataset into one log in MMRec's format (one `=========i/N: Parameters:...` section per
configuration, then All Over and BEST), the model code saved by the best run, and `<MODEL>-<dataset>.md`, a
table of every configuration with valid and test Recall@10/20 and NDCG@10/20. `result/README.md` lists the best
configuration of every model per dataset. The runs are separate processes, so the timestamps in a merged log
overlap.

| Model | Search (seed 2026) | Source |
|---|---|---|
| MF | `reg_weight` ∈ {1e-6, …, 1e-2} | BPR gives no grid; the L2 range of LightGCN |
| LightGCN | `n_layers` ∈ {1, 2, 3, 4} × `reg_weight` ∈ {1e-6, …, 1e-2} | LightGCN, Sec. 4.1.2 |
| SimGCL | (a) `lambda_cl` ∈ {0.01, 0.05, 0.1, 0.2, 0.5, 1, 2} with `eps` 0.1, 2 layers; (b) `eps` ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5} at the best `lambda_cl`; (c) `n_layers` ∈ {1, 2, 3} | SimGCL, Sec. 4.3 and Table 3 |
| XSimGCL | (a) `lambda_cl` ∈ {0.01, 0.05, 0.1, 0.2, 0.5, 1} × `eps` ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5}, 2 layers, `layer_cl` 1; (b) `n_layers` ∈ {1, …, 5} × `layer_cl` ∈ {1, …, `n_layers`} | XSimGCL, Sec. 4.3 and Table 4 |

The SimGCL paper shows its λ values only in a figure. The list above is XSimGCL's (same authors) plus 2, the
best value SimGCL reports on Amazon-Book. The jobs use `deterministic: False` (the faster graph kernel) unless
`--deterministic` is given. One job already keeps an RTX A6000 busy; 4 to 8 jobs per GPU add only about 15%
throughput.

Results of `--name tune2026` (file split, seed 2026, 267 configurations, about 13.5 hours on three RTX A6000s
with 4 / 4 / 2 jobs). Test split at the best validation epoch. The last column is Table 1 of the AlphaFree paper
(Recall@20 / NDCG@20):

| Model | Dataset | Best configuration | Best epoch | Valid R@20 | Test R@20 | Test N@20 | AlphaFree paper |
|---|---|---|--:|--:|--:|--:|--:|
| MF | Movie | `reg_weight` 1e-2 | 734 | 0.0982 | 0.0967 | 0.0859 | 0.0580 / 0.0533 |
| MF | Book | `reg_weight` 1e-2 | 784 | 0.0787 | 0.0775 | 0.0637 | 0.0436 / 0.0387 |
| MF | Video | `reg_weight` 1e-2 | 934 | 0.0946 | 0.0939 | 0.0524 | 0.0177 / 0.0095 |
| LightGCN | Movie | `n_layers` 3, `reg_weight` 1e-3 | 704 | 0.1020 | 0.0998 | 0.0888 | 0.0860 / 0.0754 |
| LightGCN | Book | `n_layers` 4, `reg_weight` 1e-4 | 764 | 0.0858 | 0.0847 | 0.0711 | 0.0712 / 0.0597 |
| LightGCN | Video | `n_layers` 2, `reg_weight` 1e-2 | 964 | 0.1033 | 0.1022 | 0.0565 | 0.0732 / 0.0409 |
| SimGCL | Movie | `n_layers` 3, `lambda_cl` 0.05, `eps` 0.1 | 54 | 0.1076 | 0.1063 | 0.0979 | – |
| SimGCL | Book | `n_layers` 3, `lambda_cl` 0.05, `eps` 0.1 | 39 | 0.0860 | 0.0847 | 0.0717 | – |
| SimGCL | Video | `n_layers` 3, `lambda_cl` 0.01, `eps` 0.01 | 24 | 0.0961 | 0.0951 | 0.0533 | – |
| XSimGCL | Movie | `n_layers` 5, `layer_cl` 1, `lambda_cl` 0.1, `eps` 0.1 | 69 | 0.1121 | 0.1104 | 0.1023 | 0.0967 / 0.0866 |
| XSimGCL | Book | `n_layers` 5, `layer_cl` 1, `lambda_cl` 0.1, `eps` 0.05 | 149 | 0.0902 | 0.0884 | 0.0763 | 0.0818 / 0.0690 |
| XSimGCL | Video | `n_layers` 5, `layer_cl` 5, `lambda_cl` 0.01, `eps` 0.01 | 34 | 0.1050 | 0.1041 | 0.0586 | 0.0897 / 0.0500 |

Several optima lie on the edge of the paper ranges: `reg_weight` 1e-2 (the largest) for MF on all three datasets
and for LightGCN on Video, the most layers for SimGCL (3) and XSimGCL (5) on all three, and `lambda_cl` 0.01 (the
smallest) for SimGCL and XSimGCL on Video. MF and LightGCN on Video reach their best validation epoch close to
the 1000-epoch limit.

## Verification against the official AlphaFree release

### Official checkpoints

The official AlphaFree checkpoints, evaluated with LRRec (`--eval_only`), test split:

| Dataset | LRRec Recall@20 | LRRec NDCG@20 | Official README Recall@20 | Official README NDCG@20 |
|---|--:|--:|--:|--:|
| Movie | 0.1263 | 0.1189 | 0.1263 | 0.1190 |
| Video | 0.1114 | 0.0617 | 0.1114 | 0.0616 |
| Beauty | 0.0371 | 0.0205 | 0.0371 | 0.0205 |

```bash
cd src
for ds in amazon_movie amazon_video amazon_beauty_personal; do
  python main.py -m AlphaFree -d $ds -g 0 --eval_only --model_path ../data/pretrained/$ds.pth.tar
done
```

The checkpoints for Book, Baby, Steam and Health are downloaded too but have not been evaluated with LRRec yet.

### Training from scratch

`python main.py -m AlphaFree -d amazon_movie -g 0` (seed 2026, default config), test split at the best
validation epoch:

| Dataset | LRRec Recall@20 | LRRec NDCG@20 | Official code, seed 2026 | Paper |
|---|--:|--:|--:|--:|
| Movie | 0.1253 | 0.1181 | 0.1259 / 0.1183 | 0.1267 / 0.1194 |

The best validation epoch was 209 (valid Recall@20 0.1272). Training took about 17 s per epoch and 1.5 hours in
total on one RTX A6000. This run was made before the `deterministic` option was added, so a new run gives
slightly different numbers. The official-code number is a single retraining of the official repository with
seed 2026.

### Augmentation

The rebuilt augmentation matches the official `preprocessed/` files: the L1-normalized interaction matrix and z+
are identical. The augmented interaction matrix differs in a few entries (1 of 1.34M on Movie, 102 of 2.37M on
Video) because LRRec follows the paper, I⁺ = I ∪ (∪ S_i), and the official code leaves out the explicit ∪ I.

## Code structure

```
LRRec/
├── scripts/
│   ├── download_data.sh              datasets + official AlphaFree checkpoints
│   └── tune_baselines.py             paper-range tuning of MF / LightGCN / SimGCL / XSimGCL
├── requirements.txt
└── src/                              run everything from here
    ├── main.py                       CLI: -m/-d/-g/-s/-t, --eval_only, --<key> <value> overrides
    ├── configs/
    │   ├── overall.yaml              global defaults
    │   ├── dataset/<dataset>.yaml    LR file + language model per dataset
    │   └── model/<MODEL>.yaml        model defaults + dataset_params
    ├── common/
    │   ├── abstract_recommender.py   GeneralRecommender (n_users, n_items, lr_feat), LM_MLP_RATIO
    │   ├── trainer.py                Trainer: optimizer, epochs, early stopping, full-ranking evaluation
    │   ├── loss.py, init.py          losses and initializers (from MMRec)
    ├── utils/
    │   ├── configurator.py           Config: YAML merge, dataset_params, CLI overrides
    │   ├── dataset.py                RecDataset: cf_data/*.txt -> [userID, itemID, x_label]
    │   ├── dataloader.py             TrainDataLoader (sampler + GPU negative sampling), EvalDataLoader (masks, hits)
    │   ├── topk_evaluator.py         Recall / NDCG from GPU hit matrices
    │   ├── metrics.py                metric functions (from MMRec)
    │   ├── quick_start.py            build loaders, grid search, summary.json, --eval_only
    │   ├── logger.py, utils.py       logging, seeding, model lookup, sparse helpers
    └── models/                       alphafree.py, alpharec.py, mf.py, lightgcn.py, simgcl.py, xsimgcl.py
```

The call chain: `main.py` → `quick_start()` → `Config` → `RecDataset` → `TrainDataLoader` and two
`EvalDataLoader`s → for each hyper-parameter combination: `get_model()` → `Trainer.fit()`.

## Adding a model

1. Create `src/models/<name>.py` with a class whose name is exactly the `-m` argument (`MyRec` in `myrec.py`):

   ```python
   import torch
   import torch.nn.functional as F

   from common.abstract_recommender import GeneralRecommender


   class MyRec(GeneralRecommender):
       def __init__(self, config, dataloader):
           super().__init__(config, dataloader)        # sets n_users, n_items, device, lr_feat
           d = self.lr_feat.shape[1]                     # requires is_lr_model: True
           self.mlp = torch.nn.Linear(d, config["embedding_size"])
           self.user_emb = torch.nn.Embedding(self.n_users, config["embedding_size"])

       def calculate_loss(self, interaction):
           users, pos, neg = interaction[0], interaction[1], interaction[2]   # neg: (B,) with neg_sample_num 1
           items = self.mlp(self.lr_feat)
           u = self.user_emb(users)
           pos_scores = (u * items[pos]).sum(-1)
           neg_scores = (u * items[neg]).sum(-1)
           return -F.logsigmoid(pos_scores - neg_scores).mean()

       def full_sort_predict(self, interaction):
           users = interaction[0]
           return self.user_emb(users) @ self.mlp(self.lr_feat).T   # (batch users, n_items)
   ```

2. Create `src/configs/model/MyRec.yaml`:

   ```yaml
   is_lr_model: True        # False for ID-only models
   neg_sample_num: 1
   learning_rate: 0.001
   hyper_parameters: []
   ```

3. Run `python main.py -m MyRec -d amazon_movie -g 0`. There is no registry to edit.

Notes:

- `calculate_loss` returns a scalar. `full_sort_predict` returns the scores of `interaction[0]` against all
  items; the Trainer removes masked items itself.
- The Trainer calls `model.train()` before each epoch and `model.eval()` before evaluation. Models that cache
  item embeddings for evaluation clear the cache in `train()`.
- `self.lr_feat` is a plain tensor, not a parameter or buffer, so it is not saved in checkpoints. Do not modify
  it in place.

## Differences from the source repositories

- **From AlphaFree:** LRRec contains only the paper model. The research extensions of the AlphaFree fork the
  port started from (`fuse_text`, `moe`, `pop_bias`, `lambda_sem`, hard-negative mining, `lr_whiten`, ...) are
  not included. The augmentation options `sim_b`, `exclude_self` and `aug_mode` are kept, with the paper
  defaults. The augmented interaction set follows the paper (see [Augmentation](#augmentation)).
- **From MMRec:**
  - With several hyper-parameter combinations, the best one is selected on validation (MMRec selects on test).
  - Hits are computed on the GPU, and the AlphaFree evaluation protocol is the default.
  - Multimodal-only parts (image/text feature loading, lmdb, cold-start utilities, diagnostics, visualizer)
    are removed.
  - The `user` sampler and multi-negative batches are new.

## Acknowledgements

LRRec builds on the code of [MMRec](https://github.com/enoche/MMRec) and on the data, preprocessing, checkpoints
and model code of [AlphaFree](https://github.com/Minseojeonn/AlphaFree). The AlphaRec model follows
[AlphaRec](https://github.com/LehengTHU/AlphaRec). If you use the datasets or models, please cite the
corresponding papers listed in [Models](#models).

## License

LRRec is released under the [GNU General Public License v3.0](LICENSE), because it is derived from MMRec, which
is GPL-3.0. The datasets, item LRs and checkpoints downloaded by `scripts/download_data.sh` are distributed by
the AlphaFree authors and are not part of this repository.

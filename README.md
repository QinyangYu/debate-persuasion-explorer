# Debate Persuasion Explorer

Debate Persuasion Explorer is a web application that predicts whether a Debate.org voter **switches sides** after reading a debate. It is the final project for DS 7400 Deep Learning.

You can browse 51 held-out debates, or upload your own debate as a JSON file. For any voter, the app shows the predictions of three trained PyTorch networks side by side:

- the HW2 MLP baseline;
- the HW3 global issue-attention model;
- the HW4 Siamese belief encoder.

The data are observational before/after agreement records. A recorded switch is an **observed stance transition**, not proof that the debate caused persuasion.

![The app with an uploaded debate and the three models' predictions](docs/app-screenshot.png)

## What the app does

- **Browse debates.** You can search, filter by category, and sort the 51 test debates. For each debate, the app shows:
  - the debate/debater/voter network, with a before/after toggle;
  - the argument text of every round;
  - research annotations, stored in SQLite.
- **Predict.** Select a voter to see each network's Switch probability, its decision threshold, and its Stay/Switch call. When the after stance is recorded, the app checks each call against what the voter actually did.
  - The **Model inputs** panel lists everything the networks used: the voter's issue coverage, hand-built belief agreement and relative dissonance, and the HW4 encoder's learned belief similarity.
- **Upload a debate.** Use **Upload a debate (JSON)** to load a file in the [format below](#upload-format), or download the [sample file](frontend/public/data/sample_upload.json) first.
  - The app validates the file and lists every problem it finds, so nothing has to be edited in code.
  - The uploaded debate then works like any other debate.
- **Compare models.** A table shows each network's validation and test metrics over five training seeds.
  - It also marks the primary model and how it was chosen.
- **Retrain.** The training lab retrains the HW2 MLP with your hyperparameters and shows live loss curves and metrics.
  - A validation quality gate replaces the active model only when the new one is at least as good.

## Quick start

You need Node.js 20 or later and Python 3.10 or later. Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.10,<3.0"
.\.venv\Scripts\python -m pip install -r .\backend\requirements.txt
.\.venv\Scripts\python -m uvicorn backend.app:app --port 8000
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

If PowerShell blocks scripts, use `npm.cmd install` and `npm.cmd run dev`. Then open [http://localhost:5173](http://localhost:5173). The API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

**Docker alternative:** run `docker compose up --build`, then open [http://localhost:5173](http://localhost:5173).

The trained weights are committed in `backend/model/`, so no training is needed to run the app:

| File | Model |
|---|---|
| `transition_mlp.pt` | HW2 MLP (the training lab retrains this file) |
| `hw3_global_attention.pt` | HW3 global issue attention |
| `siamese_belief.pt` | HW4 Siamese belief encoder (pretrained, frozen) |
| `models.json` | Which models the app serves, and the primary model |

## Upload format

An upload is one JSON object that describes one debate:

```json
{
  "title": "The death penalty should be abolished",
  "category": "Politics",
  "participants": [
    {"username": "debater_a", "position": "PRO"},
    {"username": "debater_b", "position": "CON"}
  ],
  "rounds": [
    {"round": 1, "arguments": [
      {"side": "PRO", "text": "Opening argument for PRO."},
      {"side": "CON", "text": "Opening argument for CON."}
    ]}
  ],
  "voters": [
    {"username": "voter_1", "before": "PRO", "after": "CON"},
    {"username": "voter_2", "before": "CON"}
  ],
  "profiles": {
    "voter_1": {
      "political_ideology": "Liberal",
      "religious_ideology": "Agnostic",
      "elo_ranking": "2,500",
      "number_of_all_debates": 12,
      "number_of_voted_debates": 40,
      "big_issues": {"Death Penalty": "Con", "Gun Rights": "Pro"}
    }
  }
}
```

**Required fields:**

- `title` and `category`;
- exactly one PRO and one CON participant;
- at least one round with argument text;
- at least one voter with a `username` and a `before` stance of `PRO` or `CON`.

**Optional fields:**

- `after` (`PRO`, `CON`, or `TIE`). Without it, the app still predicts but cannot check the prediction.
- `profiles`, which maps usernames (voters or debaters) to Debate.org profiles.
  - `big_issues` uses the 48 Debate.org issue names, with the values `Pro`, `Con`, `Und`, `N/O`, or `N/S`.
  - A missing profile or a missing issue counts as unanswered, as in the training data.

**Validation:**

- The file may be at most 5 MB, with at most 2,000 voters, 20 rounds, and 500,000 characters of argument text.
- An invalid file is rejected with a list of the problems found.
- A valid file can still produce warnings, for example an unknown category, an unknown issue name, or a voter without a profile.
- Uploads are kept in server memory only (the last 50) and are never written to disk.

## Task and data

The task is binary classification for a voter–debate pair: **Stay** (`PRO -> PRO` or `CON -> CON`) or **Switch** (`PRO -> CON` or `CON -> PRO`). Only voters who were PRO or CON both before and after the debate have a label.

The data come from the DDO dataset, split by debate so that no debate appears in two splits:

| Split | Pairs | Switchers | Use |
|---|---:|---:|---|
| Training | 54,938 | 6.2% | fitting the networks and the pretraining |
| Validation | 9,496 | 6.4% | best epoch, decision threshold, and every model choice |
| Test | 1,863 (51 debates) | 12.4% | final evaluation only; these are the debates shown in the app |

The primary metric is **Switch PR-AUC** (average precision). A random ranking scores the switch rate.

## Models

All three networks share the HW2 MLP head and its training:

```text
n input features -> Linear(n, 128) -> Tanh -> Dropout(0.3) -> Linear(128, 2) -> softmax (Stay, Switch)
```

**Shared training setup:**

- class-weighted cross-entropy and AdamW (learning rate 0.001, weight decay 0.01);
- batch 128 and 60 epochs;
- the epoch with the best validation PR-AUC is kept;
- the decision threshold is tuned for balanced accuracy on validation debates that pass the test set's selection rule.

The 188 HW2 input features are:

- debate structure and category;
- 64 hashed argument-text features;
- the voter's profile and activity;
- debater strength;
- the voter's stances on the 48 Debate.org "big issues" (+1 Pro, −1 Con, 0 undecided or unanswered);
- six belief features.

The three networks differ **only in how they measure belief similarity** between the voter `v` and the two debaters: the one the voter backed before the debate (`same`) and the opponent (`opp`).

**HW2 MLP (baseline, 24,450 parameters).** This model uses hand-built agreement over the issues that both people answered:

```text
a_k = mean over shared answered issues i of v[i] * d_k[i]      (k = same, opp)
D   = a_opp - a_same                                           relative dissonance
```

**HW3 global issue attention (24,498 parameters).** This model learns one weight per issue, `pi = softmax(b)`, shared by all debates. It recomputes the agreement as a weighted mean over the shared issues: `A_k = sum_i pi[i] m_k[i] v[i] d_k[i] / sum_i pi[i] m_k[i]`. These weighted features replace the hand-built ones.

**HW4 Siamese belief encoder (26,930 parameters).** One encoder `E`, shared by all three people, maps each 48-issue stance vector to a 16-dimensional belief embedding:

```text
E: 48 -> Linear -> Tanh (32) -> Linear -> 16
s_same = cos(E(v), E(d_same)),   s_opp = cos(E(v), E(d_opp)),   D' = s_opp - s_same
```

The three learned values are added to the 188 features. Because the encoder sees the whole stance vector, two people can be close in the embedding even when they answered different issues. HW2 and HW3 can compare only shared issues.

**Masked-stance pretraining.** Before the encoder sees any Switch label, it learns from people's stances alone:

1. The data are the 7,342 distinct stance vectors of training-split voters and debaters who answered at least four issues.
2. In each vector, every answered issue is hidden with probability 0.3 (at least one per vector).
3. A linear decoder predicts the hidden stances from `E`'s embedding, with binary cross-entropy on the hidden issues only.
4. Training runs for 40 epochs.

**Check:** on the 547 distinct validation-split stance vectors that do not occur in the pretraining data, the encoder recovers **77.2%** of the hidden stances. A per-issue majority guess recovers 65.7%.

We trained three HW4 variants:

- `siamese`: the encoder starts at random and learns from the Switch labels.
- `siamese_pretrained`: the encoder starts from pretraining and is fine-tuned with the labels.
- `siamese_frozen`: the encoder starts from pretraining and stays fixed; only the head is trained (24,834 trainable parameters).

![Architecture](outputs/hw4/figures/fig1_architecture.png)

**Primary model.** The rule was fixed before the results were known: the app's primary model is the variant with the highest mean validation PR-AUC over five seeds. Each exported model is its variant's best-validation seed.

- The rule selected **HW3 global issue attention** (seed 7401).
- The app's HW4 model is `siamese_frozen` (seed 7402), the best HW4 variant on validation.
- The app's HW2 model is the saved HW2 model.

## Results

Switch PR-AUC and test metrics are means ± SD over seeds 7400–7404. "Δ" is the same-seed difference in validation PR-AUC from HW2, with the number of seeds in which the model was better.

| Model | Validation PR-AUC | Test PR-AUC | Test balanced acc. | Test Switch F1 | Δ vs HW2 (seeds better) | Train / validation loss, epoch 60 |
|---|---:|---:|---:|---:|---:|---:|
| HW2 MLP | 0.299 ± 0.004 | 0.386 ± 0.018 | 0.681 | 0.332 | | 0.336 / 0.586 |
| **HW3 global attention** (primary) | **0.301 ± 0.005** | 0.387 ± 0.019 | 0.685 | 0.332 | +0.0025 (5/5) | 0.335 / 0.583 |
| HW4 Siamese | 0.285 ± 0.004 | 0.385 ± 0.018 | 0.694 | 0.359 | −0.0133 (0/5) | 0.280 / 0.733 |
| HW4 Siamese + pretraining | 0.280 ± 0.003 | 0.373 ± 0.018 | 0.673 | 0.323 | −0.0181 (0/5) | 0.273 / 0.750 |
| HW4 Siamese, pretrained + frozen | 0.294 ± 0.005 | 0.374 ± 0.015 | 0.679 | 0.325 | −0.0042 (1/5) | 0.329 / 0.589 |

- **The learned belief encoder did not beat the hand-built features.**
  - The encoders trained on Switch labels overfit: their validation loss rises to 0.73–0.75, against 0.59 for HW2. A debater's 48-issue stance vector is close to unique, so a trainable encoder can memorize individual debaters.
  - Fine-tuning moves the pretrained encoder far from its starting point, so pretraining alone does not help.
  - Freezing the pretrained encoder removes the overfitting, but it adds no signal beyond the hand-built relative dissonance.
- **The coverage hypothesis is not supported.** The learned embedding was expected to help voters who answered few issues. It does not (validation PR-AUC):

  | Voter answered | Pairs (switchers) | HW2 | HW3 | HW4 frozen |
  |---|---:|---:|---:|---:|
  | 0 issues | 2,571 (199) | 0.215 | 0.216 | 0.212 |
  | 1–24 issues | 2,701 (218) | 0.390 | 0.391 | 0.385 |
  | 25–48 issues | 4,224 (195) | 0.272 | 0.279 | 0.269 |

- **The test set is too small to separate the models.** It has 231 switchers in 51 debates. All five models score 0.37–0.39 test PR-AUC, roughly three times the 12.4% that a random ranking scores.

![Same-seed differences](outputs/hw4/figures/fig2_paired_differences.png)

![Learning curves](outputs/hw4/figures/fig3_learning_curves.png)

**Failure analysis: the models score the voter more than the debate.**

- Over the 174 test voters with at least three test debates, 62–65% of the variance in predicted probability lies between voters. For observed switching, the share is 39%.
- Within a voter, the models rank that voter's switches above their stays less well (ROC-AUC 0.72–0.74) than they rank pairs overall (0.76–0.78).
- For example, `pcmbrown` is predicted to switch in all ten of their test debates (probability 0.865–0.997) but switched in six.

Full tables are in [`outputs/hw4/results.md`](outputs/hw4/results.md). The success and failure examples, chosen by a fixed rule, are in [`outputs/hw4/examples.md`](outputs/hw4/examples.md).

## Reproduce the experiments

The committed background cache and test debates are enough to reproduce every number above:

```powershell
.\.venv\Scripts\python -m pip install matplotlib                 # needed only for the figures
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m training.hw4_experiments               # 5 models x 5 seeds -> outputs/hw4/runs/, outputs/hw4/models/
.\.venv\Scripts\python -m training.export_hw4_models             # app models and primary model -> backend/model/
.\.venv\Scripts\python scripts\hw4_analysis.py                   # results.md, examples.md, summary.json, figures 2-4
.\.venv\Scripts\python scripts\hw4_diagram.py                    # figure 1
```

- **Run time.** Each run takes 1–2 minutes on a CPU, so all 25 runs take about 35 minutes. Use `--variants siamese_frozen --seeds 7400` to run a subset.
- **What the seed controls.** The seed sets the initialization, the dropout masks, the batch order, and the pretraining masks. The data split (seed 7400) and the hyperparameters are fixed for every run.
- **Checkpoints.** The 25 checkpoints in `outputs/hw4/models/` are not committed; the experiment runner recreates them.
- **Earlier stages.** `python -m training.train` retrains the HW2 model. `python -m training.hw3_experiments` and `scripts\hw3_analysis.py` reproduce HW3 ([`outputs/hw3/results.md`](outputs/hw3/results.md)).

To rebuild the training cache and the test-set profiles from the raw DDO files:

```powershell
.\.venv\Scripts\python .\scripts\preprocess_training_data.py --raw-dir "..\DDO_dataset\01_rawdata"
.\.venv\Scripts\python .\scripts\preprocess_hw1.py --raw-dir "..\DDO_dataset\01_rawdata" --profiles-only
```

## Project layout

```text
backend/                 FastAPI app: prediction, upload validation, training lab, and annotations
  model/                 Trained weights of the three app models and models.json
frontend/                React/Vite application
  public/data/           The 51 test debates and sample_upload.json
training/                Features, the HW2 MLP, HW3 issue attention, HW4 belief encoder, and experiment runners
outputs/                 Data audit and results
  hw3/, hw4/             Per-run results, tables, examples, and figures
scripts/                 Raw-data preprocessing, validation, analysis, and figures
tests/                   Data, model, belief-encoder, and upload tests
```

## Data

The project uses the DDO dataset that Esin Durmus and Claire Cardie collected from Debate.org. It contains debate metadata, argument rounds, audience votes, and user profiles, including each user's stance on 48 big issues.

- The files were downloaded from the Figshare record [Dataset for "Neural embedding of beliefs reveals the role of relative dissonance in human decision-making"](https://doi.org/10.6084/m9.figshare.28326899), which credits the original DDO dataset.
- The relative-dissonance feature follows that paper.
- The full audit found 78,376 debates, 199,210 vote records, 66,297 strict before/after transitions, and 4,239 observed switchers ([`outputs/audit_summary.json`](outputs/audit_summary.json)).

## Limitations

- Debate.org users are self-selected. Before/after stances are self-reported, and they do not establish causal persuasion.
- Profiles are snapshots from data collection time, not from the time of each debate.
- The test debates were selected to have at least five strict voters and at least one switcher. Their switch rate (12.4%) is twice the corpus rate, and with 231 switchers the test metrics are noisy.
- The models rely heavily on a voter's general tendency to switch (see the failure analysis). A single global threshold therefore flags high-propensity voters in every debate.
- Predictions for uploaded debates are only as good as the profiles supplied. A voter without a profile is scored with no belief information.

## AI use

Codex and Claude Code were used for code development, documentation, and brainstorming. The author led the brainstorming, reviewed and evaluated every proposal, and made the design decisions and judgments.

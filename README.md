# E000100 — Which tensors of a ternary character GPT should stay full precision? Embedding and output head, attention and MLP matrices ternarised separately

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000100 |
| Techniques | ternary quantization-aware training (absmean, straight-through), ablation by tensor group, AdamW, independent tuning draws per arm, one-sided Welch tests with Holm |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Pre-registered, equal-budget toggling of tensor groups (12 independent tuning trials of 3 seeds per arm, 16 final seeds) with Holm over two margins that both pass with room: all minus hid +0.0836 [+0.0520, +0.1152] against 0.03 and attn minus mlp -0.0667 [-0.0995, -0.0338] against 0.02; Gives numbers where the searches found none: the loss and storage cost of each group (embedding and head: +0.084 nats/char for 240 kilobits; MLP only +0.112 against attention only +0.045 against the full-precision reference), plus the sub-additivity of the attention and MLP penalties (+0.056); Reproduces the ternary penalty of E000029 at d_model 128 within the usual spread (0.1008 here against 0.118 there) with new seeds and a new tuning draw / − One small character GPT (0.84 million parameters, d_model 128), one corpus, 1 500 steps and one ternary scheme (absmean, one scale per matrix); with 65 characters the embedding and head are 2% of the parameters, so the cost of ternarising them in a subword model with a large vocabulary is not measured; The all and mlp arms have a heavy right tail (3 to 4 of 16 seeds clearly worse), so the Welch means are sensitive to a few seeds; the medians agree, but the tail was not pre-registered and its cause (training instability of a ternary head or of ternary MLP matrices) was not investigated; Only the margins 0.03 and 0.02 nats/char were tested; the kilobit storage is a closed-form estimate, not a measured memory footprint or a speed-up, and nothing here says what to do with a tied embedding or per-row scales |
| Potential benefits | A concrete rule for small ternary language models: keep the embedding and the output head in full precision (ternarising them cost +0.084 nats/char for a 240-kilobit saving), and if only one group can be ternary, the attention matrices cost about 40% of what the MLP matrices cost in loss (+0.045 against +0.112) while the MLP gives the larger saving |
| Processing time | 01:30:02 |
| Conclusion | H1 is supported: both pre-registered contrasts are shown. T1: making the token embedding and the output head ternary as well costs +0.0836 nats/char [+0.0520, +0.1152] beyond the model with only the hidden matrices ternary (all 1.8031 against hid 1.7195; Holm p = 0.002, against the 0.03 margin), for a storage saving of only 240 kilobits (13.3% of the hid model). T2: ternarising only the MLP matrices costs 0.0667 nats/char more than ternarising only the attention matrices (mlp 1.7306, attn 1.6639; difference -0.0667 [-0.0995, -0.0338] for attn minus mlp, Holm p = 0.004, against the 0.02 margin), although the MLP holds twice the ternary weights and is the larger storage saving (13148 to 5588 kilobits against 9368). Penalties against the full-precision reference (1.6187): attn +0.0452, hid +0.1008, mlp +0.1119, all +0.1844 nats/char; attention plus MLP penalties exceed the penalty of both together by 0.056 (exploratory). Both the all and the mlp arms have a right tail of 3 to 4 slower seeds out of 16 (the standard deviations 0.058 and 0.060 against 0.010 to 0.015 for the others), so the means are pulled up; the medians give the same ordering and larger gaps (all minus hid +0.058, mlp minus attn +0.044). The expectation written before the run was right on T1 and, for T2, on the side of mlp being worse. No run diverged (80 final runs). |
| Concluded on | 2026-12-26 |
| Fields that may benefit | quantization, transformers |
| Relevance at conclusion | 2.35 |
| Relevance at last commit | 2.35 |
| DOI (Zenodo) | [10.5281/zenodo.25664525](https://doi.org/10.5281/zenodo.25664525) (all versions); v1.0.0: [10.5281/zenodo.25664526](https://doi.org/10.5281/zenodo.25664526) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000100](https://huggingface.co/datasets/Vigomba/experimentsAI-E000100) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.35 · ERS at last commit: 2.35 · Total processing time: 01:30:01 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000100` before the first tuning run.

## 1. Intention and hypothesis

BitNet b1.58 ternarises the linear layers of the transformer and keeps the embedding and the output head at higher precision by design, because sampling needs high-precision probabilities [1]; a 2025 paper on a BitNet variant of Mamba quantizes the embedding and head too with a BitEmbedding layer and reports performance comparable to full precision, without ablation numbers in the snippet [2]; a systems paper keeps attention in higher precision and applies ternary kernels to MLP blocks only [3]. The searches of 2026-12-26 found no controlled, seeded ablation that toggles the embedding-and-head group and the attention-versus-MLP groups separately at small scale, which this experiment provides on the character GPT of E000029 (ternary penalty 0.118 nats/char at d_model 128 with AdamW when only the hidden matrices are ternary).

- **Model (as E000029, d_model 128):** 4 layers, 4 heads, context 128, dropout 0.1, Tiny Shakespeare character level (90% / 5% / 5% contiguous split), untied token embedding and output head. Ternary = absmean (BitNet b1.58, one scale per matrix, straight-through estimator, latent weights in fp32). The position embedding and the LayerNorms always stay in full precision.
- **Arms (5):** `fp` (all full precision, reference); `hid` (qkv, proj, fc and out of the 4 blocks ternary; the E000029 model); `all` (`hid` plus the token embedding and the output head ternary); `attn` (only qkv and proj ternary); `mlp` (only fc and out ternary).
- **Training and tuning:** AdamW, batch 64, 1 500 steps, 5% warm-up and cosine to 10%, bf16 autocast; weight decay on the block matrices and, when ternary, on the latent embedding and head; **12 independent random-search trials per arm** (own random stream per arm; lr log-U[1e-4, 1e-2], weight decay log-U[1e-3, 0.3], beta2 U[0.9, 0.999]), each trained with the 3 tuning seeds 1000 to 1002 for 1 500 steps and scored by the mean validation loss; the best trial is used for **16 final seeds** (0 to 15), test loss in nats per character after the last step. A diverged run is scored 10.0 and counted.
- **Confirmatory (Holm over 2):** **T1** `all` − `hid` > 0.03 nats/char (one-sided Welch-Satterthwaite against the shift 0.03); **T2** |`attn` − `mlp`| > 0.02 nats/char (two one-sided Welch tests against +0.02 and −0.02; p = the smaller one). **H1** = T1 and T2.
- **Exploratory (uncorrected):** the penalty of each arm against `fp`, additivity of the attention and MLP penalties (`attn` + `mlp` − `hid`), storage in kilobits per arm (ternary tensors at 1.58 bits per weight plus a 16-bit scale per tensor, others at 16 bits; closed form), seconds per run, divergences.
- **Expectation written before the run:** the embedding and head carry few parameters (16 640 of about 0.84 million, 2%) but sit at the input and output of the signal; I expect T1 to hold, with a loss increase of several hundredths of a nat; for attention against MLP I have no strong prior: the MLP holds twice as many ternary weights (8 d² against 4 d² per block), which would make `mlp` worse, while attention is reported as fragile in other settings; I think T2 is about as likely as not.
- **Disclosure:** the analysis was tested on synthetic data, and after the pre-registration commit and before any tuning or final run I ran a 100-step test of each arm with one fixed untuned configuration (validation losses at 100 steps: fp 2.55, hid 2.52, all 2.89, attn 2.50, mlp 3.03, one untuned configuration; recorded in `logs/runs.jsonl`; not used for any decision, but I saw that the untuned `all` and `mlp` arms were the worst at that length, which is why I now think T1 is likely and that `mlp` may be worse than `attn`); I know the E000029 penalty of the `hid` model at d_model 128 (0.118 nats/char).
- **Literature (two real searches, 2026-12-26):** BitNet b1.58 [1], the BitEmbedding paper [2], a draft-model study keeping attention in higher precision [3] and TernaryLM [4]; none gives a seeded toggle of the embedding-and-head group or of attention against MLP.

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (about 1.1 MB, downloaded on first use), character level, 90% / 5% / 5% contiguous train / validation / test split; tuning uses the validation part, final runs the test part; batches are random windows of 129 characters.

### 2.2 Model and schedule
As described above (`src/model.py`, `src/main.py`); the vocabulary has 65 characters, so the token embedding and the output head have 8 320 weights each.

### 2.3 Reproduce
```bash
cd experiments/E000100-ternary-gpt-which-tensors
uv sync --frozen && bash scripts/reproduce.sh
```
Tiny Shakespeare is downloaded on first use (about 1.1 MB).

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 80 final runs (16 seeds in each of 5 arms), 0 diverged; tuned configurations in `configs/best_*.yaml`.

### 3.1 Test loss by arm, penalties and the confirmatory contrasts

| Arm | n | Test loss mean ± std (nats/char) | penalty vs fp (95% CI) | Storage (kilobits) | Train s / run | Diverged |
|---|---|---|---|---|---|---|
| fp | 16 | 1.6187 ± 0.0095 | — | 13148 | 16 | 0 |
| hid | 16 | 1.7195 ± 0.0127 | +0.1008 [+0.0927, +0.1090] | 1808 | 22 | 0 |
| all | 16 | 1.8031 ± 0.0584 | +0.1844 [+0.1530, +0.2158] | 1568 | 22 | 0 |
| attn | 16 | 1.6639 ± 0.0150 | +0.0452 [+0.0360, +0.0543] | 9368 | 19 | 0 |
| mlp | 16 | 1.7306 ± 0.0604 | +0.1119 [+0.0794, +0.1443] | 5588 | 19 | 0 |

Confirmatory (Holm over 2)

| Test | estimate (nats/char) | 95% CI | df | p (raw, one-sided) | p (Holm) | result |
|---|---|---|---|---|---|---|
| T1 all - hid > 0.03 | +0.0836 | [+0.0520, +0.1152] | 16.4 | 0.001185 | 0.002369 | shown: adding the embedding and head costs more than 0.03 |
| T2 abs(attn - mlp) > 0.02 | -0.0667 | [-0.0995, -0.0338] | 16.8 | 0.004043 | 0.004043 | shown: attention-only and MLP-only differ by more than 0.02 |

H1 (T1 and T2): **supported**

Exploratory (uncorrected)

- Penalties against fp: attn +0.0452, mlp +0.1119, hid +0.1008, all +0.1844 nats/char; additivity: attn + mlp - hid = +0.0562.
- Storage: embedding and head ternary saves 240 kilobits (13.3% of the hid model); all ternary arms against fp: hid 13.8%, all 11.9%.


**Reading by the pre-registered rule:** T1 (all minus hid > 0.03) is shown, +0.0836 [+0.0520, +0.1152], Holm p = 0.002; T2 (|attn minus mlp| > 0.02) is shown, attn minus mlp -0.0667 [-0.0995, -0.0338], Holm p = 0.004; **H1 is supported**. The ternary penalty of the plain hidden-matrix model is +0.1008 [+0.0927, +0.1090] (E000029 reported 0.118 at this width), so the reference is in line with the parent.

### 3.2 Exploratory comparisons (uncorrected)
- Medians of the 16 final seeds: fp 1.6187 (mean), hid 1.7190, all 1.7765, attn 1.6630, mlp 1.7070, so the medians give all minus hid +0.058 and mlp minus attn +0.044; the means are pulled up by the right tails of `all` (seeds up to 1.956) and `mlp` (up to 1.856), against ranges of 0.046 and 0.057 in `hid` and `attn`.
- Tuned validation losses (mean of 3 seeds, best of 12 trials): fp 1.4729, attn 1.5075, mlp 1.5642, hid 1.5927, all 1.6598; the median trial is much worse for the ternary arms with the attention matrices (attn 2.05, hid 1.88, all 1.79, mlp 1.95 against fp 1.65), so a large part of the search space of learning rates is unstable for ternary models.
- Best learning rates: fp 0.0041, mlp 0.0054, hid 0.0077, attn 0.0084, all 0.0099, i.e. the more tensors are ternary, the higher the tuned learning rate (not tested for significance).
- Penalties against fp: attn +0.0452, mlp +0.1119, hid +0.1008, all +0.1844; additivity: attn + mlp - hid = +0.0562 (ternarising both costs less than the sum of the parts).
- Seconds per run: fp 16, attn 19, mlp 19, hid 22, all 22.

#### Exploratory and unexpected findings
- Ternarising both attention and MLP is sub-additive: the penalty of `hid` (0.1008) is 0.056 below the sum of the single-group penalties (0.1571), which suggests that the cost of the two groups overlaps (for instance through shared loss of resolution) and not that they add up.
- The embedding and head are 2% of the parameters but ternarising them costs 0.084 nats/char, more than ternarising all the attention matrices (0.045); the cost per kilobit saved is about 0.35 nats/char per 1000 kilobits for the embedding and head against about 0.012 for attention (closed-form storage).

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 16 final seeds vary the initialization, the order of the training batches and the dropout masks; the data split is the fixed contiguous Tiny Shakespeare split (there is no random train/validation/test split to vary), so the intervals do not cover other corpora or splits. The tuning seeds vary the initialization and batches on the validation part.
- **Tuning.** Every arm has its own 12 independent random-search trials with 3 tuning seeds at the final length, an equal budget (independent tuning draws, i.e. random-search trials); with 12 trials the tuned optimum is noisy, so a few thousandths of a nat of any difference may come from tuning; the ranges were set for the E000029 model.
- **Ternary embedding.** One absmean scale per embedding table and per head matrix, and an untied head, is one way to ternarise them; per-row scales, a tied head or a larger vocabulary (this one has 65 characters, so the embedding and head are 2% of the parameters, much less than in a subword model) would change the size of the effect; the result does not transfer to word-piece vocabularies.
- **Weight decay of the latent embedding.** It is applied only when the table is ternary; the full-precision embedding has none, as in E000029.
- **Margins.** 0.03 and 0.02 nats/char are the queue's pre-set sizes; different margins give different verdicts, and the point estimates with intervals are reported.
- **Scale.** About 0.84 million parameters, 1 500 steps, one corpus, one width; no claim about larger models.
- **Multiple comparisons.** Two confirmatory tests with Holm; the other comparisons are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The right tails in `all` and `mlp` (3 to 4 of 16 seeds clearly worse) were not anticipated; the confirmatory Welch tests use the means and pass, and the medians pass with larger gaps; the cause of the tails was not studied. Storage is a closed-form estimate.

### 3.5 Findings registered
- **F-187 (positive):** ternarising the embedding and the head costs +0.0836 nats/char [+0.0520, +0.1152] beyond the ternary hidden matrices for 240 kilobits saved.
- **F-188 (positive):** ternarising only the MLP costs 0.0667 nats/char more than ternarising only attention [0.0338, 0.0995]; penalties +0.045 (attention) and +0.112 (MLP) against full precision, sub-additive by 0.056.

## 4. Paper draft

**Abstract.** BitNet b1.58 keeps the embedding and output head in higher precision, a BitNet variant of Mamba quantizes them, and a draft-model study keeps attention in higher precision, but we found no seeded, equal-budget toggle of these groups. In a 0.84-million-parameter character GPT on Tiny Shakespeare with absmean ternary weights, 12 independent tuning trials per arm and 16 final seeds, ternarising the token embedding and untied head on top of the hidden matrices raises the test loss by 0.084 nats/char (95% CI [0.052, 0.115]; margin 0.03; Holm p = 0.002) and saves 240 kilobits (13%), and ternarising only the MLP matrices is 0.067 nats/char worse than ternarising only the attention matrices ([0.034, 0.100]; margin 0.02; Holm p = 0.004). The penalties against full precision are +0.045 (attention only), +0.112 (MLP only), +0.101 (both) and +0.184 (everything). Scope is one small model, one corpus and one ternary scheme.

**Discussion.** In this small ternary GPT the cheapest tensors to leave in full precision are the embedding and the output head, which hold 2% of the parameters and 13% of the ternary model's storage but carry a loss penalty of 0.084 nats/char when ternarised, and the MLP matrices are the costlier group to ternarise (+0.112 against +0.045 for attention), although they offer the larger saving. The two groups are not additive. The results concern one model, one corpus and one ternary scheme, and two arms show a heavy right tail that was not studied.

**Conclusion.** Both pre-registered contrasts are shown: the embedding and head should stay in full precision in this setting, and attention is the group that costs least to ternarise.

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a controlled ablation of a known design choice, with no seeded toggle found by the searches, scored 2.0; E: 16 seeds, two contrasts shown with room, one corpus and one width, heavy tails in two arms, scored 3.0 (anchor 5 needs 10 seeds and 2+ datasets); A: "10% gain on a standard benchmark" = 3 and "gain only in a narrow toy setting" = 1; a design rule in a small model with a measured but small-scale cost, scored 1.5; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.0 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·3.0 = 0.500 + 0.750 + 0.450 + 0.125 + 0.225 + 0.300 = 2.350. ERS = **2.35** (N 2.0, E 3.0, R 3.0, T 1.25, A 1.5, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-26 searches (snippet-level) found BitNet b1.58 keeping the embedding and head at higher precision, a BitNet-Mamba variant quantizing them with a BitEmbedding layer without ablation numbers, and papers keeping attention in higher precision, but no seeded, equal-budget toggle of these groups: a known design question answered by a controlled ablation, not a new method. |
| E evidence | 3.0 | Both pre-registered contrasts are confirmed with Holm correction and room against their margins (0.0836 against 0.03 and 0.0667 against 0.02, 16 seeds per arm, equal tuning, effect sizes above 1), but with one corpus, one width and one scheme, and with a heavy right tail in two arms that pulls the means (the medians agree). |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 703020f2); one-command script; Tiny Shakespeare download only; 01:30:01 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small character model; no application. |
| A applicability | 1.5 | A usable rule for small ternary models (keep the embedding and head in full precision; attention is the cheaper group to ternarise), but with a 0.84-million-parameter character model and a 65-symbol vocabulary the gain of acting on it is a design choice, not a measured saving in a product. |
| C timeliness | 3.0 | Ternary and 1.58-bit language models are an active topic, with several 2025 and 2026 papers on embeddings, heads and attention precision in the searches. |

Search queries: "BitNet b1.58 ternary quantization embedding and lm_head keep full precision ablation small transformer"; "ternary quantization attention versus MLP layers sensitivity which transformer layers to keep higher precision".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-26: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000093 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.48 |
| E000094 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.55 |
| E000096 | 3.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.5 | 2.65 |
| E000097 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.55 |
| E000098 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.55 |
| **E000100 (this)** | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.35 |

- WARN: R: sentence identical to E000093: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Ma et al. (2024), The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (arXiv:2402.17764).
2. BitNet for Mamba with BitEmbedding (COLING 2025, aclanthology 2025.coling-main.316).
3. A speculative-decoding study keeping attention in higher precision (arXiv:2610.28671).
4. TernaryLM (arXiv:2602.07374).
5. E000029 (this repository), parent.

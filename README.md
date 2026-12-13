# Word2Vec Embeddings + NER on CoNLL-2003

End-to-end NLP notebook that:
1) trains **Word2Vec-style embeddings from scratch** (negative sampling), and
2) applies **Named Entity Recognition (NER)** using two approaches:
	 - a simple **Neural Network** classifier, and
	 - a **Hidden Markov Model (HMM)** with **Viterbi decoding**.

The work uses the **CoNLL-2003** dataset via Hugging Face Datasets.

## Why this project (CV summary)
- Built a full NLP pipeline: dataset loading → preprocessing → embedding training → sequence labeling.
- Implemented core ML primitives manually (e.g., sampling table, negative sampling, training loop) to demonstrate fundamentals.
- Compared probabilistic sequence modeling (HMM) vs. neural modeling for NER.

## What’s inside
- `word2vec_ner_conll2003.ipynb` — main notebook
	- Load and preprocess CoNLL-2003 tokens
	- Define hyperparameters
	- Build word-index dictionaries
	- Train Word2Vec-style embeddings (negative sampling)
	- Plot training losses
	- Save embeddings + mappings
	- Word analogy / similarity checks
	- **Part 2:** NER using a Neural Network
	- **Part 2:** NER using an HMM
		- transition / emission / initial probabilities
		- Viterbi algorithm
	- Comparison section

## Methods (high level)
### Word2Vec-style training
- Preprocessing: lowercase, keep alphabetic tokens.
- Vocabulary building and word→index mapping.
- Negative sampling:
	- sampling table based on token frequency
	- extracting negative examples per center/context pair
- Skip-gram with dynamic window, unigram^0.75 sampling table (1e6 entries), linear learning-rate decay.
- Optimization: hand-written SGD training loop in pure NumPy (no autograd).

### NER
- Neural model: feed-forward classifier over the concatenated embeddings of a ±2-token window (5 × 100 = 500-d input), BatchNorm → 512 → 256 → 128 → 9, class-weighted cross-entropy (square-root inverse frequency), AdamW + cosine LR schedule, early stopping on validation accuracy.
- HMM model:
	- estimates transition $P(y_t \mid y_{t-1})$, emission $P(x_t \mid y_t)$, and initial $P(y_0)$
	- decodes the best tag sequence with Viterbi.

## Results

All numbers below come from a single full run of the notebook on Kaggle (GPU for the FFNN; Word2Vec is NumPy/CPU). The notebook is committed with these outputs saved, so they render on GitHub without re-running, and the plots are also in [`results/`](results/). NER metrics are **token-level** (scikit-learn), not entity-level (seqeval), and are measured on the CoNLL-2003 **test** split.

### Setup

| Item | Value |
|---|---|
| Word2Vec corpus | 20,305 sentences, 227,157 tokens, vocab 19,828 |
| Word2Vec hyperparameters | dim 100, window 5, 10 negatives, 10 epochs, LR 0.025 → 0.0001 |
| NER tokens | train 203,621 / val 51,362 / test 46,435 |
| Tag set | 9 BIO classes (O, B/I-PER, B/I-ORG, B/I-LOC, B/I-MISC) |
| FFNN | 424,689 parameters, ±2-token window, early stopped at epoch 13 (best val acc 0.9165 at epoch 9) |
| HMM | Laplace-smoothed transition/emission, `<UNK>` for words with freq < 2, log-space Viterbi |

### 1. Word2Vec training

Average loss per epoch (about 63 s/epoch, about 10.6 min total):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Loss | 0.6534 | 0.5950 | 0.5681 | 0.5512 | 0.5385 | 0.5286 | 0.5212 | 0.5161 | 0.5129 | 0.5108 |

Loss fell 21.81% from epoch 1 to epoch 10 and was still flattening, not diverging.

![Word2Vec loss](results/word2vec_loss.png)

**Analogy check (a:b :: c:?, top-1 by cosine similarity): 1 of 4 correct.**

| Query | Prediction (cosine) | Correct? |
|---|---|---|
| he : his :: she : ? | her (0.7725) | yes |
| france : french :: germany : ? | premier (0.8912) | no |
| arsenal : london :: manchester : ? | johannesburg (0.9216) | no |
| won : win :: lost : ? | score (0.8622) | no |

The embeddings pick up simple grammatical structure but not reliable semantic analogies. That is expected: the corpus is only about 227k tokens, far below what Word2Vec needs for good analogy accuracy.

### 2. NER: feed-forward neural network (test set)

Accuracy **0.9013**. Macro precision / recall / F1 = **0.6104 / 0.7100 / 0.6495**. Weighted precision / recall / F1 = 0.91 / 0.90 / 0.91.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| O | 0.97 | 0.95 | 0.96 | 38,323 |
| B-PER | 0.69 | 0.82 | 0.75 | 1,617 |
| I-PER | 0.79 | 0.80 | 0.79 | 1,156 |
| B-ORG | 0.58 | 0.58 | 0.58 | 1,661 |
| I-ORG | 0.45 | 0.54 | 0.49 | 835 |
| B-LOC | 0.75 | 0.72 | 0.74 | 1,668 |
| I-LOC | 0.41 | 0.73 | 0.53 | 257 |
| B-MISC | 0.47 | 0.59 | 0.52 | 702 |
| I-MISC | 0.39 | 0.65 | 0.49 | 216 |

![FFNN training curves](results/ffnn_training_curves.png)
![FFNN confusion matrix](results/ffnn_confusion_matrix.png)

### 3. NER: HMM + Viterbi (test set)

Accuracy **0.91**. Macro precision / recall / F1 = **0.84 / 0.60 / 0.69**. Weighted precision / recall / F1 = 0.91 / 0.91 / 0.90.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| O | 0.92 | 0.99 | 0.96 |
| B-PER | 0.88 | 0.35 | 0.50 |
| I-PER | 0.87 | 0.44 | 0.59 |
| B-ORG | 0.81 | 0.52 | 0.63 |
| I-ORG | 0.81 | 0.57 | 0.67 |
| B-LOC | 0.88 | 0.77 | 0.82 |
| I-LOC | 0.80 | 0.56 | 0.66 |
| B-MISC | 0.87 | 0.59 | 0.70 |
| I-MISC | 0.69 | 0.64 | 0.66 |

### 4. HMM vs. FFNN

| Metric (test) | HMM | FFNN |
|---|---|---|
| Accuracy | **0.9141** | 0.9013 |
| Weighted precision | 0.9097 | **0.9113** |
| Weighted recall | **0.9141** | 0.9013 |
| Weighted F1 | 0.9028 | **0.9053** |
| Macro precision | **0.84** | 0.61 |
| Macro recall | 0.60 | **0.71** |
| Macro F1 | **0.69** | 0.65 |

![HMM vs FFNN](results/comparison.png)

### Discussion

- **The two models are close overall.** The HMM has higher accuracy (0.914 vs 0.901). The FFNN is ahead on weighted F1 by only 0.003, which is not a meaningful gap on a single run.
- **They fail in opposite ways.** The HMM is precise but conservative: its precision is high (0.69–0.88 on entity classes) but its entity recall is low (B-PER 0.35), most likely because it relies on word identity and so struggles with names it did not see in training (this explanation is not tested in the notebook). The FFNN uses embeddings, which generalise to unseen words, and class weighting pushes it to predict entities more often. Its recall is higher (B-PER 0.82) but its precision on rarer classes is lower (I-LOC 0.41, I-MISC 0.39).
- **Which is better depends on the metric.** On macro F1, which treats every class equally, the HMM is ahead (0.69 vs 0.65). On macro recall the FFNN is ahead (0.71 vs 0.60). Neither model dominates.
- **Hardest classes** for both models are the `I-` continuations and MISC/ORG, which are the least frequent and the most ambiguous.

### Caveats

- Metrics are token-level. They are not directly comparable with the entity-level F1 scores reported in the literature for CoNLL-2003.
- The `O` class is 38,323 of 46,435 test tokens (about 83%), so accuracy and weighted averages are dominated by it. Use macro and per-class numbers to judge entity performance.
- The embeddings are trained without labels, on text from the CoNLL-2003 splits, including test-split text. This is unsupervised, but it is not a strict held-out setting.
- Results are from a single run with one seed and no confidence intervals.
- The Word2Vec corpus is small, so the analogy results should be read as a sanity check only.

## Tech stack
- Python
- PyTorch (training / NN)
- Hugging Face Datasets (`lhoestq/conll2003`)
- NumPy, scikit-learn, Matplotlib, tqdm

## Reproducibility / How to run
1. Create and activate a virtual environment.
2. Install dependencies (example):
	 - `pip install numpy torch datasets tqdm matplotlib scikit-learn`
3. Open and run the notebook:
	 - VS Code (Jupyter extension) or Jupyter Lab/Notebook.

Notes:
- Training can take time depending on hardware.
- The notebook downloads the dataset automatically on first run.

## Project structure
```
.
├── word2vec_ner_conll2003.ipynb
├── results/
│   ├── word2vec_loss.png
│   ├── ffnn_training_curves.png
│   ├── ffnn_confusion_matrix.png
│   └── comparison.png
└── README.md
```

## Future improvements (optional)
- Add a `requirements.txt` pinned to exact versions.
- Report entity-level F1 (seqeval) alongside the token-level metrics.
- Add a short report on error cases (confusion between PERSON/ORG/LOC, etc.).
- Train embeddings on the training split only, and repeat runs over several seeds.

# Tweet BPE Tokenizer & POS Tagger

Two small NLP labs that tokenize tweets, learn a character-level Byte Pair Encoding (BPE) vocabulary, and train a simple POS tagger with handcrafted features. Originally built as Colab notebooks; now runnable as plain Python scripts.

## Features
- Regex-based tokenizer adapted for social text (#hashtags, @mentions, decimals, punctuation).
- Character-level BPE training with checkpoint logging and final vocab export.
- Lightweight POS tagger using PyTorch `nn.Linear` with contextual one-hot features.
- Sample tokenization outputs and metric checkpoints written to text files.

## Tech Stack
- Python 3.9+
- NumPy, PyTorch, scikit-learn, matplotlib

## Setup
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell
pip install torch numpy scikit-learn matplotlib
```
Place the provided data files in this folder:
- `daily547_tweets.txt`
- `daily547_3pos.txt`

## Usage
Run BPE training + tokenization:
```bash
python train_bpe_tokenizer.py
```
Outputs: `a1_p1_Shah_116727594_OUTPUT.txt` with checkpoints/vocabulary.

Train the POS tagger and evaluate sample sentences:
```bash
python pos_tagger.py
```
Outputs: `a1_p2_Shah_116727594_OUTPUT.txt` plus `best_model_loss_accuracy.jpg` plot.

## Folder Structure
- `train_bpe_tokenizer.py` — tokenizer & BPE learner over tweets
- `pos_tagger.py` — feature extractor and logistic-regression POS tagger
- *(data files expected but not committed)*

## Possible Improvements
- Turn scripts into a small package/CLI with argparse and config for file paths.
- Add reproducible seeding, train/validation splits, and unit tests for the regex tokenizer.
- Persist learned BPE merges and POS model weights for reuse.
- Replace handcrafted features with embeddings or a BiLSTM/Transformer baseline.
- Add `requirements.txt` and GitHub Actions workflow for linting/tests.

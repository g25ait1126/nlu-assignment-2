# Sanskrit → English Neural Machine Translation

A custom biGRU + Bahdanau-attention + tied-GRU sequence-to-sequence model (PyTorch) that
translates Devanagari-script Sanskrit into English. Built from scratch.

## Contents

| File | Description |
|------|-------------|
| `nmt_sanskrit_english.ipynb` | End-to-end notebook: data → tokenizer → model → training → beam inference → evaluation → report figures. Runs top-to-bottom. |
| `report.pdf` | Standalone report. |
| `submission.csv` | Test-set predictions (`Source_id,Sentence_en`, 1000 rows). |
| `sp_bpe.model`, `sp_bpe.vocab` | Trained joint SentencePiece BPE tokenizer (vocab 5000) for reproducibility. |


## How to run

The notebook auto-detects its data directory (looks for `train_sa_10000.csv`) and writes
all artifacts next to itself. It needs a GPU.

### Local GPU

```bash
python -m venv .venv
# activate: .venv\Scripts\activate (Windows)  |  source .venv/bin/activate (Linux/Mac)
# Install a CUDA-matched PyTorch build for your GPU, then:
python -m pip install sentencepiece bert-score nltk pandas numpy tqdm matplotlib
```

### Google Colab

Set `Runtime → Change runtime type → GPU`. Upload the six CSVs (or mount Drive and place
them alongside the notebook), then **Restart & Run All**. The first cell documents the
only non-preinstalled dependencies (`sentencepiece`, `bert-score`).

# Confidence-Based Selective Verification for Multilingual Courtroom Speech Transcription

Research prototype. Whisper transcribes speech, a detector trained on decoder-level
signals estimates which segments are most likely wrong, and a limited human-review budget
is directed to the riskiest segments first. Glossary suggestions help the reviewer with
legal terms. The transcript is never edited automatically.

**Authors:** Vishaka R, Hamsika V, Riya Joseph
**Guide:** Mrs. A. Sri Sakthi, M.E.
Department of CSE (AI & ML), KPR Institute of Engineering and Technology, Coimbatore

## Key results

Whisper small (faster-whisper, CPU, temperature 0), first 300 FLEURS test utterances per language:

- Baseline WER / CER: English 7.3% / 2.9%, Hindi 58.9% / 27.3%, Tamil 75.5% / 29.0%.
- Detector AUROC vs average log-probability alone: Tamil 0.755 vs 0.652, Hindi 0.716 vs 0.627,
  English 0.698 vs 0.752 (in English, simple confidence ranking is as good).
- Reviewing the top 20% of utterances ranked by the detector (simulated, perfect correction):
  Tamil WER 75.5% to 50.5% (random review 60.4%), Hindi 58.9% to 42.3% (random 47.1%),
  English 7.3% to 4.4% (random 5.8%).
- Courtroom-style test set (20 sentences per language, one speaker): the detector transferred in
  English (AUROC 0.820) but not in Tamil (AUROC 0.300, 20 utterances only).
- Glossary suggestion at similarity 0.80: all 6 misrecognized English terms received the correct
  suggestion; 21 of 34 in Tamil.

## Repository layout

- `src/transcribe.py` : run Whisper on FLEURS (`--lang ta|hi|en`), save features and WER
- `src/transcribe_local.py` : the same for your own recordings (`data/courtroom/<lang>/NN.wav`)
- `src/detector.py`, `src/model_compare.py`, `src/domain_shift.py` : detector, ablations, model comparison, domain shift
- `src/term_suggest.py` : glossary-based term suggestion experiment
- `src/make_figure.py`, `src/make_pipeline_figure.py` : figures for the paper
- `src/train_final.py` : trains the final detectors used by the demo
- `src/demo_core.py`, `src/demo_app.py` : Streamlit demo
- `src/text_features.py`, `src/get_train_text.py`, `src/detector_text.py` : text-feature experiment
- `data/` : FLEURS result CSVs, sentence files, legal glossaries
- `results/` : curves, figures and detector outputs

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Reproduce the experiments

```powershell
python src/transcribe.py --lang ta      # also hi, en (about 30-60 min each on CPU)
python src/detector.py --lang ta        # also hi, en
python src/model_compare.py
python src/make_figure.py
```

## Run the demo

```powershell
python src/train_final.py
python -m streamlit run src/demo_app.py
```

The demo can record from the microphone, take an uploaded file, or use samples placed in
`data/courtroom/<lang>/` (audio recordings are not included in this repository).

## Data and licensing

FLEURS (Conneau et al., 2022) is distributed under CC BY 4.0, and Whisper under the MIT license.
The CSV files in `data/` contain FLEURS reference text and our Whisper transcripts.
The courtroom-style sentences are invented, with no real case material.

## Limitations

Read speech rather than real hearings, a small single-speaker courtroom-style set, simulated
perfect-correction review, one recognizer (Whisper small), language selected by the user, and
no diarization yet. Not intended for legally binding transcripts without human certification.
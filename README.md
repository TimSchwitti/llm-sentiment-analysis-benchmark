# Local vs. Cloud LLM Sentiment Analysis Benchmark

**An applied AI engineering case study on aspect-based sentiment analysis, structured LLM outputs and operational trade-offs.**

Author: Tim Schwitthal

## Overview

This project compares a local Llama 3.2 model served through Ollama with recorded Claude cloud predictions on 50 restaurant reviews with human reference labels. The goal is to evaluate sentiment quality, aspect detection and the operational implications of processing a backlog of 50,000 reviews.

## Results

| Metric | Local | Cloud |
|---|---:|---:|
| Macro mean absolute error (lower is better) | 0.3312 | 0.2623 |
| Macro standard deviation of absolute errors | 0.2826 | 0.2701 |
| Macro aspect recall | 73.79% | 89.16% |
| Mean latency per review | 8.27 s | 3.15 s |
| Metadata-defined failed runs | 0/50 | 0/50 |

The cloud predictions show approximately 21% lower macro MAE, 15.37 percentage points higher recall and 2.63× faster mean processing in this sample. These findings are descriptive, not a general model ranking.

![Mean absolute error by aspect](results/mae.png)

![Aspect detection recall](results/recall.png)

![Latency distribution](results/latency.png)

## Workflow

```mermaid
flowchart LR
    A[Restaurant reviews] --> B[Ollama / Llama 3.2]
    A --> C[Recorded Claude predictions]
    A --> D[Human reference labels]
    B --> E[Score and metadata tables]
    C --> E
    D --> F[Evaluation]
    E --> F
    E --> G[Operational analysis]
    F --> H[Metrics and charts]
    G --> H
```

The local pipeline uses a Pydantic JSON schema, temperature zero, retry handling and separate sentiment and metadata exports. Five categories are scored: ambience, value, service, food quality and overall. Scores range from −1 to +1 in 0.5 increments; null means not mentioned. Overall is assessed independently. The prompt requests exact evidence quotes.

MAE is computed only where both the human and model scores exist. Recall measures the fraction of human-mentioned aspects for which the model returns a score. Macro metrics average the five categories equally.

## Run the benchmark

Python 3.10+ recommended. From the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/evaluate.py
python scripts/operations.py
```

The evaluation works offline with the supplied numerical snapshots and writes CSVs and PNG charts to `results/`. No API key is needed.

To run new local inference, install Ollama, start its service and pull the model:

```bash
ollama pull llama3.2
python scripts/run_ollama.py --input private/reviews.csv --output private/ollama_run
```

Supply your own authorized CSV with `review_id` and `text` columns. New inference is separate from the archived benchmark. The original Claude inference script was not supplied; cloud results are imported snapshots, not a reproducible live cloud run. The cloud model identifier in the source metadata is `claude-haiku-5-5` (not independently verified).

## Repository structure

```text
scripts/       Local inference, quality evaluation, operational analysis
data/          De-identified numerical benchmark inputs
results/       Recomputed metrics, plots and execution logs
docs/          Methodology and publication notes
tests/         Benchmark integrity checks
```

## Limitations

- Small sample of 50 reviews; hardware and sampling details are not fully documented here.
- MAE excludes missing predictions; recall does not penalize false positives. Neither metric validates evidence quotes.
- Latency is based on recorded metadata, not a controlled hardware/network experiment. Failure checks are metadata-based, not proof of valid sentiment output.
- The 50,000-review projection assumes sequential processing and constant average latency. Pricing scenarios in the original operational script are unverified assumptions, not current provider quotes; local hardware and electricity are excluded. Alternative provider cost scenarios reuse Claude token counts and are not measured benchmarks.
- Original review text, evidence quotes and source identifiers are omitted from this public-oriented package. Confirm dataset and derivative redistribution rights before publishing. No license is assigned pending that confirmation.

See [methodology and publication notes](docs/methodology.md) for details.

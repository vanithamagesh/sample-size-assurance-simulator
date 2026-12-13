# Three-layer Monte Carlo simulator for pilot-based sample-size planning

This repository holds the simulator described in the article *A Three-Layer Monte Carlo Simulator For Sample Size Planning In Medical Image Classification: Calibrated Accuracy Forecasts From Pilot Data* (V. Vanitha, submitted to *Array*).

From a small nested pilot, the simulator forecasts the accuracy of one final classifier at larger training sizes, the assurance (probability) that it reaches a target accuracy, and the smallest candidate size that attains a chosen assurance.

## How it works

| Layer | What is randomised | Source |
|---|---|---|
| 1 | Repeated pilot runs at every pilot size | Bootstrap of the runs |
| 2 | The fitted curve: a power law anchored at the error at the pilot limit, with its decay exponent shrunk towards completed tasks | Pilot fit and exponent prior |
| 3 | The curve shape beyond the pilot: the exponent is multiplied by a retention factor | Library of completed tasks |

One final model then adds run-to-run variation and the sampling variation of a finite evaluation sample. When evaluation images are grouped (patients, smears, slides), `design_effect` estimates from the planning sample alone how far the grouped images fall short of independent ones, and `simulate(..., deff=...)` widens the evaluation term by that factor.

## Installation

```bash
git clone https://github.com/vanithamagesh/sample-size-assurance-simulator.git
cd sample-size-assurance-simulator
pip install -r requirements.txt
```

The simulator needs only numpy.

## Quick start

```bash
python examples/synthetic_example.py
```

```python
from simulator import build_library, simulate, assurance, required_size

library = build_library(completed_curves, n_pilot_sizes=(3, 4, 5, 6))
sim = simulate(n_pilot, E, sizes=[8000, 20000, 40000], library=library,
               m_plan=2000, m_out=2000, run_decay=0.25)
assurance(sim[20000]['single'], target=0.85)
required_size(sim, target=0.85, level=0.8)
```

Here `completed_curves` holds, for every completed task, the mean error rate of the classifiers trained at each size, with the pilot sizes first. `E` holds the error rates of the repeated pilot runs at the pilot sizes `n_pilot`, scored on the planning sample. `assurance` returns the probability that one final model trained on 20,000 images reaches 85% accuracy, and `required_size` returns the smallest tested size whose assurance reaches 0.8.

## Functions

| Function | Purpose |
|---|---|
| `build_library(completed, n_pilot_sizes)` | Exponent retentions of completed tasks (centred on their median) and the exponent prior for each pilot length |
| `simulate(n, E, sizes, library, m_plan, m_out, run_decay, deff=1.0, B=2000)` | Predictive draws of the expected accuracy and of one final model's accuracy at each candidate size |
| `assurance(draws, target)` | Probability of reaching the target |
| `required_size(sim, target, level)` | Smallest tested size whose assurance reaches the level |
| `design_effect(correct, groups)` | Design effect of a grouped evaluation sample, from the planning sample only |
| `retention`, `fit_power_law`, `run_sd_at_limit` | Building blocks used by the functions above |

## Training the nested pilot

`training/nested_pilot_training.py` is the Google Colab script for the nested pilot design (six pilot experiments, three Monte Carlo subsets or seeds per size, pilot limits of 2%, 5%, 10% and 20%) with the three-layer convolutional network of the article. It was used for the frozen external collections and follows the same design as the MedMNIST runs. Run it on a GPU runtime; it saves every finished run to Google Drive and resumes after a disconnect. Besides numpy, it needs torch, pandas and medmnist, which it installs on Colab.

## Data

The MedMNIST v2, Kvasir v2, NLM malaria and PatchCamelyon collections are public. Split manifests, run-level predictions and scores are available from the corresponding author on reasonable request.

## Licence

MIT, see `LICENSE`.

## Contact

Dr. V. Vanitha, Department of Computer Science and Engineering (AI and ML), Sri Ramachandra Faculty of Engineering and Technology, Sri Ramachandra Institute of Higher Education and Research, Chennai, India. vanithav@sret.edu.in

# TimeHealthGAN: Adversarial Generation of Mixed-Type Longitudinal Clinical Data

<p align="center">
  <img src="docs/assets/TGAN.png" alt="TimeHealthGAN Architecture" width="700"/>
</p>

<p align="center">
  <strong>Ruben Branco¹, Marta Gromicho², Mamede de Carvalho², Piero Fariselli³, Sara C. Madeira¹</strong>
</p>
<p align="center">
  <sup>1</sup>LASIGE, Faculdade de Ciências, Universidade de Lisboa, Campo Grande, Lisboa, 1749-016, Portugal<br>
  <sup>2</sup>Faculdade de Medicina, Universidade de Lisboa, Av. Prof. Egas Moniz, Lisboa, 1649-028, Portugal<br>
  <sup>3</sup>Department of Medical Sciences, University of Torino, Corso Dogliotti 14, Turin, 10126, Italy
</p>
<p align="center">
  📧 rmbranco [at] fc.ul.pt
</p>

---

## Abstract

Longitudinal clinical data are often scarce and difficult to share, particularly for rare diseases. Synthetic data could widen access, but generating realistic records requires jointly modeling mixed feature types, fixed patient attributes, and histories of differing lengths.

We introduce TimeHealthGAN, a latent adversarial model that generates continuous, ordinal, and nominal features, separates static attributes from temporal measurements, and handles variable-length histories. Decoded-record discriminators and a category-frequency penalty supervise trajectories and categorical distributions. We evaluate TimeHealthGAN on an Amyotrophic Lateral Sclerosis cohort of 1,520 patients, generating 100 synthetic cohorts.

Synthetic cohorts closely reproduce aggregate disease trajectories, and a blinded clinician judged 8 of 12 synthetic records to be real, as often as real ones. Disclosure risk stays below the 9% reference in every cohort, and synthetic patients are no closer to the training data than held-out patients. Synthetic-trained models reach median AUROCs of 0.52–0.59, below real-data models on all five endpoints, although 3–16% of cohorts exceed them on four. An ablation over three training runs shows that the discriminators make trajectories more plausible and frequency matching improves categorical fidelity, at a cost in correlation structure. Against other models, TimeHealthGAN outperforms the adversarial Health Gym on most measures. The flow-matching PatientFlow in turn leads on the majority, including correlation structure and prognostic utility, while TimeHealthGAN leads on trajectory plausibility and in the clinician assessment. Remaining challenges include severe disease states, reached 16 percentage points less often than in real patients, rare categories, and consistency between baseline attributes and progression.

## Overview

TimeHealthGAN is a generative adversarial framework for modeling longitudinal patient data, adapting the TimeGAN architecture for mixed-type clinical data generation. The framework comprises five networks — an embedder, recovery network, generator, discriminator, and supervisor — that jointly learn to produce realistic synthetic patient trajectories while preserving the statistical properties of the original data. Static attributes are generated once per patient in their own stream, then condition the temporal generator, so a patient's demographics stay fixed across their whole record.

Three additions act on the joint adversarial stage, all of them on the **decoded record** rather than on the latent code:

- **Data-space critics** (static, temporal, and joint) score the decoded patient the way a reader of the data would, which is what lets clinical implausibility be penalized directly.
- **Per-component gating** pauses each critic while its own loss sits below a threshold, so no single critic can run away and suppress the severity states the prognostic endpoints depend on.
- **Frequency matching** aligns cohort-level category proportions with inverse-frequency weighting and a floor, because per-record critics cannot police how often a rare category appears across the cohort.

This approach enables researchers to share synthetic datasets, and augment existing ones, that maintain clinical utility without compromising patient privacy.

## Installation

### Basic Installation

```bash
# Clone the repository
git clone https://github.com/RubenBranco/TimeHealthGAN.git
cd TimeHealthGAN

# Install the basic package
pip install -e .
```

### Installation with Experiment Dependencies

To run the notebooks and experiments, additional dependencies are required:

```bash
# Install with extra dependencies for experiments
pip install -e ".[experiments]"
```

### Additional Dependencies

Our PyTorch Lightning implementation of TimeGAN, which TimeHealthGAN extends, can be found and installed [here](https://github.com/RubenBranco/timegan-pytorch).

```bash
# Install TimeGAN PyTorch Lightning implementation
pip install git+https://github.com/RubenBranco/timegan-pytorch.git
```

Our extension of the Multi-Sequence Aggregate Similarity, used for quantitative analysis, can be found and installed [here](https://github.com/RubenBranco/msas-pytorch).

```bash
# Install eMSAS for advanced similarity metrics
pip install git+https://github.com/RubenBranco/msas-pytorch.git
```

## Data Format and Custom DataModules

TimeHealthGAN is designed to be flexible regarding data input formats. While the provided implementation uses CSV files, the framework can be adapted to work with various data sources by creating custom DataModules following the structure in `timehealthgan/data.py`.

### Input Data Structure for Models

The TimeHealthGAN model expects data to be structured as follows:

1. **Static Data**: A tensor of shape `(batch_size, static_features)` where each row represents a patient and each column represents a static feature
2. **Temporal Data**: A tensor of shape `(batch_size, sequence_length, temporal_features)` where:
   - Each patient has a sequence of observations
   - `sequence_length` is the maximum number of timepoints (padded if necessary)
   - `temporal_features` are measurements that change over time

Creating a custom DataModule that produces these tensor formats allows TimeHealthGAN to work with any type of longitudinal data.

### Custom DataModule Implementation

To implement a custom DataModule:

1. Extend the `LightningDataModule` class as shown in `BrainteaserDataModule`. Ensure it has the necessary properties for the model to work with (e.g. `.features` property of type `FeatureList`)
2. Implement the required methods for data loading, processing, batching, and other necessary operations
3. Ensure your data is formatted into the expected static and temporal tensors

### Experimental Dataset

In our paper, we used a dataset of Amyotrophic Lateral Sclerosis (ALS) patients, collected at the Lisbon ALS clinic (Centro Hospitalar Lisboa Norte), consisting of a longitudinal cohort of 1,560 patients regularly followed at the clinic, with 28 static and 13 temporal features. After excluding patients with no observed ALSFRS-R values, 1,520 patients remain, split 90/10 into 1,370 for training the generative model and 150 for prognosis evaluation. It is structured as a CSV file with each row representing an observation for a patient at a specific timepoint. The static columns (Gender, Age, NIV, ...) all have the same value across the referenced patient, while the temporal ones may change (P1 through P12).

Below is an example of this data format (synthetic example):

| REF | medianDate  | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 | P11 | P12 | Gender | Age | NIV | Onset | Ethnicity |
|-----|-------------|----|----|----|----|----|----|----|----|----|----|-----|-----|--------|-----|-----|-------|----------|
| 001 | 2022-01-15  | 4  | 3  | 3  | 4  | 3  | 4  | 2  | 3  | 4  | 3  | 3   | 4   | M      | 65  | 0   | Limb  | White    |
| 001 | 2022-04-20  | 3  | 3  | 3  | 3  | 3  | 3  | 2  | 2  | 3  | 3  | 3   | 3   | M      | 65  | 0   | Limb  | White    |
| 001 | 2022-07-10  | 2  | 2  | 2  | 3  | 2  | 2  | 1  | 1  | 2  | 2  | 2   | 2   | M      | 65  | 0   | Limb  | White    |
| 002 | 2023-02-05  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4   | 4   | F      | 58  | 0   | Bulbar| Asian    |
| 002 | 2023-05-15  | 3  | 4  | 3  | 4  | 3  | 3  | 3  | 3  | 3  | 3  | 3   | 3   | F      | 58  | 0   | Bulbar| Asian    |

Where:

- `REF`: Patient identifier
- `medianDate`: Date of the observation
- `P1`-`P12`: Temporal clinical evaluations (ALSFRS-R subscores)
- Static features: Features that remain constant for each patient (e.g., Gender, Ethnicity)

## Project Structure

The repository is organized as follows:

```
TimeHealthGAN/
├── docs/
│   ├── assets/                        # Documentation assets
│   └── healthgym-deviations-doc.md    # Health Gym baseline: every change to the reference port
├── timehealthgan/                     # Core package
│   ├── models.py                      # TimeHealthGAN model implementation
│   ├── data.py                        # Data handling utilities
│   ├── metrics.py                     # Evaluation metrics
│   └── baselines/                     # Health Gym V1 baseline (port, adapter, verification checks)
├── descriptive_statistics/            # Cohort and clinical endpoint statistics
├── evaluation_notebooks/              # Notebooks for model evaluation
├── train_notebooks/                   # Notebooks for model training
└── setup.py                           # Package installation script
```

## Notebooks

Every evaluation notebook opens with a `MODEL` / `version` pair that selects the checkpoint to evaluate, and every artifact it writes (pickles, figures, workbooks) carries that model stem, so results from different runs and different models cannot overwrite each other.

### Training Notebooks

1. **train_timehealthgan.ipynb**
   - Training of the TimeHealthGAN generative model
   - Carries the exact configuration of the run reported in the paper, including the data-space critics, the per-component gating, and the frequency matching described in the Overview
   - Also holds the Optuna objective used to select the architecture and learning rate

2. **train_healthgym.ipynb** / **sample_healthgym.ipynb**
   - Training and sampling for the Health Gym V1 baseline (see below)
   - The training notebook carries the configuration of the reported baseline run; the sampling notebook draws the 100 synthetic cohorts from it

3. **healthgym_art_sanity.ipynb**
   - Reproduction of Health Gym on its own published ART-for-HIV cohort, as a control on the port

### Evaluation Notebooks

1. **distribution_plots.ipynb**
   - Visualization of original vs. synthetic data distributions
   - Feature-level comparisons and distribution plots

2. **metrics.ipynb**
   - Quantitative evaluation of synthetic data quality with [eMSAS](https://github.com/RubenBranco/msas-pytorch) and Prognostic Metrics
   - Parallelized computation for efficient evaluation across multiple synthetic datasets

3. **privacy.ipynb**
   - Privacy analysis of the generated synthetic data

4. **semantic_analysis.ipynb**
   - Analysis of semantic preservation in the synthetic data
   - Clinical plausibility assessment using domain-specific rules

5. **statistical_tests.ipynb**
   - Statistical comparison between original and synthetic datasets
   - Comprehensive hypothesis testing including KS tests, t-tests, chi-square tests, and Fisher's exact tests
   - Automated LaTeX table generation for statistical results

6. **clinical_analysis_sample.ipynb**
   - Generation of balanced samples (real vs. synthetic patients) for clinical evaluation
   - Excel workbook creation with structured evaluation forms for clinical experts

7. **clinical_analysis.ipynb**
   - Analysis of clinical expert evaluation results
   - Confusion matrix generation and statistical analysis of expert discrimination ability
   - Confidence level analysis and reasoning categorization

8. **prevelance_synthetic.ipynb**
   - Clinical endpoint prevalence and time to transition, synthetic against real
   - Reads the generated datasets already on disk and emits the paper's endpoint comparison tables as LaTeX

### Descriptive Statistics

`descriptive_statistics/` holds the code behind the cohort and endpoint tables of the paper, rather than a model evaluation.

- **cohort.py** — cohort loader reproducing the training pipeline's exclusions, the raw-scale C1–C5 endpoint rules, per-patient status and 180-day snapshot labelling, Kaplan–Meier cumulative incidence (statsmodels), and the LaTeX table builders. `test_cohort.py` covers it, including snapshot-for-snapshot agreement with the data module.
- **cohort_table1_temporal.ipynb** — the longitudinal follow-up block of Table 1.
- **endpoint_statistics.ipynb** — endpoint statistics, train/test balance, and the cumulative-incidence figure.

## Health Gym Baseline

`timehealthgan/baselines/` holds a port of the Health Gym V1 WGAN-GP ([Kuo et al., 2022](https://doi.org/10.1038/s41597-022-01784-7)), trained on the same cohort, through the same data module, for the same number of generator steps as TimeHealthGAN's joint phase. It is the published, third-party, adversarial comparator of the paper.

| module | role |
| --- | --- |
| `healthgym_v1.py` | port of the published model and training loop |
| `healthgym_schema.py` | ALS feature list → Health Gym layout, and the encode/decode pair |
| `healthgym_data.py` | sequence-length batching (exact-length buckets and the prefix curriculum) |
| `healthgym_adapter.py` | the wrapper the evaluation notebooks consume |
| `healthgym_checks.py` | twelve verification checks |

Health Gym was written for a cohort where every patient has exactly 60 visits, so running it on a ragged cohort takes a number of changes. **[docs/healthgym-deviations-doc.md](docs/healthgym-deviations-doc.md) lists every one of them**, with the reason and the direction of its effect on the baseline's own results. The baseline's hyperparameters are Health Gym's published values, untouched.

The reported run is `train_healthgym.ipynb` as committed: Health Gym's prefix-truncation ladder rescaled to the visit counts this cohort holds, one batch per length, 8,334 epochs across their two stages, capped at 50,000 generator steps per stage so the run totals the 100,000 steps of TimeHealthGAN's joint phase. That takes about seven hours on one RTX 3090 Ti, so run it detached rather than in a session a dropped connection can kill:

```bash
cd train_notebooks
nohup env JUPYTER_PATH=~/miniconda3/envs/timehealthgan/share/jupyter \
~/miniconda3/envs/timehealthgan/bin/jupyter nbconvert --to notebook --execute \
    --inplace --ExecutePreprocessor.timeout=-1 \
    train_healthgym.ipynb > train_healthgym.log 2>&1 &
```

Then run `sample_healthgym.ipynb`, with its `VERSION` set to the timestamp the training notebook printed, to draw the 100 synthetic cohorts the evaluation notebooks read. Both notebooks refuse to overwrite an existing run's artifacts.

The verification checks run on their own, and need no GPU:

```bash
python -m timehealthgan.baselines.healthgym_checks
```

## Citation

Citation coming soon.

<!-- ## License

[Add your license information here]

## Acknowledgments

[Add your acknowledgments here] -->

# Neural Decoding of EEG Signals with Machine Learning

<img src="images/eeg_data.jpeg" width=1000/>

A brain-computer interface (BCI) project from 42 school. From EEG recordings of a
person who performs or imagines a movement, the program predicts which movement it
was. It uses the PhysioNet EEG Motor Movement/Imagery dataset, MNE for the data, and
a **Common Spatial Patterns (CSP)** algorithm written from scratch, inside a
scikit-learn pipeline.

**Result:** mean accuracy of **0.6988** over the six experiments and the 109
subjects, on trials never used for training (target: 0.60). See [Results](#results).

**Bonus:** an own LDA classifier and an own covariance estimation (with shrinkage),
available with `--bonus=True`. See [Bonus](#bonus).

## Table of contents

1. [Project description](#project-description)
2. [EEG background](#eeg-background)
3. [The dataset](#the-dataset)
4. [The six experiments](#the-six-experiments)
5. [Preprocessing and features](#preprocessing-and-features)
6. [The pipeline and CSP](#the-pipeline-and-csp)
7. [Train, validation and test](#train-validation-and-test)
8. [Prediction on a stream](#prediction-on-a-stream)
9. [Results](#results)
10. [Bonus](#bonus)
11. [Installation and usage](#installation-and-usage)
12. [Project structure](#project-structure)
13. [Limitations](#limitations)
14. [Subject requirements](#subject-requirements)
15. [Glossary](#glossary)
16. [Resources](#resources)

---

## Project description

The subject asks for a Python program with three phases:

1. **Preprocessing, parsing and formatting.** Parse the EEG data with MNE, visualize
   the raw signal, filter it to the useful frequency bands, visualize it again, and
   choose the features to give to the algorithm.
2. **Treatment pipeline.** A dimensionality reduction step, a classifier, and a
   playback of the file that simulates a data stream. A training script and a
   prediction script. The prediction must answer within **2 seconds** after a chunk
   of data is sent to the pipeline (`mne-realtime` is not allowed). The pipeline
   must be a scikit-learn `Pipeline` using `BaseEstimator` and `TransformerMixin`.
3. **Implementation.** Write the dimensionality reduction algorithm (here CSP),
   i.e. find the projection matrix `W` such that `W^T X = X_CSP`. NumPy and SciPy
   may be used for eigenvalues, singular values and covariance estimation.

Evaluation rules: use `cross_val_score` on the whole pipeline, choose a split
between train, validation and test sets without overfitting, and reach **60% mean
accuracy** on never-learned data across the six experiment types.

---

## EEG background

**Electroencephalography (EEG)** records the electrical activity of the brain from
the scalp. Electrodes measure tiny voltages (microvolts) produced by the summed
activity of many neurons. The result is one voltage signal per electrode (a
*channel*), i.e. a matrix `channels x time`. EEG has an excellent time resolution
(milliseconds) but a poor spatial resolution.

### Electrode names

| Letter | Region | | Number | Side |
|---|---|---|---|---|
| F / Fp | Frontal | | odd (1, 3, 5) | left hemisphere |
| C | Central (motor cortex) | | even (2, 4, 6) | right hemisphere |
| P | Parietal | | z | midline |
| T | Temporal | | | |
| O | Occipital | | | |

The key motor electrodes are **C3** (left motor cortex, controls the right hand),
**Cz** (feet) and **C4** (right motor cortex, controls the left hand). The brain
controls the body *contralaterally*.

### Reference

A voltage is always measured between two points. The recordings are **monopolar**
(each electrode against a common reference). A *bipolar* montage compares each
electrode with a neighbor. An *average reference* is a software re-reference done
after recording. This project keeps the original reference.

### Brain waves

| Band | Frequency | Typical association |
|---|---|---|
| Delta | 0.5 - 4 Hz | deep sleep |
| Theta | 4 - 8 Hz | drowsiness, light sleep, memory |
| Alpha | 8 - 13 Hz | relaxed, eyes closed |
| *Mu* | *8 - 12 Hz* | *motor cortex at rest (key band here)* |
| *Beta* | *13 - 30 Hz* | *active thinking, motor control (key band here)* |
| Gamma | > 30 Hz | high-level processing |

### Event-related desynchronization (ERD)

When a person moves, or only **imagines** moving, the power of the mu and beta
rhythms **drops** over the motor cortex on the opposite side of the body. Imagining
the left hand lowers the power on C4, and imagining the right hand lowers it on C3.
This power change is the signal the classifier learns, and the reason for filtering
the data to 8 - 30 Hz.

---

## The dataset

**PhysioNet EEG Motor Movement/Imagery Dataset.**

- 109 subjects (`S001` to `S109`), 14 runs each (`R01` to `R14`).
- 64 channels (10-10 system), sampling rate 160 Hz, EDF files.
- A file name such as `S005R14.edf` means subject 5, run 14.
- The data is downloaded with `mne.datasets.eegbci`. It is **not** part of this
  repository.

Each run lasts about 2 minutes. Inside a run, the subject follows a cue on a screen,
and the file contains annotations (one marker per segment of about 4 seconds):

| Annotation | Meaning |
|---|---|
| T0 | rest |
| T1 | first class of the run (see the table below) |
| T2 | second class of the run (see the table below) |

| Run | Type | Task | T1 | T2 |
|---|---|---|---|---|
| 1 | baseline | eyes open | - | - |
| 2 | baseline | eyes closed | - | - |
| 3, 7, 11 | real movement | open and close fist | left fist | right fist |
| 4, 8, 12 | imagined movement | imagine opening and closing a fist | left fist | right fist |
| 5, 9, 13 | real movement | open and close fists or feet | both fists | both feet |
| 6, 10, 14 | imagined movement | imagine opening and closing fists or feet | both fists | both feet |

Odd runs (3 to 13) are real movements and even runs (4 to 14) are imagined ones.
Runs 1 and 2 contain no `T1`/`T2` and are not used. The meaning of `T0`, `T1` and
`T2` comes from the dataset documentation, not from the files.

---

## The six experiments

The subject asks for the mean accuracy over "six types of experiment runs" but does
not define them. This project uses the following definition (a design choice):

| Experiment | Runs | Task (T1 / T2) |
|---|---|---|
| 0 | 3, 7, 11 | real: left hand / right hand |
| 1 | 4, 8, 12 | imagined: left hand / right hand |
| 2 | 5, 9, 13 | real: both hands / both feet |
| 3 | 6, 10, 14 | imagined: both hands / both feet |
| 4 | 3, 4, 7, 8, 11, 12 | real + imagined: left hand / right hand |
| 5 | 5, 6, 9, 10, 13, 14 | real + imagined: both hands / both feet |

The four task types of the dataset give experiments 0 to 3. Experiments 4 and 5
pool the real and the imagined runs of the same task, because the labels mean the
same thing in both. A run of "hands" is never mixed with a run of "hands/feet",
since `T1` would then mean two different things.

**One model per subject and per experiment.** Every brain and every electrode
placement is different, so the same imagined movement looks different from person
to person, and a model trained on one subject generally fails on another. The
evaluation therefore trains 109 x 6 = 654 small models.

---

## Preprocessing and features

1. **Load** the runs of one subject with `mne.datasets.eegbci.load_data`, read the
   EDF files and concatenate them. Channel names are cleaned with
   `eegbci.standardize` (`C3..` becomes `C3`).
2. **Filter** with a band-pass FIR filter, **8 - 30 Hz** (mu and beta). The filter
   is zero-phase, with transition bands of 2 Hz (lower) and 7.5 Hz (upper).
3. **Epoch**: one epoch per `T1`/`T2` event, from 0.5 s to 3.5 s after the cue
   (481 samples at 160 Hz). The first half second is skipped because the brain needs
   a moment to react to the cue. The rest segments (`T0`) are not used.
4. **Labels**: `T1` becomes 1 and `T2` becomes 2, as in the subject's output.

The result is `X` of shape `(n_trials, 64, 481)` and `y` of shape `(n_trials,)`.

### Why 8 - 30 Hz

The feature is a power (a variance), and a power adds up every frequency of the
signal. Slow drifts (electrode movement, eyes, sweat) are about 100 times more
powerful than the mu and beta waves, so without filtering the features would mostly
measure the drift. The ERD happens in the mu and beta bands, so that is the band to
keep. CSP only sees variances and cannot choose frequencies by itself.

### Feature choice

**Hypothesis.** The class information is a change of power in mu/beta on C3 and C4,
with opposite directions.

**Evidence.** The class-average power spectrum of subject 1 (runs 4, 8, 12) shows,
around 10 - 14 Hz, more power for the left-hand class on C3 and more power for the
right-hand class on C4. The two classes overlap elsewhere.

**Test of single-channel power.** Using the log of the average squared voltage of
each channel as a feature (64 features) works poorly. For subject 1 (imagined runs),
the AUC of `power_C3` was 0.51 and the one of `power_C4` was 0.63 (0.5 means no
information), and the box plots of the two classes overlap heavily. Every electrode
records a mixture of several brain sources, so the power of one channel is blurry.

**Decision.** Use the log-variance of a few **spatial filters**, i.e. weighted
mixes of the channels chosen so that their power differs between the two classes.
This is CSP. The comparison on subject 1 (imagined runs, 45 trials, MNE's `CSP`,
5-fold cross-validation on the same split):

| Features | Mean CV accuracy |
|---|---|
| log power of each of the 64 channels + LDA | 0.62 |
| CSP (4 components) + LDA | 0.73 |

This is one subject, so the difference is indicative, not a proof.

---

## The pipeline and CSP

```
X (n_trials, 64, 481)
   |  MyCSP (fit: learn the filters on the training data)
   v
features (n_trials, 4)        log-variance of the 4 spatial components
   |  Linear Discriminant Analysis (solver "lsqr", automatic shrinkage)
   v
prediction: 1 (T1) or 2 (T2)
```

The pipeline is a scikit-learn `Pipeline`. The whole chain is refitted on each
training fold, so nothing learned from the test data leaks into the model.

With `--bonus=True`, `MyCSP` is replaced by `CovCSP` (same CSP, own covariance
estimation) and scikit-learn's LDA by `MyLDA` (own LDA). See [Bonus](#bonus).

### `MyCSP` (in `dimensionality_reduction.py`)

`MyCSP` inherits from `BaseEstimator` and `TransformerMixin`. It uses SciPy only for
the eigenvalue solver (`scipy.linalg.eigh`), as the subject allows.

**`fit(X, y)`**

1. Split the trials by class.
2. For each trial, compute the covariance matrix of its channels
   (`np.cov`, shape 64 x 64), divided by its trace so that every trial counts the
   same. Average the matrices of each class: `C1` and `C2`.
3. Solve the generalized eigenvalue problem
   `C1 w = lambda (C1 + C2) w` with `scipy.linalg.eigh(C1, C1 + C2)`.
   The power of the mixed signal `w^T E` is `w^T C w`, so `lambda` is the share of
   its power that comes from class 1:
   close to 1 means "loud only for class 1", close to 0 means "loud only for
   class 2", and 0.5 means no information.
4. Keep the filters at **both ends** of the sorted eigenvalues (with 4 components:
   the 2 smallest and the 2 largest). They are stored in `filters_`, shape
   `(4, 64)`. This matrix is the projection `W` of the subject (`W^T X = X_CSP`).

**`transform(X)`**

1. Project every trial: `Z = filters_ @ epoch`, shape `(4, 481)`.
2. Take the variance of each component over time, then its logarithm. The log makes
   the skewed powers closer to a normal distribution, which suits LDA.
3. The output has shape `(n_trials, 4)`.

Parameters: `n_components` (4), `log` (True) and `norm_trace` (True). The class only
handles two classes, which is the case of every experiment.

Why not PCA? PCA looks for the directions of largest variance without using the
labels, so it can follow a drift or an artifact. CSP uses the labels and looks
for the directions where the two classes differ.

---

## Train, validation and test

For one subject and one experiment:

1. The trials are split **80% / 20%**, stratified by class, with a fixed random
   seed (42). The 20% is the **test set**. It is never used for training or for
   choosing parameters.
2. On the 80% (the training set), `cross_val_score` evaluates the **whole
   pipeline** with stratified folds (10 folds, fewer if a class is too small). The
   folds act as the validation sets, and CSP is refitted inside each fold.
3. The final model is fitted on the whole training set and saved with `joblib`.
4. `predict` streams the test set.

The parameters (band, epoch window, number of components, classifier) were chosen
before the evaluation on the 109 subjects and were not tuned on the test
accuracies.

---

## Prediction on a stream

`python mybci.py <subject> <run> predict` loads the saved model and the test
epochs, then plays them **one at a time**, as if they were arriving from a headset.
For each epoch it measures the time taken by `model.predict` with
`time.perf_counter()`, prints the prediction and the truth, and prints a warning if
the delay exceeds 2 seconds. In practice a prediction takes a few milliseconds.

---

## Results

Evaluation of `python mybci.py` (109 subjects x 6 experiments, accuracy on the held
out 20% of the trials of each subject). No subject was skipped.

| Experiment | Task | Mean accuracy |
|---|---|---|
| 0 | real, left hand / right hand | 0.6758 |
| 1 | imagined, left hand / right hand | 0.6233 |
| 2 | real, both hands / both feet | 0.8372 |
| 3 | imagined, both hands / both feet | 0.6850 |
| 4 | real + imagined, left hand / right hand | 0.6247 |
| 5 | real + imagined, both hands / both feet | 0.7468 |
| **Mean of the six experiments** | | **0.6988** |

Observations:

- Real movements score higher than imagined ones, and hands against feet scores
  higher than left hand against right hand.
- Pooling the real and the imagined runs (experiments 4 and 5) did not improve on
  the separate experiments.
- The accuracy of **one subject** is computed on about 9 test trials (18 for
  experiments 4 and 5), so one trial moves it by 5 to 11 points and single values
  range from 0.22 to 1.0. The mean over 109 subjects is much more stable.
- A few subjects (for example 088, 089, 092, 100 and 106) give accuracies with
  other denominators (such as 0.7273 or 0.9167), so they have a different number of
  test trials than the others.

The first run also downloads the dataset (see [Data location](#data-location)).

---

## Bonus

The subject suggests improving any step of the pipeline. The bonus code is in
`bonus.py`. It is optional: the default pipeline (and the results above) do not use
it.

| Suggestion of the subject | Status |
|---|---|
| Improve the preprocessing with spectral variation (wavelets) | Not done |
| Implement your own classifier (or another step of the pipeline) | **Done**: `MyLDA` |
| Work on other datasets | Not done |
| Harder: own eigenvalues / singular values / covariance estimation | **Partly**: own covariance estimation with shrinkage. The eigenvalue step still uses `scipy.linalg.eigh` |

### Own covariance estimation

- `covariance(E, shrinkage)` centers each channel and computes
  `Ec @ Ec.T / (T - 1)`, the same result as `np.cov`. With a shrinkage `a`, it returns
  `(1 - a) C + a * trace(C) / n * I`, a blend of the matrix and a scaled identity.
- **Why shrinkage:** when there are fewer samples than dimensions, the estimated
  covariance is singular and cannot be inverted safely. On a test with 64 channels
  and 20 time points, the condition number goes from about 1e18 to 29 with a
  shrinkage of 0.2.
- `ledoit_wolf_shrinkage(X)` chooses the amount of shrinkage from the data
  (Ledoit and Wolf, 2004): close to 0 when there is plenty of data, close to 1 when
  there is little. It gives the same value as scikit-learn.
- `shrunk_covariance(X, shrinkage)` is the version used by the LDA, for a table
  `(observations, features)`. The shrinkage is `None`, a number, or `"auto"`
  (standardize the features, shrink the correlation matrix with the Ledoit-Wolf
  intensity, scale back).
- `CovCSP` is `MyCSP` with `covariance` instead of `np.cov`, and a `shrinkage`
  parameter (0 by default, which gives exactly the features of `MyCSP`).

### Own LDA

`MyLDA` handles two classes. Both classes share one covariance matrix `S` (the class
covariances, weighted by the class frequencies):

```
w = S^-1 (mean1 - mean0)        b = -1/2 w.(mean0 + mean1) + log(p1 / p0)
```

A trial `x` is assigned to class 1 when `w.x + b > 0`. `MyLDA` follows the
scikit-learn conventions (`fit`, `predict`, `decision_function`, `predict_proba`),
so it works inside a `Pipeline` and with `cross_val_score`.

### Validation

`test_bonus.py` compares each piece with NumPy and scikit-learn, without real data:

| Check | Result |
|---|---|
| `covariance` against `np.cov` | equal |
| `ledoit_wolf_shrinkage` against scikit-learn | equal |
| `MyLDA` against `LinearDiscriminantAnalysis(solver="lsqr")`, with no shrinkage, a fixed shrinkage and `"auto"` | same decision values, predictions and probabilities |
| `CovCSP` with no shrinkage against `MyCSP` | same features |
| bonus pipeline against standard pipeline in `cross_val_score` | same scores |
| `clone` and `joblib` save and load | work |

On real data, subject 5, run 14 gave the same 10 fold scores with and without
`--bonus=True` (mean 0.6667). The bonus pipeline was **not** run on the 109 subjects.
It is expected to give the same accuracies as the standard one, since with no
shrinkage in `CovCSP` and `"auto"` in `MyLDA` both pipelines compute the same
quantities.

---

## Installation and usage

Developed with Python 3.13.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Train and predict for one subject

```bash
python mybci.py 4 14 train
python mybci.py 4 14 predict
```

The second argument is a **run number between 3 and 14**. The program selects the
experiment that contains this run (here run 14, so experiment 3: runs 6, 10, 14).
`train` uses 80% of the trials of that experiment and saves the model in
`models/`, in a file named after the subject and the last run of the experiment (for
example `s004_r14.joblib`). `predict` streams the other 20%. Run `train` before
`predict`.

```
$ python mybci.py 4 14 train
[0.6667 0.4444 ...]            one score per fold
cross_val_score: 0.5333

$ python mybci.py 4 14 predict
epoch nb: [prediction] [truth] equal?
epoch 00: [2] [1] False
epoch 01: [1] [1] True
...
Accuracy: 0.6667
```

### Evaluate every subject and experiment

```bash
python mybci.py
```

Prints one line per subject and experiment, the mean of each experiment, and the
mean of the six.

### Bonus pipeline

```bash
python mybci.py 4 14 train --bonus=True
python mybci.py --bonus=True
```

The flag selects `CovCSP` and `MyLDA` instead of `MyCSP` and scikit-learn's LDA.
Note: the model file name does not contain the flag, so `train` with
`--bonus=True` overwrites the model saved by a previous `train` without it, and
`predict` loads whichever model was saved last (its `--bonus` flag only prints a
message).

Invalid commands (for example `python mybci.py 4` or `python mybci.py 4 14`, a run
outside 3 - 14, a subject outside 1 - 109) print the usage and exit with an error.

### Visualization

```bash
python data_analysis.py --subject 1 --runs 4 8 12 --visualize 1
```

| `--visualize` | Figure |
|---|---|
| 1 (default) | the raw signal, then the filtered signal (interactive windows) |
| 2 | power spectrum of C3 and C4 for each class (computed on the unfiltered signal) |
| 3 | class-average power spectrum for several channels (filtered epochs) |

### Data location

The first run downloads the files into MNE's data folder (about 3 GB for the full
evaluation, by estimate). The dataset is outside this repository. To use another
folder (for example when the home directory is small):

```bash
python -c "import mne; mne.set_config('MNE_DATASETS_EEGBCI_PATH', '/path/to/folder')"
```

---

## Project structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── mybci.py                    # train / predict / evaluation of all subjects
├── data_analysis.py            # loading, epoching, exploration of the data
├── visualize.py                # figures
├── dimensionality_reduction.py # MyCSP (and LogPower, a power baseline)
└──  bonus.py                    # bonus: own covariance, CovCSP, MyLDA

```

---

## Limitations

- **Random split inside the runs.** The 80/20 split is made on trials, so trials of
  the same run can be on both sides. Trials of one run are close in time, so this is
  slightly optimistic. Holding out whole runs would be stricter.
- **Offline filtering.** The file is filtered as a whole before the stream is
  played, and the filter is zero-phase, which uses a little of the future of each
  sample. A real stream would filter each chunk as it arrives. The 2 second limit
  measures the time of the prediction of one epoch, not the filtering.
- **Small test sets.** About 9 test trials per subject, so single-subject
  accuracies are noisy.
- **One subject, one comparison.** The comparison between the power features and
  CSP was done on one subject.
- **Two classes only.** `MyCSP` handles two classes. The rest segments (`T0`) are
  not classified.
- **Bonus checked on one real run.** The bonus pipeline was compared with the
  standard one on one subject and one run, and by tests on synthetic data.

---

## Subject requirements

| Requirement | Where |
|---|---|
| Parse and explore with MNE | `data_analysis.py` |
| Visualize before and after filtering | `data_analysis.py`, `visualize.py` |
| Features chosen and justified | [Feature choice](#feature-choice) |
| Own dimensionality reduction (projection matrix `W`) | `MyCSP` |
| `BaseEstimator` and `TransformerMixin`, sklearn `Pipeline` | `dimensionality_reduction.py`, `build_model` in `mybci.py` |
| Classifier | LDA |
| `cross_val_score` on the whole pipeline | `train` in `mybci.py` |
| Train / validation / test split | [Train, validation and test](#train-validation-and-test) |
| Training script and prediction script | `mybci.py ... train`, `mybci.py ... predict` |
| Stream, answer within 2 s | `predict` |
| 60% mean accuracy on never-learned data | [Results](#results): 0.6988 |
| Bonus (optional) | [Bonus](#bonus): `bonus.py` |

---

## Glossary

| Term | Definition |
|---|---|
| Channel | One electrode and its signal over time |
| Epoch (trial) | A time window cut after a cue, one per `T1` or `T2` event |
| Covariance matrix | A table of how much two channels vary, and whether they vary together |
| Spatial filter | A weighted mix of the channels (a virtual channel) |
| ERD | Event-related desynchronization: a drop of mu/beta power during movement or imagery |
| CSP | Common Spatial Patterns: spatial filters whose power differs most between two classes |
| PCA | Principal Component Analysis: directions of largest variance, ignoring the labels |
| LDA | Linear Discriminant Analysis: a linear classifier |
| Data leakage | Using information from the test data during training |
| Shrinkage | Blending a covariance matrix with a simple identity matrix, to make it stable when data is scarce |
| Ledoit-Wolf | A formula that chooses the amount of shrinkage from the data |

---

## Resources

- [MNE-Python documentation](https://mne.tools/stable/index.html)
- [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
- MNE tutorial: "Motor imagery decoding from EEG data using CSP"
- Ramoser et al., *Optimal spatial filtering of single trial EEG during imagined hand movement* (2000)
- Ledoit and Wolf, *A well-conditioned estimator for large-dimensional covariance matrices* (2004)

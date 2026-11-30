import warnings
warnings.filterwarnings("ignore")
import argparse
import time
from pathlib import Path
import mne
mne.set_log_level("WARNING")
import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from data_analysis import load_eeg_data, extract_epochs
from dimensionality_reduction import MyCSP
from bonus import CovCSP, MyLDA


EXPERIMENTS = [
    [3, 7, 11],             # Real runs: T1=left hand, T2=right hand
    [4, 8, 12],             # Imaginary runs: T1=left hand, T2=right hand
    [5, 9, 13],             # Real runs: T1=both hands, T2=both feet
    [6, 10, 14],            # Imaginary runs: T1=both hands, T2=both feet
    [3, 4, 7, 8, 11, 12],   # Real + Imaginary runs: T1=left hand, T2=right hand
    [5, 6, 9, 10, 13, 14],  # Real + Imaginary runs: T1=both hands, T2=both feet
]


MODEL_DIR = Path("models")
MAX_DELAY = 2.0     # seconds, from the subject
SPLIT_SEED = 42     # train and predict must use the same split


def get_experiment(run):
    """The experiment (list of runs) that contains this run."""
    for exp in EXPERIMENTS:
        if run in exp:
            return exp
    raise ValueError(f"run {run} is not part of any experiment (valid runs: 3 to 14)")


def load_xy(subject, runs):
    """X: (n_trials, n_channels, n_times). y: 1 = T1, 2 = T2."""
    raw, _ = load_eeg_data(subjects=[subject], runs=runs)
    epochs = extract_epochs(raw.copy().filter(l_freq=8.0, h_freq=30.0))
    X = epochs.get_data()
    y = np.where(epochs.events[:, -1] == epochs.event_id["T1"], 1, 2)
    return X, y


def load_split(subject, run):
    """Same split for train and predict: predict only sees trials never used by train."""
    X, y = load_xy(subject, get_experiment(run))
    return train_test_split(X, y, test_size=0.2, random_state=SPLIT_SEED, stratify=y)


def build_model(bonus=False):
    if bonus:
        return Pipeline([("csp", CovCSP(n_components=4)),
                         ("lda", MyLDA(shrinkage='auto'))])
    return Pipeline([("csp", MyCSP(n_components=4)),
                     ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])


def model_path(subject, run):
    """Return the path to the model for this subject and run."""
    return MODEL_DIR / f"s{subject:03d}_r{run:02d}.joblib"


# Train for one subject and one run
def train(subject, run, bonus=False):
    X_train, _, y_train, _ = load_split(subject, run)

    model = build_model(bonus=bonus)
    n_splits = min(10, np.unique(y_train, return_counts=True)[1].min())
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    scores = cross_val_score(model, X_train, y_train, cv=cv)    # whole pipeline, refitted on each fold
    print(np.round(scores, 4))
    print(f"cross_val_score: {scores.mean():.4f}")

    model.fit(X_train, y_train)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, model_path(subject, get_experiment(run)[-1]))


# Predict for one subject and one run
def predict(subject, run, bonus=False):
    path = model_path(subject, get_experiment(run)[-1])
    if not path.exists():
        raise SystemExit(f"error: no model for subject {subject}, run {run}. "
                         f"Run first: python mybci.py {subject} {run} train")
    model = joblib.load(path)
    _, X_test, _, y_test = load_split(subject, run)      # trials the model never saw

    print("epoch nb: [prediction] [truth] equal?")
    n_correct = 0
    for i, (epoch, truth) in enumerate(zip(X_test, y_test)):   # playback: one epoch at a time
        start = time.perf_counter()
        pred = model.predict(epoch[np.newaxis])[0]
        delay = time.perf_counter() - start

        n_correct += int(pred == truth)
        print(f"epoch {i:02d}:"+ " "*14 + f"[{pred}] [{truth}] {pred == truth}")
        if delay > MAX_DELAY:
            print(f"WARNING: prediction took {delay:.2f}s (limit {MAX_DELAY}s)")
    print(f"Accuracy: {n_correct / len(y_test):.4f}")


def run_experiment(subject, runs, bonus=False):
    """Accuracy on a held-out 20% of the trials, for one subject and one experiment."""
    X, y = load_xy(subject, runs)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SPLIT_SEED, stratify=y)
    model = build_model(bonus=bonus)
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)


# Evaluate all subjects for all different experiments
def evaluate_all_subjects(subjects=range(1, 110), bonus=False):
    results = {}
    for i, experiment in enumerate(EXPERIMENTS):
        accs, skipped = [], []
        for subject in subjects:
            try:
                acc = run_experiment(subject, experiment, bonus=bonus)
            except Exception as err:
                skipped.append((subject, str(err)))
                continue
            print(f"experiment {i}: subject {subject:03d}: accuracy = {acc:.4f}")
            accs.append(acc)
        if accs:
            results[f"experiment {i}"] = np.mean(accs)
        if skipped:
            print(f"experiment {i}: skipped subjects: {skipped}")

    print("Mean accuracy of the six different experiments for all 109 subjects:")
    for name, acc in results.items():
        print(f"{name}: accuracy = {acc:.4f}")
    print(f"Mean accuracy of 6 experiments: {np.mean(list(results.values())):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage="python mybci.py [<subject> <run> <train|predict>]")
    parser.add_argument("subject", type=int, nargs="?", default=None)
    parser.add_argument("run", type=int, nargs="?", default=None)
    parser.add_argument("mode", choices=["train", "predict"], nargs="?")
    parser.add_argument('--bonus', type=str, default='False', help='Use bonus features: CovCSP and MyLDA')
    args = parser.parse_args()
    bonus = args.bonus.lower() == 'true'

    given = [a is not None for a in (args.subject, args.run, args.mode)]
    if any(given) and not all(given):
        parser.error("expected no arguments or all three: <subject> <run> <train|predict>")
    if args.subject is not None and not 1 <= args.subject <= 109:
        parser.error("subject must be in the range [1, 109]")

    if args.subject is None:
        evaluate_all_subjects(bonus=bonus)
    else:
        try:
            get_experiment(args.run)
        except ValueError as err:
            parser.error(str(err))
        (train if args.mode == "train" else predict)(args.subject, args.run, bonus=bonus)


import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mne
mne.set_log_level("WARNING")
from mne.datasets import eegbci
from sklearn.metrics import roc_auc_score
import joblib
import argparse
import copy
from visualize import psd_visualizatio, plot_frequncy, powerVSfrequency, plot_power_distribution


def load_eeg_data(subjects, runs):
    # Load the EEG data from a edf file
    paths = eegbci.load_data(subjects=subjects, runs=runs)
    raws = [mne.io.read_raw_edf(p, preload=True) for p in paths]
    raw = mne.concatenate_raws(raws)
    mne.datasets.eegbci.standardize(raw)
    data = raw.get_data()
    return raw, data


def extract_epochs(raw, tmin=0.5, tmax=3.5):
    # Extract epochs from the raw data based on events
    events, event_id = mne.events_from_annotations(raw)
    epochs = mne.Epochs(raw, events, event_id={"T1": event_id["T1"], "T2": event_id["T2"]},
                tmin=tmin, tmax=tmax, baseline=None, preload=True)
    return epochs


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='EEG Data Analysis')
    parser.add_argument('--subjects', type=int, default=1, help="Subjects ID's for EEG data")
    parser.add_argument('--runs', type=int, default=4, nargs='+', help='Run ID for EEG data')
    parser.add_argument('--visualize', type=int, default=1, help="1 for psd_visualizatio, 2 for plot_frequncy, 3 for powerVSfrequency, 4 for plot_power_distribution")
    args = parser.parse_args()
    subjects = args.subjects
    runs = args.runs
    visualize = args.visualize

    # load the EEG data for the specified subjects and runs
    raw, data = load_eeg_data(subjects, runs)

    # filter the data to remove noise and artifacts
    raw_ = raw.copy()
    raw_.filter(l_freq=8.0, h_freq=30.0)

    # Extract epochs from the filtered data
    epochs = extract_epochs(raw_)
    
    # exploratory data analysis (EDA)
    if visualize == 1:
        plot_frequncy(raw, raw_)
    elif visualize == 2:
        psd_visualizatio(raw, raw_)
    if visualize == 3:
        powerVSfrequency(epochs, channels=["C3", "C4", "Cz", "Pz", "Fz", "O1", "O2", "C5", "C6", 'P8', "PO7", "Oz"])
        


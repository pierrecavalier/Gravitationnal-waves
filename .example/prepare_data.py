import pandas as pd
import numpy as np
import copy
from scipy.signal import find_peaks, filtfilt, welch, decimate
import matplotlib.pyplot as plt
from numpy.fft import fft, fftfreq, fftshift
import argparse
import sys
import os

# Ajouter le chemin d'accès au dossier contenant analysis.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from analysis import *
np.random.seed(0)

parser = argparse.ArgumentParser(description='Peak generator')
### -------  settings --------------
parser.add_argument('--frequencies', type=list, default=[173])
parser.add_argument('--qvalues', type=list, default=[1], help='Value is times 1e4')
parser.add_argument('--amplitudes', type=list, default=[50])
parser.add_argument('--name', type=str, default='_data_sample')
parser.add_argument('--nb_sample', type=int, default=50, help='Number of different signals')
parser.add_argument('--size', type=int, default=10000, help='Size of one signal')

args = parser.parse_args()

signal, base, I0 = peak_generator(args.frequencies, args.qvalues, args.amplitudes, duration=500, steps=False)

signals = np.sum(signal, axis=0)

decimated_signal = decimate(signals, 8)
decimated_base = decimate(base, 8)

num_samples = args.nb_sample
sample_size = args.size

X_data = np.zeros((sample_size, num_samples))
Y_data = np.zeros((sample_size, num_samples))

for i in range(num_samples):
    start = sample_size * i
    end = sample_size * (i + 1)
    X_data[:,i] = decimated_signal[start:end]
    Y_data[:,i] = decimated_base[start:end]

name  = args.name
np.savetxt('/home/pierre/Gravitationnal-waves/.example/data/X' + name + '.txt', X_data, delimiter=',')
np.savetxt('/home/pierre/Gravitationnal-waves/.example/data/Y' + name + '.txt', Y_data, delimiter=',')

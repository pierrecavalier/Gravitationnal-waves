from torch.utils.data import DataLoader
from torch.autograd import Variable
import torch
import argparse
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
class DataLoaderH(object):

    # train and valid is the ratio of training set and validation set. test = 1 - train - valid
    def __init__(self, file_with, file_without, train, valid, horizon, window, normalize=2):
        self.P = window
        self.h = horizon
        
        self.rawdat_with = file_with
        self.dat_with = np.zeros(self.rawdat_with.shape)
        
        self.rawdat_without = file_without
        self.dat_without = np.zeros(self.rawdat_without.shape)

        self.n, self.m = self.dat_with.shape
        self.scale = 1e-8*np.ones(self.m)
        self.bias =  np.zeros(self.m)
        self._normalized(normalize)
        self._split(int(train * self.n), int((train + valid) * self.n), self.n)

        self.scale = torch.from_numpy(self.scale).float()
        self.bias = torch.from_numpy(self.bias).float()

        self.scale = self.scale.cuda()
        self.scale = Variable(self.scale)
        self.bias = self.bias.cuda()
        self.bias = Variable(self.bias)

    def _normalized(self, normalize):

        if (normalize == 0):
            self.dat_with = self.rawdat_with/1e-8
            self.dat_without = self.rawdat_without/1e-8

        if (normalize == 1):
            # normalized by the maximum value of entire matrix.
            self.dat_with = self.rawdat_with / np.max(self.rawdat_with)
            self.dat_without = self.rawdat_without / np.max(self.rawdat_with)
        
        if (normalize == 2):
            # normlized by the maximum value of each row (sensor).
            for i in range(self.m):
                self.scale[i] = np.max(np.abs(self.rawdat_with[:, i]))
                self.dat_with[:, i] = self.rawdat_with[:, i] / np.max(np.abs(self.rawdat_with[:, i]))
                self.dat_without[:, i] = self.rawdat_without[:, i] / np.max(np.abs(self.rawdat_with[:, i]))

        if (normalize == 3):
            # normlized by the mean/std value of each row (sensor).
            for i in range(self.m):
                self.scale[i] = np.std(self.rawdat_with[:, i]) #std
                self.bias[i] = np.mean(self.rawdat_with[:, i])
                self.dat_with[:, i] = (self.rawdat_with[:, i] - self.bias[i]) / self.scale[i]
                self.dat_without[:, i] = (self.rawdat_without[:, i] - self.bias[i]) / self.scale[i]
                
        if (normalize == 4):
            # normlized by the mean/std value of each row (sensor).
            for i in range(self.m):
                self.scale[i] = np.std(self.rawdat_with[:int(self.dat_with.shape[0]*0.7), i]) #std
                self.bias[i] = np.mean(self.rawdat_with[:int(self.dat_with.shape[0]*0.7), i])
                self.dat_with[:, i] = (self.rawdat_with[:, i] - self.bias[i]) / self.scale[i]
                self.dat_without[:, i] = (self.rawdat_without[:, i] - self.bias[i]) / self.scale[i]

    def _split(self, train, valid, test):

        train_set = range(self.P - 1, train)
        self.train = self._batchify(train_set, self.h)


    def _batchify(self, idx_set, horizon):
        n = len(idx_set)
        X = torch.zeros((n, self.P, self.m))
        for i in range(n):
            end = idx_set[i] + 1
            start_with = end - self.P
            start_without = end - self.h
            X[i, :, :] = torch.from_numpy(self.dat_with[start_with:end, :])
            # Y[i, :, :] = torch.from_numpy(self.dat[idx_set[i] - self.h:idx_set[i], :])


        return [X]

    def get_batches(self, inputs, batch_size, shuffle=True):
        length = len(inputs)
        if shuffle:
            index = torch.randperm(length)
        else:
            index = torch.LongTensor(range(length))
        start_idx = 0
        while (start_idx < length):
            end_idx = min(length, start_idx + batch_size)
            excerpt = index[start_idx:end_idx]
            X = inputs[excerpt]
            X = X.cuda()
            yield Variable(X)
            start_idx += batch_size

parser = argparse.ArgumentParser(description='Peak generator')
### -------  settings --------------
parser.add_argument('--model', type=str, default='/home/pierre/Gravitationnal-waves/.example/model/scinet_kernel_8_level_2_stacks_1_.pt')
parser.add_argument('--nb_sample', type=int, default=50, help='Number of different signals') #Parameters of the model itself
parser.add_argument('--size', type=int, default=2048, help='Size of one signal')
parser.add_argument('--timeseries', type=str, default='/home/pierre/Gravitationnal-waves/.example/data/gw_test.txt')
parser.add_argument('--amplitude', type=float, default=1e-8) #Expected amplitude of the signal to be 1e-8 (this part of the code should be modified)
parser.add_argument('--output', type=str, default='/home/pierre/Gravitationnal-waves/.example/data/gw_test_reconstructed.txt')
args = parser.parse_args()

signal = np.loadtxt(args.timeseries, delimiter=',')
model = torch.load(args.model)

num_samples = args.nb_sample
sample_size = args.size

X_data = np.zeros((sample_size, num_samples))

if len(signal) > sample_size*num_samples:
    signal = signal[:sample_size*num_samples]
    print("Warning: The signal was cut to the first 50 seconds to fit the number of samples")

if len(signal)%2048 != 0:
    print("Warning: The signal was cut to have a round number of second")
    print(f"Bins lost: {len(signal)%2048}, seconds lost: {(len(signal)%2048)/2048}")
    signal = signal[:-(len(signal)%2048)]

for i in range(len(signal)//2048):
    start = sample_size * i
    end = sample_size * (i + 1)
    X_data[:,i] = signal[start:end]

dataset = DataLoaderH(X_data, X_data, 1, 0, 2048, 2048, normalize=0)

for tx in dataset.get_batches(dataset.train[0], 1, shuffle = False):
    with torch.no_grad():
        forecast = model['model'](tx)

forecast = forecast.cpu().detach().numpy()

reconstruct = []

for i in range(len(signal)//2048):
    reconstruct = np.concatenate((reconstruct, args.amplitude*forecast[0, :, i]))

np.savetxt(args.output, reconstruct)
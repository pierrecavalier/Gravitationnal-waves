
import pandas as pd
import numpy as np
import copy
import matplotlib.pyplot as plt

import os
import math
import time
import os
import torch
import argparse
import warnings
import torch
import torch.nn as nn
from numpy.fft import fft, fftfreq, fftshift
from datetime import datetime
from torch import optim
from torch.utils.data import DataLoader
from torch.autograd import Variable
from experiments.exp_basic import Exp_Basic
from metrics.Finantial_metics import MSE, MAE
from utils.tools import EarlyStopping, adjust_learning_rate, save_model, load_model
from metrics.ETTh_metrics import metric
from utils.math_utils import smooth_l1_loss
from models.SCINet import SCINet
from models.SCINet_decompose import SCINet_decompose

warnings.filterwarnings('ignore')

#Set parameters
duration = 4096
fs = 16384

parser = argparse.ArgumentParser(description='SCINet on financial datasets')
### -------  dataset settings --------------
parser.add_argument('--input_dim', type=str, default=50)
parser.add_argument('--dataset_name', type=str, default="50000x50_500Hz")
parser.add_argument('--X', type=str, default='data/X_data.txt')
parser.add_argument('--Y', type=str, default='data/Y_data.txt')
parser.add_argument('--normalize', type=int, default=2)

### -------  device settings --------------
parser.add_argument('--device',type=str,default='cuda:0',help='')
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--gpu', type=int, default=0, help='gpu')

### -------  input/output length settings --------------                                                                            
parser.add_argument('--window_size', type=int, default=256, help='input length')
parser.add_argument('--horizon', type=int, default=256, help='prediction length')
parser.add_argument('--concat_len', type=int, default=165)
parser.add_argument('--single_step', type=int, default=0, help='only supervise the final setp')
parser.add_argument('--single_step_output_One', type=int, default=0, help='only output the single final step')
parser.add_argument('--lastWeight', type=float, default=1.0,help='Loss weight lambda on the final step')

### -------  training settings --------------  
parser.add_argument('--train', type=bool, default=True)
parser.add_argument('--resume', type=bool, default=False)
parser.add_argument('--evaluate', type=bool, default=False)
parser.add_argument('--log_interval', type=int, default=2000, metavar='N',
                    help='report interval')
parser.add_argument('--save', type=str, default='model/nightmodel.pt',
                    help='path to save the final model')
parser.add_argument('--optim', type=str, default='adam')
parser.add_argument('--L1Loss', type=bool, default=False)
parser.add_argument('--SpecLoss', type=bool, default=True)
parser.add_argument('--num_nodes',type=int,default=8,help='number of nodes/variables')
parser.add_argument('--batch_size',type=int,default=16,help='batch size')
parser.add_argument('--lr',type=float,default=9e-3,help='learning rate')
parser.add_argument('--weight_decay',type=float,default=0.00001,help='weight decay rate')
parser.add_argument('--epochs',type=int,default=50,help='')
parser.add_argument('--lradj', type=int, default=1,help='adjust learning rate')
parser.add_argument('--save_path', type=str, default='exp/financial_checkpoints/')
parser.add_argument('--model_name', type=str, default='SCINet')

### -------  model settings --------------  
parser.add_argument('--hidden-size', default=1.0, type=float, help='hidden channel of module')# H, EXPANSION RATE
parser.add_argument('--INN', default=1, type=int, help='use INN or basic strategy')
parser.add_argument('--kernel', default=8, type=int, help='kernel size')#k kernel size
parser.add_argument('--dilation', default=1, type=int, help='dilation')
parser.add_argument('--positionalEcoding', type = bool , default=False)
parser.add_argument('--dropout', type=float, default=0)
parser.add_argument('--groups', type=int, default=1)
parser.add_argument('--levels', type=int, default=2)
parser.add_argument('--num_decoder_layer', type=int, default=2)
parser.add_argument('--stacks', type=int, default=1)
parser.add_argument('--long_term_forecast', action='store_true', default=False)
parser.add_argument('--RIN', type=bool, default=False)
parser.add_argument('--decompose', type=bool,default=False)

args = parser.parse_args()



class DataLoaderH(object):
    # train and valid is the ratio of training set and validation set. test = 1 - train - valid
    def __init__(self, file_name_with, file_name_without,  train, valid, horizon, window, normalize=2):
        self.P = window
        self.h = horizon
        fin_with = open(file_name_with)
        
        self.rawdat_with = np.loadtxt(fin_with, delimiter=',')
        self.dat_with = np.zeros(self.rawdat_with.shape)

        fin_with = open(file_name_with)
        fin_without = open(file_name_without)
        
        self.rawdat_without = np.loadtxt(fin_without, delimiter=',')
        self.dat_without = np.zeros(self.rawdat_without.shape)

        self.n, self.m = self.dat_with.shape
        self.normalize = 2
        self.scale = np.ones(self.m)
        self.bias =  np.zeros(self.m)
        self._normalized(normalize)
        self._split(int(train * self.n), int((train + valid) * self.n), self.n)

        self.scale = torch.from_numpy(self.scale).float()
        self.bias = torch.from_numpy(self.bias).float()
        tmp = self.test[1] * self.scale.expand(self.test[1].size(0), self.h, self.m)

        self.scale = self.scale.cuda()
        self.scale = Variable(self.scale)
        self.bias = self.bias.cuda()
        self.bias = Variable(self.bias)

        tmp = tmp[:, -1, :].squeeze()
        self.rse = normal_std(tmp)
        self.rae = torch.mean(torch.abs(tmp - torch.mean(tmp)))

    def _normalized(self, normalize):

        if (normalize == 0):
            self.dat_with = self.rawdat_with
            self.dat_without = self.rawdat_without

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

        train_set = range(self.P + self.h - 1, train)
        valid_set = range(train, valid)
        test_set = range(valid, self.n)
        self.train = self._batchify(train_set, self.h)
        self.valid = self._batchify(valid_set, self.h)
        self.test = self._batchify(test_set, self.h)

    def _batchify(self, idx_set, horizon):
        n = len(idx_set)
        X = torch.zeros((n, self.P, self.m))
        Y = torch.zeros((n, self.h, self.m))
        for i in range(n):
            end = idx_set[i] + 1
            start_with = end - self.P
            start_without = end - self.h
            X[i, :, :] = torch.from_numpy(self.dat_with[start_with:end, :])
            # Y[i, :, :] = torch.from_numpy(self.dat[idx_set[i] - self.h:idx_set[i], :])
            Y[i, :, :] = torch.from_numpy(self.dat_without[start_without:end, :])


        return [X, Y]

    def get_batches(self, inputs, targets, batch_size, shuffle=True):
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
            Y = targets[excerpt]
            X = X.cuda()
            Y = Y.cuda()
            yield Variable(X), Variable(Y)
            start_idx += batch_size

def STFTLoss(forecast, target, n_fft=64, hop_length=None):
    loss = torch.zeros(forecast.shape[-1])
    for i in range(forecast.shape[-1]):
        stft_forecast = torch.stft(forecast[:, :, i], n_fft=n_fft, hop_length=hop_length, return_complex=True)
        stft_target = torch.stft(target[:, :, i], n_fft=n_fft, hop_length=hop_length, return_complex=True)
        loss[i] = torch.mean(torch.abs(stft_forecast - stft_target))
    return 1e12*loss.mean()

def normal_std(x):
    return x.std() * np.sqrt((len(x) - 1.) / (len(x)))

class Exp(Exp_Basic):
    def __init__(self, args):
        super(Exp, self).__init__(args)
        if self.args.L1Loss:
            self.criterion = smooth_l1_loss
        elif self.args.SpecLoss:
            self.criterion = STFTLoss
        else:
            self.criterion = nn.MSELoss(size_average=False).cuda()
        self.evaluateL2 = nn.MSELoss(size_average=False).cuda()
        self.evaluateL1 = nn.L1Loss(size_average=False).cuda()
    
    def _build_model(self):
        self.input_dim = self.args.input_dim

        if self.args.decompose:
            model = SCINet_decomp(
                output_len=self.args.horizon,
                input_len=self.args.window_size,
                input_dim=self.input_dim,
                hid_size=self.args.hidden_size,
                num_stacks=self.args.stacks,
                num_levels=self.args.levels,
                num_decoder_layer=self.args.num_decoder_layer,
                concat_len=self.args.concat_len,
                groups=self.args.groups,
                kernel=self.args.kernel,
                dropout=self.args.dropout,
                single_step_output_One=self.args.single_step_output_One,
                positionalE=self.args.positionalEcoding,
                modified=True,
                RIN=self.args.RIN
            )
            
        else: 
            
            model = SCINet(
                output_len=self.args.horizon,
                input_len=self.args.window_size,
                input_dim=self.input_dim,
                hid_size=self.args.hidden_size,
                num_stacks=self.args.stacks,
                num_levels=self.args.levels,
                num_decoder_layer=self.args.num_decoder_layer,
                concat_len=self.args.concat_len,
                groups=self.args.groups,
                kernel=self.args.kernel,
                dropout=self.args.dropout,
                single_step_output_One=self.args.single_step_output_One,
                positionalE=self.args.positionalEcoding,
                modified=True,
                RIN=self.args.RIN
            )
        print(model)
        return model
    
    def _get_data(self):
        return DataLoaderH(self.args.X, self.args.Y, 0.7, 0.1, self.args.horizon, self.args.window_size, self.args.normalize)


    def _select_optimizer(self):
        return torch.optim.Adam(params=self.model.parameters(), lr=self.args.lr, betas=(0.9, 0.999), weight_decay=1e-5)


    def train(self):

        best_val=10000000
        optim=self._select_optimizer()

        data=self._get_data()
        X=data.train[0]
        Y=data.train[1]
        save_path = os.path.join(self.args.save_path, self.args.model_name)
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        if self.args.resume:
            self.model, lr, epoch_start = load_model(self.model, save_path, model_name=self.args.dataset_name, horizon=self.args.horizon)
        else:
            epoch_start = 0
        
        
        self.train_error = []
        self.test_error = []


        for epoch in range(epoch_start, self.args.epochs):
            epoch_start_time = time.time()
            iter = 0
            self.model.train()
            n_samples = 0
            final_loss = 0
            min_loss = 0

            best_test_loss = 10000000

            lr = adjust_learning_rate(optim, epoch, self.args)
            for tx, ty in data.get_batches(X, Y, self.args.batch_size, True):
                self.model.zero_grad()             #torch.Size([32, 168, 137])

                if self.args.stacks == 1:

                    forecast = self.model(tx)
                    
                elif self.args.stacks == 2:

                    forecast, res = self.model(tx)
                    

                scale = data.scale.expand(forecast.size(0), self.args.horizon, data.m)
                bias = data.bias.expand(forecast.size(0), self.args.horizon, data.m)
                weight = torch.tensor(self.args.lastWeight).cuda() #used with multi-step
                

                loss = self.criterion(forecast * scale + bias, ty * scale + bias)

                loss.backward()

                final_loss  += loss.item()

                if self.args.stacks == 2:
                    min_loss  += loss_m.item()
                n_samples += (forecast.size(0) * data.m)
                grad_norm = optim.step()

                if iter%100==0:
                    print('iter:{:3d} | loss: {:.20f}'.format(iter, loss.item()/(forecast.size(0) * data.m)))
                
                iter += 1


            test_loss = self.stft(data, data.test[0], data.test[1], n_fft=64, hop_length=None)

            if test_loss < best_test_loss:
                best_test_loss = test_loss
                torch.save({'model': self.model}, 'model/scinet_test.pt')

            print('| EncoDeco: end of epoch {:3d} | time: {:5.2f}s | train_loss {:5.4f}| test_loss {:5.4f} '.format(epoch + 1, (time.time() - epoch_start_time), final_loss/n_samples, test_loss), flush=True)
            
            self.train_error.append(final_loss/n_samples)
            self.test_error.append(test_loss)

        return final_loss / n_samples

    def stft(self, data, X, Y, n_fft=64, hop_length=None):
        loss = 0
        n = 0   
        for X, Y in data.get_batches(X, Y, self.args.batch_size, False):
            with torch.no_grad():
                forecast = self.model(X)
                n += forecast.size(0)

                scale = data.scale.expand(forecast.size(0), self.args.horizon, data.m)
                bias = data.bias.expand(forecast.size(0),self.args.horizon, data.m)
                loss += STFTLoss(forecast* scale + bias, Y* scale + bias, n_fft=n_fft, hop_length=hop_length).item()

        return loss/(data.m*n)

torch.manual_seed(4321)  # reproducible
torch.cuda.manual_seed_all(4321)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True  # Can change it to False --> default: False
torch.backends.cudnn.enabled = True


if not args.long_term_forecast:
    args.concat_len = args.window_size - args.horizon


kernels = [8, 16, 32]
groups = [1, 2, 5]
levels = [1, 2]

for kernel in kernels:
    for group in groups:
        for level in levels:

            args.kernel = kernel
            args.groups = group
            args.levels = level

            Exp=Exp
            exp=Exp(args)

           

            data=exp._get_data()
            before_train = datetime.now().timestamp()
            print("===================Normal-Start=========================")
            print(f'kernel: {args.kernel}, groups: {args.groups}, levels: {args.levels}')
            normalize_statistic = exp.train()
            after_train = datetime.now().timestamp()
            print(f'Training took {(after_train - before_train) / 60} minutes')
            print("===================Normal-End=========================")
            np.savetxt(f'result/train_error_k_{args.kernel}_g_{args.groups}l_{args.levels}.txt', exp.train_error)
            np.savetxt(f'result/test_error_k_{args.kernel}_g_{args.groups}l_{args.levels}.txt', exp.test_error)
            torch.save({'model': exp.model}, f'model/scinet_500Hz_k_{args.kernel}_g_{args.groups}_l_{args.levels}.pt')


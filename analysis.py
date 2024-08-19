import numpy as np
import copy
from scipy.signal import find_peaks, filtfilt, stft, welch
import matplotlib.pyplot as plt
from numpy.fft import fft, fftfreq, fftshift
from mpl_toolkits.axes_grid1 import make_axes_locatable

class ViewSignal():
    """
    A class to view the signal in different ways namely:
    - plot: plot the signal
    - phase: plot the phase of the signal
    - stft: plot the Short Time Fourier Transform of the signal
    - psd: plot the Power Spectral Density of the signal
    - fft: plot the Fast Fourier Transform of the signal
    """
    def __init__(self, signal, fs = 16384):
        self.signal = signal
        self.fs = fs
        self.duration = len(signal)/fs
        self.time = np.linspace(0, self.duration, len(signal))

    def summary(self, nperseg=256, noverlap=0):
        fig, ax = plt.subplots(3, 2, figsize=(15, 10))
        dic = {}

        self.plot(ax[0, 0])
        self.phase(ax[0, 1])
        axe, f, t, Zxx = self.stft(ax=ax[1, 0], fig=fig)
        dic['stft'] = {'f': f, 't': t, 'Zxx': Zxx}
        f, psd = self.psd(ax=ax[1, 1])
        dic['psd'] = {'f': f, 'Pxx': psd}
        f, y = self.fft(ax[2, 0])
        dic['fft'] = {'f': f, 'y': y}
        
        fig.subplots_adjust(hspace=0.5)
        plt.show()
        return dic

    def plot(self, ax = None):
        if not ax:
            fig, ax = plt.subplots()
        

        ax.plot(self.time, self.signal)
        ax.set_title('Signal')
        ax.set_ylabel('Amplitude')
        ax.set_xlabel('Samples')
        ax.grid(True)

    def phase(self, ax = None):
        if not ax:
            fig, ax = plt.subplots()
        
        ax.plot(self.time, np.angle(self.signal))
        ax.set_title('Phase')
        ax.set_ylabel('Phase [radians]')
        ax.set_xlabel('Samples')
        ax.grid(True)

        return ax

    def stft(self, nperseg=256, noverlap=0, ax = None, fig = None):
        f, t, Zxx = stft(self.signal, fs=self.fs, nperseg=nperseg, noverlap=noverlap)
        
        if not ax:
            fig, ax = plt.subplots()
            
        axes = ax.pcolormesh(t, f, np.abs(Zxx), shading='gouraud')
        plt.colorbar(axes)
        ax.set_title('STFT Magnitude')
        ax.set_ylabel('Frequency [Hz]')
        ax.set_xlabel('Time [sec]')
        ax.grid(True)

        return ax, f, t, Zxx

    def psd(self, nperseg=256, noverlap=0, ax = None):
        f, Pxx = welch(self.signal, fs=self.fs, nperseg=nperseg, noverlap=noverlap)

        if not ax:
            fig, ax = plt.subplots()
        
        ax.plot(f, 10*np.log10(Pxx))
        ax.set_title('PSD')
        ax.set_ylabel('Power/Frequency [dB/Hz]')
        ax.set_xlabel('Frequency [Hz]')
        ax.grid(True)

        return f, Pxx

    def fft(self, ax = None):
        N = len(self.signal)
        T = 1/self.fs
        yf = fft(self.signal)
        xf = fftfreq(N, T)
        xf = fftshift(xf)
        yplot = fftshift(yf)

        if not ax:
            fig, ax = plt.subplots()

        ax.plot(xf, 1.0/N * np.abs(yplot))
        ax.set_title('FFT')
        ax.set_ylabel('Magnitude')
        ax.set_xlabel('Frequency [Hz]')
        ax.grid(True)

        return xf, yplot

class ComparingSignals():
    """
    A expansion of class ViewSignal to compare signals in different ways namely:
    - plot: plot the signal
    - phase: plot the phase of the signal
    - stft: plot the Short Time Fourier Transform of the signal
    - psd: plot the Power Spectral Density of the signal
    - fft: plot the Fast Fourier Transform of the signal
    """
    def __init__(self, signals, fs = 16384):
        self.signals = signals
        self.nb = len(signals)

        if type(fs) == int:
            self.fs = [fs]*len(signals)
        else:
            self.fs = fs

        self.durations = [len(signal)/f for signal, f in zip(self.signals, self.fs)]
        self.time = [np.linspace(0, duration, len(signal)) for signal, duration in zip(self.signals, self.durations)]
        self.dic = {}

        for i in range(self.nb):
            self.dic[i] = {}

    def summary(self, nperseg=256, noverlap=0, titles = []):
        fig, ax = plt.subplots(5, self.nb, figsize=(8*self.nb, 20))

        self.plot(ax[0, :])
        self.phase(ax[1, :])
        self.stft(ax=ax[2, :])
        self.psd(ax=ax[3, :])
        self.fft(ax[4, :])
        
        fig.subplots_adjust(hspace=0.5)
        plt.show()

    def plot(self, ax = None, titles = None):
        if type(ax) == None:
            fig, ax = plt.subplots(1, self.nb)

        for i, signal, time in zip(range(self.nb), self.signals, self.time):
            ax[i].plot(time, signal)
            if type(titles) == None:
                ax[i].set_title('Signal {}'.format(i+1))

            else:
                ax[i].set_title(titles[i])

            ax[i].set_ylabel('Amplitude')
            ax[i].set_xlabel('Samples')
            ax[i].grid(True)

    def phase(self, ax = None):
        if type(ax) == None:
            fig, ax = plt.subplots(1, self.nb)

        for i, signal, time in zip(range(self.nb), self.signals, self.time):
            ax[i].plot(time, np.angle(signal))
            ax[i].set_title('Phase')
            ax[i].set_ylabel('Phase [radians]')
            ax[i].set_xlabel('Samples')
            ax[i].grid(True)

    def stft(self, nperseg=256, noverlap=0, ax = None):
        for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
            f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
        
            if type(ax) == None:
                fig, ax = plt.subplots()
                
            axes = ax[i].pcolormesh(t, f, np.abs(Zxx), shading='gouraud')
            plt.colorbar(axes)
            ax[i].set_title('STFT Magnitude')
            ax[i].set_ylabel('Frequency [Hz]')
            ax[i].set_xlabel('Time [sec]')
            ax[i].grid(True)

            self.dic[i]['stft'] = {'f': f, 't': t, 'Zxx': Zxx}


    def psd(self, nperseg=256, noverlap=0, ax = None):
        for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
            f, Pxx = welch(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)

            if type(ax) == None:
                fig, ax = plt.subplots()
            
            ax[i].plot(f, 10*np.log10(Pxx))
            ax[i].set_title('PSD')
            ax[i].set_ylabel('Power/Frequency [dB/Hz]')
            ax[i].set_xlabel('Frequency [Hz]')
            ax[i].grid(True)

            self.dic[i]['psd'] = {'f': f, 'Pxx': Pxx}

    def fft(self, ax = None):
        for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
            N = len(signal)
            T = 1/fs
            yf = fft(signal)
            xf = fftfreq(N, T)
            xf = fftshift(xf)
            yplot = fftshift(yf)

            if type(ax) == None:
                fig, ax = plt.subplots()

            ax[i].plot(xf, 1.0/N * np.abs(yplot))
            ax[i].set_title('FFT')
            ax[i].set_ylabel('Magnitude')
            ax[i].set_xlabel('Frequency [Hz]')
            ax[i].grid(True)

            self.dic[i]['fft'] = {'f': xf, 'y': yplot}

def plot_spectrogram(psd, ax, title = None, find_peak = False, threshold = 1, peak_line = '', v_line = [], x_lim = [], y_lim = []):
    '''
    Plot the spectrogram of a PSD with a zoom on the frequencies between low and high

    Parameters
    ----------
    - psd: gwpy.frequencyseries.frequencyseries
        The PSD (Power Spectral Density) data.

    - ax: axes
        The matplotlib Axes object to plot on. If not provided, a new figure and axes will be created.

    - title (optional): float
        The title of the plot.

    - find_peak (optional): bool
        A boolean indicating whether to find and plot peaks in the spectrogram.

    - threshold (optional): float
        The threshold value for peak detection.

    - peak_line (optional): bool
        A boolean indicating whether to plot a vertical line at the detected peak.

    - vline (optional): array of couple of float
        A array containing the x-axis and the color values for the vertical line.

    - x_lim (optional): array of float
        The x-axis limits of the plot.

    - y_lim (optional): array of float
        The y-axis limits of the plot.


    Returns
    -------
    idx: array
        The indexes of the peaks if find_peak is True.
    
    freq: array
        The frequencies of the peaks if find_peak is True.

    Add the figure to ax.
    '''

    frequencies = np.array(psd.frequencies)

    ax.plot(psd)
    

    
    if x_lim:
        ax.set_xlim(left=x_lim[0], right=x_lim[1])
    
    if y_lim:
        ax.set_ylim(bottom=y_lim[0], top=y_lim[1])

    ax.set_ylabel('PSD')
    ax.set_yscale('log')
    ax.set_xscale('log')


    
    if title:
        ax.set_title(title)


    for x, color in v_line:
        ax.axvline(x, color=color, linestyle='--')


    if find_peak:
        freq = []
        bool_idx = (frequencies > x_lim[0]) & (frequencies < x_lim[1])

        temp = copy.deepcopy(psd)
        temp[~bool_idx] = 0 
        temp = np.array(temp)
        
        idx, _ = find_peaks(temp, threshold = threshold * np.mean(temp[temp != 0]))
        
        if peak_line:
            if len(idx) > 0:
                for index in idx:
                    freq.append(frequencies[index])
                    ax.axvline(frequencies[index], color=peak_line, linestyle='--')
                

                ax.axvline(frequencies[idx[0]], color='red', linestyle='--', label='Violin modes')
                ax.legend()

            return idx, freq
    
    return


def plot_fft(fftdata, fftfreq, ax, title = None, find_peak = False, threshold = 1, peak_line = '', v_line = [], x_lim = [], y_lim = []):
    '''
    Plot the spectrogram of a PSD with a zoom on the frequencies between low and high

    Parameters
    ----------
    - fftdata: array
        The shifted fft of the data

    - fftfreq: array
        The shifted frequencies of the fft

    - ax: axes
        The matplotlib Axes object to plot on. If not provided, a new figure and axes will be created.

    - title (optional): float
        The title of the plot.

    - find_peak (optional): bool
        A boolean indicating whether to find and plot peaks in the spectrogram.

    - threshold (optional): float
        The threshold value for peak detection.

    - peak_line (optional): bool
        A boolean indicating whether to plot a vertical line at the detected peak.

    - vline (optional): array of couple of float
        A array containing the x-axis and the color values for the vertical line.

    - x_lim (optional): array of float
        The x-axis limits of the plot.

    - y_lim (optional): array of float
        The y-axis limits of the plot.


    Returns
    -------
    idx: array
        The indexes of the peaks if find_peak is True.
    
    freq: array
        The frequencies of the peaks if find_peak is True.

    Add the figure to ax.
    '''
    frequencies = fftfreq

    bool_idx = np.full_like(frequencies, True)

    if x_lim:
        bool_idx = (frequencies > x_lim[0]) & (frequencies < x_lim[1])

        ax.plot(fftfreq[bool_idx], fftdata[bool_idx])

        ax.set_xlim(left=x_lim[0], right=x_lim[1])

    else:
        ax.plot(fftfreq, fftdata)
    
    if y_lim:
        ax.set_ylim(bottom=y_lim[0], top=y_lim[1])

    ax.set_ylabel('FFT')
    ax.set_yscale('log')
    ax.set_xscale('log')


    
    if title:
        ax.set_title(title)


    for x, color in v_line:
        if x_lim and x:
            if x < x_lim[1] and x > x_lim[0]:
                ax.axvline(x, color=color, linestyle='--')

        else:
            ax.axvline(x, color=color, linestyle='--')


    if find_peak:
        freq = []

        temp = copy.deepcopy(fftfreq)
        temp[~bool_idx] = 0 
        temp = np.array(temp)
        
        idx, _ = find_peaks(temp, threshold = threshold * np.mean(temp[temp != 0]))
        
        if peak_line:
            check = False
            for index in idx:
                if x_lim:
                    if frequencies[index] < x_lim[1] and frequencies[index] > x_lim[0]:
                        freq.append(frequencies[index])
                        ax.axvline(frequencies[index], color=peak_line, linestyle='--')
                        check = True
                
                else:
                    freq.append(frequencies[index])
                    ax.axvline(frequencies[index], color=peak_line, linestyle='--')
                    check = True

            if check:
                ax.axvline(frequencies[idx[0]], color='red', linestyle='--', label='Violin modes')
                ax.legend()

            return idx, freq
    
    return

def peak_generator(frequency_tab, Q_tab, amplitude_tab, correction = True, fs = 16384, duration = 4096, steps = False):
    '''
    Generate a list of peaks with the frequency, the Q factor and the amplitude of the peak.

    Parameters
    ----------
    - frequency_tab: array
        The frequencies of the peaks.

    - Q_tab: array
        The Q factors of the peaks.

    - amplitude_tab: array
        The amplitudes of the peaks in dB.

    - correction (optional): bool
        A boolean indicating whether to correct the frequency factor of the peaks with linear regression appoximation.

    - fs (optional): int
        The sampling frequency in Hertz.

    - duration (optional): int
        The duration of the data in seconds.

    - steps (optional): bool
        A boolean indicating whether to show intermediate steps.
        Careful, it might take a while

    Returns
    -------
    signal: array
        The signal of the peaks with random noise

    a plot of the PSD of the signal with the peaks and the "subsignals" for every peak in frequency if steps is True.
    '''
    
    _, slope, intercept = np.loadtxt("shift/coeff.txt")

    T = 1 / fs
    T2 = np.power(T, 2)

    base_noise = 1e-8*np.random.randn(duration*fs)
    
    signal = np.zeros_like(base_noise)

    res = 2**21

    f, Pxx = welch(base_noise, fs=fs, nperseg = res)

    average = np.mean(Pxx)/10 #Setting the noise to 10dB

    counter = 0
    if steps:
        fig = plt.figure(figsize=(30, 9))
        Pxx_dB = 10 * np.log10(Pxx / average)
        plt.plot(f, Pxx_dB, label = 'Base noise', linewidth=0.5, color = "tab:green")

    for i in range(len(frequency_tab)):
        if correction:
            w0 = ((1-slope)*frequency_tab[i] - intercept) * 2 * np.pi

        else: 
            w0 = frequency_tab[i] * 2 * np.pi

        w02 = np.power(w0, 2)
        Q = Q_tab[i]*1e4
        amplitude = amplitude_tab[i]

        b = [T2*Q, 2*T2*Q, T2*Q]
        a = [4*Q + 2*T*w0 + T2*Q*w02, -8*Q + 2*T2*Q*w02, 4*Q - 2*T*w0 + T2*Q*w02]

        noise = np.random.randn(duration*fs)

        fsignal = filtfilt(b, a, noise)

        f, Pxx = welch(fsignal, fs=fs, nperseg = res)


        max_psd = np.max(Pxx)
        modulator = np.sqrt(np.power(10, amplitude/10 - np.log10(max_psd/average)))
        fsignal *= modulator


        if steps:
            f, Pxx = welch(fsignal, fs=fs, nperseg = res) 
            Pxx_dB = 10 * np.log10(Pxx / average)
            peaks, _ = find_peaks(Pxx_dB, height=30)
            counter += len(peaks)

            if i == 0:
                plt.plot(f[peaks], Pxx_dB[peaks], "x", color = "tab:red", label = "Peak on one independant signal")
                plt.plot(f, Pxx_dB, color = "tab:orange", linewidth=0.5, linestyle = '--', label = "One independant signal")

            else:
                plt.plot(f[peaks], Pxx_dB[peaks], "x", color = "tab:red")
                plt.plot(f, Pxx_dB, color = "tab:orange", linewidth=0.5, linestyle = '--')

        signal += fsignal

    if steps:
        f, Pxx = welch(signal+base_noise, fs=fs, nperseg = res)
        Pxx_dB = 10 * np.log10(Pxx / average)
        plt.plot(f, Pxx_dB, color = "tab:blue", linewidth=0.8, label = 'Final signal')
        plt.xlim(frequency_tab[np.argmin(frequency_tab)] - 2, frequency_tab[np.argmax(frequency_tab)] + 2)
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('PSD [dB]')
        plt.ylim(-5, np.max(amplitude_tab) + 5)
        plt.legend()
        plt.title(f"Peaks found: {counter} - Total peaks: {len(frequency_tab)}")
        plt.grid()
        plt.show()    

    return signal, base_noise, average
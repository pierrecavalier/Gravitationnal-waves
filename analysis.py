import numpy as np
import copy
from scipy.signal import find_peaks, filtfilt, stft, welch
import matplotlib.pyplot as plt
from numpy.fft import fft, fftfreq, fftshift
from mpl_toolkits.axes_grid1 import make_axes_locatable
import scipy.stats as ss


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

    def fft(self, ax = None, plotting = True):
        N = len(self.signal)
        T = 1/self.fs
        yf = fft(self.signal)
        xf = fftfreq(N, T)
        xf = fftshift(xf)
        yplot = fftshift(yf)

        if plotting:
            if not ax:
                fig, ax = plt.subplots()

            ax.plot(xf, 1.0/N * np.abs(yplot))
            ax.set_title('FFT')
            ax.set_ylabel('Magnitude')
            ax.set_xlabel('Frequency [Hz]')
            ax.grid(True)
        
        return xf, yplot
    
    def snr(self):
        xf, yplot = self.fft(plotting = False)
        SNR = np.max(np.abs(yplot))/np.mean(np.abs(yplot))

        return SNR

class ComparingSignals():
    """
    A expansion of class ViewSignal to compare signals in different ways namely:
    - plot: plot the signal
    - phase: plot the phase of the signal
    - stft: plot the Short Time Fourier Transform of the signal
    - psd: plot the Power Spectral Density of the signal
    - fft: plot the Fast Fourier Transform of the signal
    """
    def __init__(self, signals, fs = 16384, I0 = 1):
        self.signals = signals
        self.nb = len(signals)
        self.I0 = I0

        if type(fs) == int:
            self.fs = [fs]*len(signals)
        else:
            self.fs = fs

        self.durations = [len(signal)/f for signal, f in zip(self.signals, self.fs)]
        self.time = [np.linspace(0, duration, len(signal)) for signal, duration in zip(self.signals, self.durations)]
        self.dic = {}

        for i in range(self.nb):
            self.dic[i] = {}

    def summary(self, nperseg=256, noverlap=0, titles = None, samescale = False):
        fig, ax = plt.subplots(5, self.nb, figsize=(6*self.nb, 6*self.nb))

        self.plot(ax=ax[0, :], titles=titles, samescale = samescale)
        self.phase(ax=ax[1, :], titles=titles, samescale = samescale)
        self.stft(ax=ax[2, :], titles=titles, samescale = samescale)
        self.psd(ax=ax[3, :], titles=titles, samescale = samescale)
        self.fft(ax=ax[4, :], titles=titles, samescale = samescale)
        
        plt.show()

    def plot(self, ax = None, titles = None, samescale = False):
        if type(ax) == None:
            fig, ax = plt.subplots(1, self.nb)

        maxi = 0
        mini = 0
        for i, signal, time in zip(range(self.nb), self.signals, self.time):
            ax[i].plot(time, signal)
            if type(titles) == None:
                ax[i].set_title('Signal {}'.format(i+1))

            else:
                ax[i].set_title(titles[i])

            ax[i].set_ylabel('Amplitude')
            ax[i].set_xlabel('Times [s]')
            ax[i].grid(True)

            if np.max(signal) > maxi:
                maxi = np.max(signal)

            
            if np.min(signal) < mini:
                mini = np.min(signal)

        for i in range(self.nb):
            if samescale:
                ax[i].set_ylim(mini, maxi)

    def phase(self, ax = None, titles = None, samescale = False):
        for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
            
            N = len(signal)
            T = 1/fs
            yf = fft(signal)
            xf = fftfreq(N, T)
            xf = fftshift(xf)
            yplot = fftshift(yf)

            if type(ax) == None:
                fig, ax = plt.subplots(1, self.nb)
            
            if i != 2:

                ax[i].plot(xf, np.unwrap(np.angle(yplot)))
            
            if type(titles) == None:
                ax[i].set_title('Signal {}'.format(i+1))

            else:
                ax[i].set_title(titles[i])

            ax[i].set_title('Phase of the FFT')
            ax[i].set_ylabel('Angle [rad]')
            ax[i].set_xlabel('Frequency [rad]')
            ax[i].set_xlim(-5, np.max(xf))
            ax[i].grid(True)
            dis = 5
            if i == 1:
                to_keep = np.unwrap(np.angle(yplot), discont=dis)

            if i == 2:
                ax[i].plot(xf, np.unwrap(np.angle(yplot), discont=dis), label = "Ground truth")
                ax[i].plot(xf, to_keep, label = "Scinet", alpha = 0.5)
                ax[i].legend()


            self.dic[i]['angle'] = {'f': xf, 'angle': np.unwrap(np.angle(yplot))}


    def stft(self, nperseg=256, noverlap=0, ax = None, titles = None, samescale = False):

        maxi = -np.inf
        mini = np.inf

        if type(ax) == None:
            fig, ax = plt.subplots(1, self.nb)

        if samescale:
            for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
                f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)

                if np.max(np.abs(np.abs(Zxx))) > maxi:
                    maxi = np.max(np.abs(Zxx))

                if np.min(np.abs(np.abs(Zxx))) < mini:
                    mini = np.min(np.abs(Zxx))

            for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
                f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
            
                axes = ax[i].pcolormesh(t, f, np.abs(Zxx), shading='gouraud', vmin=mini, vmax=maxi)

        else:
            for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
                f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
                    
                axes = ax[i].pcolormesh(t, f, np.abs(Zxx), shading='gouraud')
                #adding colorbar
                divider = make_axes_locatable(ax[i])
                cax = divider.append_axes('right', size='5%', pad=0.05)
                
                plt.colorbar(axes)
                    
                ax[i].set_title('STFT Magnitude')
                ax[i].set_ylabel('Frequency [Hz]')
                ax[i].set_xlabel('Time [sec]')
                ax[i].grid(True)

        if type(titles) == None:
                ax[i].set_title('Signal {}'.format(i+1))

        else:
            ax[i].set_title(titles[i])

        self.dic[i]['stft'] = {'f': f, 't': t, 'Zxx': Zxx}



    def psd(self, nperseg=256, noverlap=0, ax = None, titles = None, samescale = False):

        maxi = -np.inf
        mini = np.inf

        for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
            f, Pxx = welch(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)

            if type(ax) == None:
                fig, ax = plt.subplots(1, self.nb)
            
            Pxx_dB = 10*np.log10(Pxx/self.I0)

            ax[i].plot(f, Pxx_dB)
            ax[i].set_title('PSD')
            ax[i].set_ylabel('Power/Frequency [dB/Hz]')
            ax[i].set_xlabel('Frequency [Hz]')
            ax[i].grid(True)

            if type(titles) == None:
                ax[i].set_title('Signal {}'.format(i+1))

            else:
                ax[i].set_title(titles[i])

            self.dic[i]['psd'] = {'f': f, 'Pxx': Pxx}

            if np.max(Pxx_dB) > maxi:
                maxi = np.max(Pxx_dB)

            
            if np.min(Pxx_dB) < mini:
                mini = np.min(Pxx_dB)

        for i in range(self.nb):
            if samescale:
                ax[i].set_ylim(mini, 0.95*maxi)

        #for i in range(self.nb):
            #ax[i].axvline(x=500, color='r', linestyle='--', alpha=0.5)



    def fft(self, ax = None, titles = None, samescale = False):

        maxi = -np.inf
        mini = np.inf

        for i, signal, fs in zip(range(self.nb), self.signals, self.fs):
            N = len(signal)
            T = 1/fs
            yf = fft(signal)
            xf = fftfreq(N, T)
            xf = fftshift(xf)
            yplot = fftshift(yf)

            if type(ax) == None:
                fig, ax = plt.subplots(1, self.nb)

            ax[i].plot(xf, 1.0/N * np.abs(yplot))
            ax[i].set_title('FFT')
            ax[i].set_ylabel('Magnitude')
            ax[i].set_xlabel('Frequency [Hz]')
            #ax[i].axvline(x=500, color='r', linestyle='--', alpha=0.5)
            ax[i].set_xlim(-10, fs/2)
            ax[i].grid(True)

            self.dic[i]['fft'] = {'f': xf, 'y': 1.0/N*yplot}

            if np.max(1.0/N * np.abs(yplot)) > maxi:
                maxi = np.max(1.0/N * np.abs(yplot))

            
            if np.min(1.0/N * np.abs(yplot)) < mini:
                mini = np.min(1.0/N * np.abs(yplot))

        for i in range(self.nb):
            if samescale:
                ax[i].set_ylim(mini, 1.05*maxi)
            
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

def peak_generator(frequency_tab, Q_tab, amplitude_tab, correction = True, fs = 16384, duration = 4096, steps = False, base_noise = None):

    T = 1 / fs
    T2 = np.power(T, 2)

    n = duration*fs

    if base_noise is None:
        base_noise = 1e-8*np.random.randn(n)
    
    signal = np.zeros_like(base_noise)
    signal_tab = []
    res = 2**21

    f, Pxx = welch(base_noise, fs=fs, nperseg = res)

    average = np.mean(Pxx)/10 #Setting the noise to 10dB

    counter = 0
    if steps:
        fig = plt.figure(figsize=(30, 9))
        Pxx_dB = 10 * np.log10(Pxx / average)
        plt.plot(f, Pxx_dB, label = 'Base noise', linewidth=0.5, color = "tab:green")

    for i in range(len(frequency_tab)):
        Q = Q_tab[i]*1e4
        amplitude = amplitude_tab[i]
        f_compute = frequency_tab[i]
        if correction:
            boolean = True
            w0 = frequency_tab[i] * 2 * np.pi
            j = 0
            lr = 1
            while boolean:

                w02 = np.power(w0, 2)

                Q = Q_tab[i]*1e4
                amplitude = amplitude_tab[i]


                b = [T2*Q, 2*T2*Q, T2*Q]
                a = [4*Q + 2*T*w0 + T2*Q*w02, -8*Q + 2*T2*Q*w02, 4*Q - 2*T*w0 + T2*Q*w02]

                noise = np.random.randn(200*fs)

                fsignal = filtfilt(b, a, noise)

                f, Pxx = welch(fsignal, fs=fs, nperseg = res)

                
                true_f = f[np.argmax(Pxx)]


                
                if np.abs(true_f - frequency_tab[i]) < 0.001 or j > 20:
                    boolean = False
                    if j > 20:
                        print("The algorithm did not converge and f =", true_f)
                
                else:
                    f_compute = (f_compute + lr*(frequency_tab[i] - true_f))
                    w0 = f_compute * 2 * np.pi
                    lr *= 0.95
                    j += 1
                
        

        else: 
            w0 = frequency_tab[i] * 2 * np.pi

        w02 = np.power(w0, 2)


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
        signal_tab.append(fsignal)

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

    return signal_tab, base_noise, average

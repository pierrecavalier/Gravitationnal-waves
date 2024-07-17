import numpy as np
import copy
from scipy.signal import find_peaks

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


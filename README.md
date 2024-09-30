# Reducing suspension thermal noise in Gravitational Waves interferometers using a Sample Convolution and Interaction Network (SCINet)

Internship done at Tokyo City University focusing on removing the Suspension Thermal Noise (also know as violin noise) from the gravitationnal waves detector and more specifically the KAGRA detector.

These noises correspond to the oscillations of the suspensions in the detector. They are not constant over time, but are characterized by a peak at a given frequency.

They are located in the blue zones of the following ASD (square root of PSD):

![Thermal Suspension noise](image/violin_kagra.png)

## Methods

We use the [SCINet](https://github.com/cure-lab/SCINet) developped in 2020 to reduce this noise without altering the original signal.

![Scinet](image/scinet.png)

## Results

SCINet reduces thermal suspension noise on a peak, but fails to accurately obtain the initial signal. More results are provided in `result.ipynb` or in the [report](https://github.com/pierrecavalier/Gravitationnal-waves/report/Report_Cavalier_Pierre.pdf).

<p align="center">
    <img src="image/signals.png" alt="Result">
</p>

## How to use it:

- `data_generator.ipynb` is used to generate an artificial signal containing peaks of desired width, amplitude and frequency.
- `kagra.ipynb` generates the peaks of the first harmonics in KAGRA's ASD.
- `add_gw.ipynb` and `process_gwpy` allow to generate a template of gravitationnal wave, add it to a violin peak and process it with SCINet
- `result.ipynb` provides a lot a different results on SCINet processing, with SNR or signal analysis

### Run your own model

Generate your own dataset using `data_generator.ipynb`, you can try several parameters by modifying `scinet.py` to have the best Test loss

Example of use:

` python scinet.py --X path_to_X_dataset --Y path_to_Y_dataset --epochs 200`

There is a folder .example containing three python scripts that allows the user to generate a signal with a suspension thermal noise peak, train a model on it, and then interfere a given timeserie using SCINet

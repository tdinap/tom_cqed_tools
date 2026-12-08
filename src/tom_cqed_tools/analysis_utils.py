# tools for plotting and analyzing cavity resonators
#
# save_plot() records which copy of this file made each figure, in the image
# metadata (not drawn on the plot): a commit if imported from the git checkout,
# otherwise the path it was imported from. See get_code_version().

import copy
import glob
import json
import re
import os

import h5py
import jax.numpy as jnp
import lmfit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add missing imports for constants
import scipy.constants as const
from jax import jacfwd, jacrev
from lmfit import Model
from lmfit.models import LinearModel, LorentzianModel
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.colors import to_rgb

from scipy import optimize
from scipy.constants import e, h, k

from tabulate import tabulate

import ipynbname
import subprocess
import urllib.request
from IPython import get_ipython
from IPython.display import HTML, display
from pathlib import Path

Phi0 = h / (2 * e)
hbar = h / (2 * np.pi)



def signal_plot(freq, log_mag, phase, lin_mag, real, imag):
    fig, ax = plt.subplots(figsize=(6, 6), nrows=2, ncols=2, layout="constrained")

    ax[0][0].plot(freq, log_mag, c="b", label="Mag. (dB)")

    ax[0][0].set_xlabel("Freq. (GHz)")
    ax[0][0].set_ylabel("Mag. (dB)")
    ax[0][0].set_title("Magnitude")
    ax[0][0].tick_params(axis="y", labelcolor="b")

    ax2 = ax[0][0].twinx()
    ax2.plot(freq, lin_mag, c="g", label="Mag. (Lin.)")

    ax2.set_ylabel("Mag. (Lin.)")
    ax2.tick_params(axis="y", labelcolor="g")

    h1, l1 = ax[0][0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[0][0].legend(h1 + h2, l1 + l2)

    ax[0][1].plot(freq, phase)

    ax[0][1].set_xlabel("Freq. (GHz)")
    ax[0][1].set_ylabel("Phase (Degree)")
    ax[0][1].set_title("Phase (Degree)")

    ax[1][0].plot(freq, real, label="I")
    ax[1][0].plot(freq, imag, label="Q")

    ax[1][1].set_aspect("equal", adjustable="box")
    ax[1][0].set_xlabel("Freq. (GHz)")
    ax[1][0].set_ylabel("I and Q")
    ax[1][0].set_title("I and Q")
    ax[1][0].legend()

    ax[1][1].plot(real, imag)
    ax[1][1].scatter(real[0], imag[0], label="Start", c="r")

    ax[1][1].set_xlabel("I")
    ax[1][1].set_ylabel("Q")
    ax[1][1].set_title("I and Q")
    ax[1][1].legend()


def get_lin_correction(x, y, ends_only=True, add_start_offset=True):
    if ends_only:
        p = np.polyfit([x[0], x[-1]], [y[0], y[-1]], 1)[::-1]  # [offset, slope]
        m = p[1]
    else:
        p = np.polyfit(x, y, 1)[::-1]  # [offset, slope]
        m = p[1]
    if add_start_offset:
        b = y[0] - m * x[0]
    else:
        b = p[0]

    y_corrected = y - (m * x + b)
    p = [b, m]
    return y_corrected, p


def get_mag_phase_lin_correction(
    freq, log_mag, phase, ends_only=True, add_start_offset=True, display=True
):

    log_mag_cor, p_mag = get_lin_correction(freq, log_mag, ends_only, add_start_offset)
    phase_cor, p_phase = get_lin_correction(freq, phase, ends_only, add_start_offset)

    if display:
        fig, ax = plt.subplots(figsize=(6, 6), nrows=2, ncols=2, layout="constrained")

        ax1 = ax[0][0]
        ax1.plot(freq, log_mag, label="Mag.")
        ax1.plot(freq, p_mag[0] + p_mag[1] * freq, label="Fit", linestyle="--", c="r")

        ax1.set_xlabel("Freq. (GHz)")
        ax1.set_ylabel("Mag. (dB)")
        ax1.legend()

        ax2 = ax[0][1]
        ax2.plot(freq, log_mag_cor, label="Mag. Corrected")

        ax2.set_xlabel("Freq. (GHz)")
        ax2.set_ylabel("Mag. (dB)")
        ax2.legend()

        ax3 = ax[1][0]
        ax3.plot(freq, phase, label="Phase")
        ax3.plot(freq, p_phase[0] + p_phase[1] * freq, label="Fit", linestyle="--", c="r")

        ax3.set_xlabel("Freq. (GHz)")
        ax3.set_ylabel("Phase (Degree)")
        ax3.legend()

        ax4 = ax[1][1]
        ax4.plot(freq, phase_cor, label="Phase Corrected")

        ax4.set_xlabel("Freq. (GHz)")
        ax4.set_ylabel("Phase (Degree)")
        ax4.legend()

    return log_mag_cor, phase_cor


def get_coupling_mag_fit(freq, real, imag, display=True):
    mag_0 = np.sqrt((real - real[0]) ** 2 + (imag - imag[0]) ** 2)
    d = np.max(mag_0) - np.min(mag_0)
    kappa = 1.0 / (2.0 / d - 1.0)  # kappa is Q_internal/Q_coupling, <1 is undercoupled

    if display:
        fig, ax = plt.subplots(1, 1, figsize=(3, 3), layout="constrained")
    # single Lorentzian: fit = [amp, center, hwhm, offset]
    fit = fitlorsum(freq, mag_0**2 / max(mag_0) ** 2, N=1, showfit=display)
    Qs = fit[1] / fit[2] / 2
    fs = fit[1]
    Qi = (kappa + 1.0) * Qs
    Qc = Qi / kappa

    print("d: %s" % d)
    print("f0: %s" % fs)
    print("Q_i/Q_c: %s" % kappa)
    print("Loaded Q: %s" % Qs)
    print("Internal Q: %s" % Qi)
    print("Coupling Q: %s" % Qc)

    return {"d": d, "kappa": kappa, "Qs": Qs, "Qi": Qi, "Qc": Qc}


def get_coupling(
    freq, log_mag, phase, ends_only=True, add_start_offset=True, freq_fit=None
):

    log_mag_cor = get_lin_correction(freq, log_mag, ends_only, add_start_offset)[0]
    phase_cor = get_lin_correction(freq, phase, ends_only, add_start_offset)[0]
    lin_mag_cor = 10 ** (log_mag_cor / 20)
    real_cor = lin_mag_cor * np.cos(phase_cor * np.pi / 180)
    imag_cor = lin_mag_cor * np.sin(phase_cor * np.pi / 180)

    #

    coupling_mag_fit = get_coupling_mag_fit(freq, real_cor, imag_cor, display=False)
    guess_params = [
        freq[int(len(freq) / 2)],
        coupling_mag_fit["Qc"],
        coupling_mag_fit["Qi"],
        0,
        0,
        0,
    ]
    coupling_complex_fit_pre = fit_resonator_complex(
        freq,
        real_cor + 1j * imag_cor,
        "oneport",
        guess_params=guess_params,
        showstartfit=0,
    )[0]  # data array: [f0, Qc, Qi, phi, scale, phi_global]
    coupling_complex_fit = {
        "f0": coupling_complex_fit_pre[0],
        "Qc": coupling_complex_fit_pre[1],
        "Qi": coupling_complex_fit_pre[2],
        "phi": coupling_complex_fit_pre[3],
        "scale": coupling_complex_fit_pre[4],
        "phi_global": coupling_complex_fit_pre[5],
    }

    return coupling_mag_fit, coupling_complex_fit


### Fit code from Tanay Roy


def S11_mag_1port_func(x, *p):
    """
    Asymmetric S11 magnitude function (reflection from 1 port resonator), in voltage!
    Source: https://aip.scitation.org/doi/pdf/10.1063/5.0016463

    S11_mag = scale * abs(bwc*exp(i*phi) / (i*(f-f0) + bwt/2) - 1)
    bwc = f0/Qc # Coupled/External linear bandwidth
    bwt = fo/Qt = f0*(1/Qi + 1/Qc) # Total/Loaded linear bandwidth
    :param x: Frequency points
    :param p: [f0, Qc, Qi, phi, scale]
               p0, p1, p2, p3,  p4
    :return: scale * abs(1/Qc*exp(i*phi) / (i*(f/f0-1) + 1/Qt/2) - 1)
    """
    return p[4] * np.abs(
        1
        / p[1]
        * np.exp(1j * p[3])
        / (1j * (x / p[0] - 1) + (1 / p[1] + 1 / p[2]) / 2.0)
        - 1
    )


def S11_complex_1port_func(x, p):
    """
    Asymmetric S11 magnitude function (reflection from 1 port resonator), in voltage!
    Source: https://aip.scitation.org/doi/pdf/10.1063/5.0016463
    S11 = scale * exp(i*phi_global) * (bwc*exp(i*phi) / (i*(f-f0) + bwt/2) - 1)
    bwc = f0/Qc # Coupled/External linear bandwidth
    bwt = f0*(1/Qi + 1/Qc) # Total/Loaded linear bandwidth
    :param x: Frequency points
    :param p: [f0, Qc, Qi, phi, scale, phi_global]
               p0, p1, p2, p3,  p4,    p5
    :return: scale * exp(i*phi_golbal) * (1/Qc*exp(i*phi) / (i*(f/f0-1) + 1/Qt/2) - 1)
    """
    return (
        p[4]
        * np.exp(1j * p[5])
        * (
            1
            / p[1]
            * np.exp(1j * p[3])
            / (1j * (x / p[0] - 1) + (1 / p[1] + 1 / p[2]) / 2.0)
            - 1
        )
    )


def S11_complex_1port_func_sum(x, scale, globalphase, p_list):
    """
    Asymmetric S11 magnitude function (reflection from 1 port resonator), in voltage!
    Source: https://aip.scitation.org/doi/pdf/10.1063/5.0016463
    for a single resonator:
        S11 = scale * exp(i*phi_global) * (bwc*exp(i*phi) / (i*(f-f0) + bwt/2) - 1)
        bwc = f0/Qc # Coupled/External linear bandwidth
        bwt = f0*(1/Qi + 1/Qc) # Total/Loaded linear bandwidth
        :param x: Frequency points
        :param p: [f0, Qc, Qi, phi, scale, phi_global]
                p0, p1, p2, p3,  p4,    p5
        :return: scale * exp(i*phi_golbal) * (1/Qc*exp(i*phi) / (i*(f/f0-1) + 1/Qt/2) - 1)

    We sum over multiple resonators
    p_list = [[f0, Qc, Qi, phi], [f0, Qc, Qi, phi], ...]
    """
    sum = 0
    for p in p_list:
        sum += (
            scale
            * np.exp(1j * globalphase)
            * (
                1
                / p[1]
                * np.exp(1j * p[3])
                / (1j * (x / p[0] - 1) + (1 / p[1] + 1 / p[2]) / 2.0)
            )
        )
    sum -= scale * np.exp(1j * globalphase)
    return sum


def S21_mag_hangar_func(x, *p):
    """
    Asymmetric S21 magnitude function (resonator coupled to a transmission line), in voltage!
    Source: https://aip.scitation.org/doi/10.1063/1.4907935
    S21_mag = scale * abs( 1 - bwc*exp(i*phi) / (2*i*(f-f0) + bwt) )
    bwc = f0/Qc # Coupled/External linear bandwidth
    bwt = f0*(1/Qi + 1/Qc) # Total/Loaded linear bandwidth
    :param x: Frequency points
    :param p: [f0, Qc, Qi, phi, scale]
               p0, p1, p2, p3,  p4
    :return: scale * abs(1 - 1/Qc*exp(i*phi) / (2*i*(f/f0-1) + 1/Qt) )
    """
    return p[4] * np.abs(
        1 - 1 / p[1] * np.exp(1j * p[3]) / (2j * (x / p[0] - 1) + (1 / p[1] + 1 / p[2]))
    )


def S21_complex_hangar_func(x, p):
    """
    Asymmetric S21 magnitude function (resonator coupled to a transmission line), in voltage!
    Source: https://aip.scitation.org/doi/10.1063/1.4907935
    bwc = f0/Qc # Coupled/External linear bandwidth
    bwt = f0*(1/Qi + 1/Qc) # Total/Loaded linear bandwidth
    :param x: Frequency points
    :param p: [f0, Qc, Qi, phi, scale, phi_global]
               p0, p1, p2, p3,  p4
    :return: scale * exp(i*phi_global) * (1 - 1/Qc*exp(i*phi) / (2*i*(f/f0-1) + 1/Qt) )
    """
    return (
        p[4]
        * np.exp(1j * p[5])
        * (
            1
            - 1
            / p[1]
            * np.exp(1j * p[3])
            / (2j * (x / p[0] - 1) + (1 / p[1] + 1 / p[2]))
        )
    )


def S21_complex_transmission_curvefit(x, *p):
    """
    S21 complex function for a transmission curve, from Yanhao Wang's internal Yale note"""
    f0, Qt, Ql, Qr, scale, phi_global = p

    numerator = 2 * Qt / np.sqrt(Ql * Qr)
    denominator = 1 - 2j * Qt * (x / f0 - 1)
    s21 = -(numerator / denominator)

    return scale * np.exp(1j * phi_global) * s21


def S21_lorfunc(x, *p):
    """
    Lorentzian with or without offset
    Qt = f0/BW # Total linear bandwidth
    :param p: [f0, Qt, scale, offset] or [f0, Qt, scale]
               p0, p1, p2,    p3          p0, p1, p2
    :param x: Frequency points
    :return: scale/ (1 + (2*Qt*(1-x/f0))**2)
    """
    if len(p) == 4:
        return p[2] / (1 + (2 * p[1] * (1 - x / p[0])) ** 2) + p[3]
    else:
        return p[2] / (1 + (2 * p[1] * (1 - x / p[0])) ** 2)


def s11_mag_func_asymmetric_2(x, *p):  # From slab kfit (not used)
    """
    Asymmetric S11 magnitude function (reflection from 1 port resonator), in voltage!
    :param x: Frequency points
    :param p: [f0, Qc, Qi, df, scale]
    :return: scale*()
    """
    f0, Qc, Qi, df, scale = p
    x_f0 = x - f0
    kr = f0 / Qc
    eps = f0 / (2 * Qi)
    return scale * np.abs(
        (1j * x_f0 + (eps - kr / 2)) / (1j * x_f0 + 1j * df + (eps + kr / 2))
    )


def selectdomain(xdata, ydata, domain):
    ind = np.searchsorted(xdata, domain)
    return xdata[ind[0] : ind[1]], ydata[ind[0] : ind[1]]


def print_fitresult(xdata, ydata, bestfitparams, fitparam_errors, fitparam_names=None):
    """To print the fit result we use the legend feature from pyplot.
    This is nice because it has an algorithm that can determine the
    best place to print the text within the figure. We plot the first
    few datapoints (not visible) and assign labels to those.
    Then we can use the loc = 0 to let pyplot figure out the best location."""
    if fitparam_names is None:
        fitparam_names = ["par%d" % k for k in range(len(bestfitparams))]

    # Remember the limits of the y-axis so that we don't change it
    ylims = plt.ylim()

    for idx_k in range(len(bestfitparams)):
        plt.plot(
            xdata[idx_k],
            ydata[idx_k],
            label=r"%s = %.3e $\pm$ %.1e"
            % (fitparam_names[idx_k], bestfitparams[idx_k], fitparam_errors[idx_k]),
            alpha=0,
        )

    # plt.legend(loc=0, frameon=False, prop={'size': 9}, title="Fit result")
    plt.legend(
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        borderaxespad=0.0,
        frameon=False,
        prop={"size": 9},
        title="Fit result",
    )

    plt.ylim(ylims)


def fit_res(
    xdata,
    ydata,
    mode="oneport",
    fitparams=None,
    domain=None,
    showfit=False,
    showstartfit=False,
    verbose=True,
    **kwarg,
):
    """
    Fit an S11 curve. For mode='oneport' this code uses s11_mag_func_asymmetric. If mode='twoport' the code uses
    s11_mag_twoport. In both cases the fit function can fit asymmetric line shapes, represented by the parameter df.
    NB: fits the voltage signal, not a power (i.e. use this functionto fit |S11| instead of |S11|**2.
    For mode='oneport', Note Qi = f0/(2*eps), Qc = f0/kr.
    :param xdata: Frequency points
    :param ydata: S11 voltage data
    :param fitparams: [f0, kr, eps, df, scale]
    :param domain: Tuple
    :param showfit: True/False
    :param showstartfit: True/False
    :param label: String
    :param verbose: True/False, prints the fitresults
    :return: Fitresult, Fiterror
    """
    if domain is not None:
        fitdatax, fitdatay = selectdomain(xdata, ydata, domain)
    else:
        fitdatax = xdata
        fitdatay = ydata

    if fitparams is None and mode == "oneport":
        f0_guess = fitdatax[np.argmin(fitdatay)]
        Qi_guess = f0_guess / ((fitdatax[-1] - fitdatax[0]) / 5.0)
        Qc_guess = Qi_guess / 2.0
        phi_guess = 0
        scale_guess = np.max(fitdatay)
        fitparams = [f0_guess, Qi_guess, Qc_guess, phi_guess, scale_guess]

    elif fitparams is None and mode == "hangar":
        f0_guess = fitdatax[np.argmin(fitdatay)]
        Qi_guess = f0_guess / ((fitdatax[-1] - fitdatax[0]) / 5.0)
        Qc_guess = Qi_guess / 2.0
        phi_guess = 0
        scale_guess = np.max(fitdatay)
        fitparams = [f0_guess, Qi_guess, Qc_guess, phi_guess, scale_guess]

    elif fitparams is None and mode == "oneport_mag_1":
        f0_guess = fitdatax[np.argmin(fitdatay)]
        Qc_guess = f0_guess / ((fitdatax[-1] - fitdatax[0]) / 5.0)
        Qi_guess = f0_guess / ((fitdatax[-1] - fitdatax[0]) / 5.0)
        df_guess = 0
        scale_guess = np.max(fitdatay)
        fitparams = [f0_guess, Qc_guess, Qi_guess, df_guess, scale_guess]

    if mode == "oneport":
        params, param_errs = fitbetter(
            fitdatax,
            fitdatay,
            S11_mag_1port_func,
            fitparams,
            parambounds=([0, 0, 0, -np.inf, -np.inf], np.inf),
            domain=None,
            showfit=showfit,
            showstartfit=showstartfit,
            **kwarg,
        )
        names = ["f0", "Qc", "Qi", "phi", "scale"]

    elif mode == "hangar":
        params, param_errs = fitbetter(
            fitdatax,
            fitdatay,
            S21_mag_hangar_func,
            fitparams,
            parambounds=([0, 0, 0, -np.inf, -np.inf], np.inf),
            domain=None,
            showfit=showfit,
            showstartfit=showstartfit,
            **kwarg,
        )
        names = ["f0", "Qc", "Qi", "phi", "scale"]

    elif mode == "transmission":
        params, param_errs = fitbetter(
            fitdatax,
            fitdatay,
            S21_lorfunc,
            fitparams,
            parambounds=([0, 0, 0, -np.inf], np.inf),
            domain=None,
            showfit=showfit,
            showstartfit=showstartfit,
            **kwarg,
        )
        names = ["f0", "Qt", "scale", "offset"]

    if verbose:
        print(
            tabulate(
                zip(names, params, param_errs, param_errs / params * 100),
                headers=["Parameter", "Value", "Std", "Std(%)"],
                tablefmt="fancy_grid",
                floatfmt=".3f",
                numalign="center",
                stralign="left",
            )
        )
        print_fitresult(fitdatax, fitdatay, params, param_errs, fitparam_names=names)

    return params, param_errs


def fitbetter(
    xdata,
    ydata,
    fitfunc,
    fitparams,
    parambounds=None,
    domain=None,
    showfit=False,
    showstartfit=False,
    showdata=True,
    mark_data="o",
    mark_fit="r-",
    **kwargs,
):
    """
    Uses curve_fit from scipy.optimize to fit a non-linear least squares function to ydata, xdata
    Note: when applying bounds the fit method used is a different one than with an unconstrained fit. It's good
    practice to not apply bounds to parameters if it's not needed.
    :param xdata: x-axis
    :param ydata: y-axis
    :param fitfunc: One of the fitfunctions below
    :param fitparams: Parameters for the fitfunction
    :param parambounds: Tuple of bounds for each of the parameters: ([par1_min, par2_min, ...], \
                                                                     [par1_max, par2_max, ...])
    :param domain: Domain for the xdata
    :param showfit: Show the fit
    :param showstartfit: Show the curve with initial guesses
    :param showdata: Plot the data.
    :param label: Label for the data
    :param mark_data: Marker format for the data
    :param mark_fit: Marker format for the fit
    :return:
    """
    if domain is not None:
        fitdatax, fitdatay = selectdomain(xdata, ydata, domain)
    else:
        fitdatax = xdata
        fitdatay = ydata

    if parambounds is None:
        parambounds = (-np.inf, +np.inf)

    startparams = fitparams
    bestfitparams, covmatrix = optimize.curve_fit(
        fitfunc, fitdatax, fitdatay, startparams, bounds=parambounds, **kwargs
    )

    try:
        fitparam_errors = np.sqrt(np.diag(covmatrix))
    except Exception as e:  # Fix 1: Catch only standard exceptions
        print(f"Exception: {e}")
        print(covmatrix)
        print(
            "Error encountered in calculating errors on fit parameters. "
            "This may result from a very flat parameter space."
        )
        # Fix 2: Define fitparam_errors so the return statement doesn't crash
        fitparam_errors = np.full_like(bestfitparams, np.nan)

    if showfit:
        if showdata:
            f = plt.figure()
            f.set_figwidth(6)
            f.set_figheight(4)
            plt.plot(fitdatax, fitdatay, mark_data, ms=2, label="data")
        if showstartfit:
            plt.plot(fitdatax, fitfunc(fitdatax, *startparams), label="startfit")
        plt.plot(
            fitdatax,
            fitfunc(fitdatax, *bestfitparams),
            mark_fit,
            label="fit",
            linewidth=2,
            alpha=0.8,
        )

    return bestfitparams, fitparam_errors


def fit_resonator_complex(
    xdata,
    ydata,
    mode="oneport",
    guess_params=None,
    method="BFGS",
    domain=None,
    showdata=True,
    showReIm=True,
    showstartfit=False,
    verbose=True,
    **kwarg,
):
    """
    Author: Tanay Roy, Feb 2023
    mode = 'oneport' is for simple reflection S11
    mode = 'hangar' is for hangar type transmission S21"""

    # Select function
    if mode == "oneport":
        fitfunc = S11_complex_1port_func  # Simple reflection S11
    elif mode == "hangar":
        fitfunc = S21_complex_hangar_func  # Hangar transmission S21

    # Define cost function
    def cost_fun(params):
        comp_arr = fitfunc(xdata, params)
        val = np.sum(abs(ydata - comp_arr))
        # print(val)
        return val

    if domain is not None:
        fitdatax, fitdatay = selectdomain(xdata, ydata, domain)
    else:
        fitdatax = xdata
        fitdatay = ydata

    names = ["f0", "Qc", "Qi", "phi", "scale", "phi_global"]  # Fit parameters

    # Guess parameters
    if guess_params is None and mode == "oneport":
        f0_guess = fitdatax[np.argmin(abs(fitdatay))]
        Qi_guess = f0_guess / ((fitdatax[-1] - fitdatax[0]) / 5.0)
        Qc_guess = Qi_guess / 2.0
        phi_guess = 0
        scale_guess = np.max(abs(fitdatay))
        phi_golbal_guess = 0
        guess_params = [
            f0_guess,
            Qi_guess,
            Qc_guess,
            phi_guess,
            scale_guess,
            phi_golbal_guess,
        ]

    if guess_params is None and mode == "hangar":
        f0_guess = fitdatax[np.argmin(abs(fitdatay))]
        Qi_guess = f0_guess / ((fitdatax[-1] - fitdatax[0]) / 5.0)
        Qc_guess = Qi_guess / 2.0
        phi_guess = 0
        scale_guess = np.max(abs(fitdatay))
        phi_golbal_guess = 0
        guess_params = [
            f0_guess,
            Qi_guess,
            Qc_guess,
            phi_guess,
            scale_guess,
            phi_golbal_guess,
        ]

    # Run minimizer
    optvals = optimize.minimize(cost_fun, guess_params, method=method)
    # Only 'BFGS' provides hess_inv used to calculate erro bar
    # methods = ‘Nelder-Mead’ ‘Powell’ ‘CG’ ‘BFGS’ ‘Newton-CG’ ‘L-BFGS-B’ ‘TNC’ ‘COBYLA’
    #           ‘SLSQP’ ‘dogleg’ ‘trust-ncg’
    print("Convergence: ", optvals.success)

    # Get error bar
    params, param_errs = optvals.x, np.sqrt(np.diag(optvals.hess_inv))

    if verbose:
        print(
            tabulate(
                zip(names, params, param_errs, param_errs / params * 100),
                headers=["Parameter", "Value", "Std", "Std(%)"],
                tablefmt="fancy_grid",
                floatfmt=".2f",
                numalign="center",
                stralign="left",
            )
        )

    # Plot data and fit
    if showdata:
        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        ax[0].plot(fitdatax, abs(fitdatay), "o", ms=2, label="data")
        ax[1].plot(np.real(fitdatay), np.imag(fitdatay), "o", ms=2, label="data")
    if showstartfit:
        data = fitfunc(fitdatax, guess_params)
        ax[0].plot(fitdatax, abs(data), label="startfit")
        ax[1].plot(np.real(data), np.imag(data), label="startfit")
    data = fitfunc(fitdatax, params)
    ax[0].plot(fitdatax, abs(data), "r-", label="fit", lw=2, alpha=0.8)
    ax[0].set_xlabel("Freq.")
    ax[0].set_ylabel("Abs")
    ax[1].plot(np.real(data), np.imag(data), "r-", label="fit", lw=2, alpha=0.8)
    ax[1].set_xlabel("Re")
    ax[1].set_ylabel("Im")
    fig.suptitle("Mode Freq: " + str("{:.6e}".format(params[0])))
    plt.tight_layout()

    print_fitresult(
        np.real(data), np.imag(data), params[0:3], param_errs, fitparam_names=names
    )

    if showReIm:
        fig, ax = plt.subplots(1, 3, figsize=(9, 3))
        ax[0].plot(fitdatax, np.real(fitdatay), "o", ms=2, label="data")
        ax[1].plot(fitdatax, np.imag(fitdatay), "o", ms=2, label="data")
        ax[2].plot(fitdatax, np.angle(fitdatay) * 180 / np.pi, "o", ms=2, label="data")
    if showstartfit:
        data = fitfunc(fitdatax, guess_params)
        ax[0].plot(fitdatax, np.real(data), label="startfit")
        ax[1].plot(fitdatax, np.imag(data), label="startfit")
        ax[2].plot(fitdatax, np.angle(data) * 180 / np.pi, label="startfit")
    data = fitfunc(fitdatax, params)
    ax[0].plot(fitdatax, np.real(data), "r-", label="fit", lw=2, alpha=0.8)
    ax[0].set_xlabel("Freq.")
    ax[0].set_title("Re")
    ax[1].plot(fitdatax, np.imag(data), "r-", label="fit", lw=2, alpha=0.8)
    ax[1].set_xlabel("Freq.")
    ax[1].set_title("Im")
    ax[2].plot(
        fitdatax, np.angle(data) * 180 / np.pi, "r-", label="fit", lw=2, alpha=0.8
    )
    ax[2].set_xlabel("Freq.")
    ax[2].set_title("Phase (deg)")
    fig.suptitle("Mode Freq: " + str("{:.6e}".format(params[0])))

    plt.tight_layout()

    return params, param_errs


def nbar_from_power(P, nu_c, nu_d, Qc, Q_in):
    nu_d = nu_d * 1e9
    nu_c = nu_c * 1e9
    w_c = 2 * np.pi * nu_c
    w_d = 2 * np.pi * nu_d
    Q_tot = 1 / (1 / Qc + 1 / Q_in)
    kappa_in = w_c / Qc
    kappa = w_c / Q_tot
    photon_flux = P / (const.h * nu_d)
    n = (
        kappa_in / (kappa**2 / 4 + (w_d - w_c) ** 2) * (photon_flux)
    )  # RWA has been used
    return n


def T1(freq, Qi):
    return Qi / (2 * np.pi * freq)


def nbar_S11(P, Qi, Qc, nu):
    Qt = 1 / (1 / Qi + 1 / Qc)
    nbar = (4 * Qt**2) / Qc * P / (h * nu**2)
    return nbar


def nbar_hangar(Qi, Qc, power, f0):
    power = 10 ** (power / 10) * 1e-3  # convert power from dbm to watts
    Ql = 1 / (1 / Qi + 1 / Qc)
    omega = 2 * np.pi * f0
    nbar = 2 * Ql**2 * power / (omega**2 * hbar * Qc)
    return nbar


def nbar_S21(Qt, Qd, power, f0):
    power = 10 ** (power / 10) * 1e-3  # convert power from dbm to watts
    omega = 2 * np.pi * f0
    nbar = 4 * Qt**2 * power / (omega**2 * hbar * Qd)
    return nbar


def lw_tot(complex_fit):
    Q_tot = 1 / (1 / complex_fit["Qc"] + 1 / complex_fit["Qi"])
    return complex_fit["f0"] * 1e9 / Q_tot


def linewidth_total_est(f, Qc, Qi):
    Qtot = 1 / (1 / Qc + 1 / Qi)
    return f / Qtot


def resolution(span, swp_pts):
    return span / swp_pts


def chi_from_g(g, Ec, nuq, nur):
    delta = nuq - nur
    alpha = -Ec
    return 2 * alpha * g**2 / delta / (delta + alpha)


def g_from_chi(chi, Ec, nuq, nur):
    delta = nuq - nur
    alpha = -Ec
    return np.sqrt(chi * delta * (delta + alpha) / (2 * alpha))


def purcell_T1(g, fr, fq, qr):
    kappa_r = 2 * np.pi * fr / qr
    kappa_q = (g**2 / (fr - fq) ** 2) * kappa_r
    return 1 / kappa_q


def purcell_Qi(g, fr, fq, qr):
    """
    Calculate the Purcell limited internal quality factor Qi for a qubit coupled to a resonator.

    Parameters:
    g (float): Coupling strength between the qubit and the resonator.
    fr (float): Resonator frequency in Hz.
    fq (float): Qubit frequency in Hz.
    qr (float): Resonator quality factor.

    Returns:
    float: Purcell limited internal quality factor Qi.
    """
    kappa_r = 2 * np.pi * fr / qr
    kappa_q = (g**2 / (fr - fq) ** 2) * kappa_r
    return fr / kappa_q


def Ej_from_Lj(Lj):
    return (Phi0 / (2 * np.pi)) ** 2 / Lj


def add_complex_fit(fitdict, modenum, phase_fit):
    """
    Add a complex fit result to the all_complex_fit dictionary.

    Parameters:
    modenum (int): The mode number to be used as a key.
    phase_fit (dict): A dictionary containing the fit results with keys 'f0', 'Qc', 'Qi', 'phi', 'scale', and 'phi_global'.

    Returns:
    None
    """
    fitdict["mode" + str(modenum)] = {
        "f0": phase_fit["f0"],
        "Qc": phase_fit["Qc"],
        "Qi": phase_fit["Qi"],
        "phi": phase_fit["phi"],
        "scale": phase_fit["scale"],
        "phi_global": phase_fit["phi_global"],
    }
    print("Added complex fit for mode ", modenum, " to the dictionary ", fitdict)


# <KeysViewHDF5 ['avgs', 'avgs_state', 'elec_delay', 'freq', 'ifbw', 'mags', 'phase_offset', 'phases', 'read_freq', 'read_power', 'span', 'sweep_pts']>


def get_MM_pnax_config(mode, freq, file):
    # for putting into a measurement loop: have a dictionary of each mode's freq and pnax config values
    pnax_config = {
        "mode": mode,
        "fitfreq": freq,
        "config": {
            "avgs": file["avgs"][0],
            "avgs_state": file["avgs_state"][0],
            "elec_delay": file["elec_delay"][0],
            # "freq": file["freq"][0], # removed because the np array does not save to json
            "ifbw": file["ifbw"][0],
            "read_freq": file["read_freq"][0],
            "read_power": file["read_power"][0],
            "span": file["span"][0],
            "sweep_pts": file["sweep_pts"][0],
            "current": file["current"][0] if "current" in file else None,
        },
    }
    print("PNAX config for mode {}: {}".format(mode, pnax_config))
    return pnax_config


# fitting multiple lorentzians
def lorfuncsum(p, x, N=2):
    """p[0]+p[1]/(1+(x-p[2])**2/p[3]**2)"""
    y = 0
    for ii in range(N):
        y += p[3 * ii] / (1 + (x - p[3 * ii + 1]) ** 2 / p[3 * ii + 2] ** 2)

    y += p[3 * N]

    return y


def fitlorsum(
    xdata,
    ydata,
    N=1,
    fitparams=None,
    domain=None,
    showfit=False,
    showstartfit=False,
    label="",
    debug=False,
):
    """fit lorentzian sum:
    returns [amp1, center1, hwhm1, ..., offset]"""
    if domain is not None:
        fitdatax, fitdatay = selectdomain(xdata, ydata, domain)
    else:
        fitdatax = xdata
        fitdatay = ydata

    if fitparams is None:
        fitparams = np.zeros(3 * N + 1)
        # Correct mapping for lorfuncsum: [amp, center, hwhm, ..., offset]
        fitparams[0] = max(fitdatay) - min(fitdatay)  # Peak 1 Amp
        fitparams[1] = fitdatax[np.argmax(fitdatay)]  # Peak 1 Center
        fitparams[2] = (max(fitdatax) - min(fitdatax)) / 10.0  # Peak 1 HWHM
        fitparams[3 * N] = (fitdatay[0] + fitdatay[-1]) / 2.0  # Offset at end

    if debug:
        print(fitparams)

    # least-squares fit (same as slab's dsfit.fitgeneral, which this replaced)
    order = np.argsort(fitdatax)
    fitdatax = np.asarray(fitdatax)[order]
    fitdatay = np.asarray(fitdatay)[order]
    errfunc = lambda p, x, y: lorfuncsum(p, x, N=N) - y
    p1, _ = optimize.leastsq(errfunc, fitparams, args=(fitdatax, fitdatay))
    if showfit:
        plt.plot(fitdatax, fitdatay, "bo", label=label + " data")
        if showstartfit:
            plt.plot(fitdatax, lorfuncsum(fitparams, fitdatax, N=N), label=label + " startfit")
        plt.plot(fitdatax, lorfuncsum(p1, fitdatax, N=N), "r-", label=label + " fit")
        if label != "":
            plt.legend()
    # Correctly abs the first peak's HWHM (index 2)
    p1[2] = abs(p1[2])
    return p1


# for this notebook
def boltz_P(n, f_q, T):
    np.exp(-h * n * f_q / k / T)
    return np.exp(-h * n * f_q / k / T)


def boltz_T(n, f_q, P):
    T = -h * n * f_q / (k * np.log(P))
    return T


def lorentzian(x, amplitude, center, hwhm, offset):
    return amplitude / (1 + (x - center) ** 2 / hwhm**2) + offset


def lorentzian_sum(x, *params):
    # this version is for a shared offset
    # params = [amp1, center1, hwhm1, ..., ampN, centerN, hwhmN, offset]
    n_peaks = (len(params) - 1) // 3
    offset = params[-1]
    y = np.zeros_like(x)
    for i in range(n_peaks):
        amp = params[3 * i]
        center = params[3 * i + 1]
        hwhm = params[3 * i + 2]
        y += amp / (1 + (x - center) ** 2 / hwhm**2)
    return y + offset


# .eig file parser for Ansys data exported via the "Results > Eigenmode Data" window
def parse_ansys_eig(file_path):
    """
    Parse an ANSYS exported .eig file.

    Returns:
        metadata (dict): Design and solution info.
        variations (dict): The swept variables from the Variation line.
        df (pd.DataFrame): The eigenmode data.
    """
    metadata = {}
    variations = {}
    data = []

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith("#"):
                if "Design:" in line:
                    metadata["Design"] = line.split("Design:", 1)[1].strip()
                elif "Solution:" in line:
                    metadata["Solution"] = line.split("Solution:", 1)[1].strip()
                elif "Variation:" in line:
                    var_str = line.split("Variation:", 1)[1].strip().strip('"')
                    matches = re.findall(r"(\w+)='([^']*)'", var_str)
                    variations = {k: v for k, v in matches}
            else:
                data.append(line.split())

    df = pd.DataFrame(data)

    if not df.empty:
        # Complex Frequency Format: Mode | Real | Sign | Imag | 'j' | Q
        if df.shape[1] == 6:
            df.columns = [
                "Mode",
                "Frequency_Re_GHz",
                "Sign",
                "Frequency_Im_GHz",
                "j",
                "Q",
            ]
            df = df.astype(
                {
                    "Mode": int,
                    "Frequency_Re_GHz": float,
                    "Frequency_Im_GHz": float,
                    "Q": float,
                }
            )

            # Apply negative sign to imaginary part where applicable
            df.loc[df["Sign"] == "-", "Frequency_Im_GHz"] *= -1

            # Drop the strings
            df = df.drop(columns=["Sign", "j"])

        # Real Frequency Format: Mode | Real | Q
        elif df.shape[1] == 3:
            df.columns = ["Mode", "Frequency_GHz", "Q"]
            df = df.astype(float)
            df["Mode"] = df["Mode"].astype(int)

    return metadata, variations, df


# Tom's plotting code refactor


def flux_from_current(current, flux_period, current_offset):
    """Convert current to flux in units of flux quantum."""
    return (current - current_offset) / flux_period


def current_from_flux(flux, flux_period, current_offset):
    """Convert flux in units of flux quantum to current."""
    return flux * flux_period + current_offset


def sideband_to_buffer_freq(sideband_freq, ge_freq, ef_freq):
    return ge_freq + ef_freq - sideband_freq


def bs_decay_func(t, A, k1, k2, gbs, B):
    return (A / 2) * np.exp(-t * k1) * (1 + np.exp(-t * k2) * np.cos(2 * gbs * t)) + B


def bs_decay_func_with_phase(t, A, k1, k2, gbs, B, phase):
    return (A / 2) * np.exp(-t * k1) * (
        1 + np.exp(-t * k2) * np.cos(2 * gbs * t + phase)
    ) + B


def bs_decay_heating_func(t, A, k1, k2, k_heat, heat_pop, gbs, B):
    return (
        (A / 2)
        * np.exp(-t * k1)
        * (
            1
            + np.exp(-t * k2) * np.cos(2 * gbs * t)
            - heat_pop * (1 - np.exp(-t * k_heat))
        )
        + A / 2 * heat_pop * (1 - np.exp(-t * k_heat))
        + B
    )


def dbm_to_watts(dbm):
    return 10 ** ((dbm - 30) / 10)


def dbm_to_volts(dbm, Z=50):
    """Convert power in dBm to voltage in volts."""
    watts = 10 ** ((dbm - 30) / 10)
    volts = np.sqrt(watts * Z)
    return volts


def watts_to_dbm(watts):
    return 10 * np.log10(watts) + 30

def iq_rotate(avgi, avgq):
    model = LinearModel()
    params = model.guess(avgq, x=avgi)
    result = model.fit(avgq, params, x=avgi)
    theta = -np.arctan2(result.params["slope"].value, 1)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    return R @ np.array([avgi, avgq])

def rotatedIQ(freqs,I,Q):
    phase = np.arctan2(Q,I)
    unwrapped_phase = np.unwrap(phase)
    p = np.polyfit(freqs, unwrapped_phase, 1)[::-1]  # [offset, slope]
    phi = p[0] + p[1]*freqs

    I_rot = I*np.cos(phi) + Q*np.sin(phi)
    Q_rot = -I*np.sin(phi) + Q*np.cos(phi)

    return I_rot, Q_rot


class LabData:
    """
    Generalized HDF5 data loader.
    Parses JSON configs and exposes data arrays directly as attributes.
    """

    def __init__(self, data_path, filenum=None, suffix="", filename=None):
        # 1. Path resolution: Allows an exact filename, or auto-builds the 5-digit schema
        if filename is None:
            filename = (
                f"{str(filenum).zfill(5)}_{suffix}.h5"
                if suffix
                else f"{str(filenum).zfill(5)}.h5"
            )

        self.filepath = os.path.join(data_path, filename)
        # print(self.filepath)
        with h5py.File(self.filepath, "r") as f:
            # 2. Extract Config
            self.config = json.loads(f.attrs["config"]) if "config" in f.attrs else {}

            # 3. Extract all data arrays dynamically
            self.data_dict = {
                k: f[k][()] for k in f.keys() if isinstance(f[k], h5py.Dataset)
            }

        # 4. Shortcuts: Flattens the nested config architecture
        self.exp = self.config.get("exp_cfg", {})
        self.q0 = self.config.get("qubit_parameters", {}).get("q0", {})

        # 5. Magic Trick: Bind arrays directly to the object for IDE auto-complete
        for key, val in self.data_dict.items():
            setattr(self, key, val)

    """
    usage:

    # Load the file
    alice_or_bob = 'alice'
    mode = 1
    data = LabData(data_path, filenum=62, suffix=f"bs_{alice_or_bob[0]}{mode}_rabi")

    # --- NO DICTIONARY INDEXING REQUIRED FOR ARRAYS ---
    time = data.xpts * 1e6   # Instantly access xpts
    y = data.P_e             # Instantly access P_e
    # If your file has I and Q arrays, data.I and data.Q will also just work.

    # --- CLEAN METADATA ACCESS ---
    # Use .exp and .q0 to avoid writing cfg['qubit_parameters']['q0']...
    current = data.exp.get("flux_current", 0)
    bs_freq = data.q0[f'bs_{alice_or_bob}_freqs'][mode] / 1e9

    # Handling annoying fallback variables takes two lines
    amp = data.exp.get('bs_amplitude')
    if amp in (None, 'None'):
        amp = data.q0[f'bs_{alice_or_bob}_amps'][mode]
    """


# BS Spectroscopy plotter


# =============================================================================
# FIT WRAPPERS
# =============================================================================
def fit_lorentzian_spectroscopy(x, y, custom_settings=None):
    """
    Fits a Lorentzian peak/dip with a linear baseline for continuous-wave,
    Gaussian, or long-pulse qubit/cavity spectroscopy.

    Parameters
    ----------
    x : array-like
        Frequency array (e.g. in GHz).
    y : array-like
        Signal / response array (e.g. Pe population or transmission/reflection).
    custom_settings : dict, optional
        Dictionary mapping parameter names ('center', 'sigma', 'amplitude', 'slope', 'intercept')
        to dict of lmfit Parameter settings (e.g. {'center': {'min': 5.0, 'max': 6.0}}).

    Returns
    -------
    lmfit.model.ModelResult
        Fit result containing parameters including 'center', 'sigma', 'fwhm', 'amplitude', 'height'.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    lor_model = LorentzianModel()
    lin_model = LinearModel()
    model = lor_model + lin_model

    med = np.median(y)
    peak_prom = np.max(y) - med
    dip_prom = med - np.min(y)

    lin_params = lin_model.guess(y, x)

    # Automatic peak vs dip detection
    if peak_prom >= dip_prom:
        center_guess = x[np.argmax(y)]
        height_guess = np.max(y) - med
    else:
        center_guess = x[np.argmin(y)]
        height_guess = np.min(y) - med

    sigma_guess = (x.max() - x.min()) / 10.0 if len(x) > 1 else 1.0
    amplitude_guess = height_guess * np.pi * sigma_guess

    lor_params = lor_model.make_params(
        center=center_guess,
        sigma=sigma_guess,
        amplitude=amplitude_guess,
    )
    lor_params["center"].set(min=x.min(), max=x.max())
    lor_params["sigma"].set(min=0.0)

    params = model.make_params()
    params.add_many(*lor_params.values(), *lin_params.values())

    if custom_settings:
        for param_name, settings in custom_settings.items():
            if param_name in params:
                params[param_name].set(**settings)
            else:
                params.add(param_name, **settings)

    return model.fit(y, params, x=x)


def _bs_rabi_freq(nu, nu_bs, gbs, tau):
    Delta = 2.0 * np.pi * (nu - nu_bs)
    gbs *= 2.0 * np.pi
    Omega = np.sqrt(4.0 * gbs**2 + Delta**2)
    return (4.0 * gbs**2 / Omega**2) * np.sin(0.5 * Omega * tau) ** 2


def bs_rabi_freq(x, nu_bs, gbs, tau, a):
    return a * _bs_rabi_freq(x, nu_bs, gbs, tau)


def fit_flattop_spectroscopy(x, y, pulse_length, custom_settings=None):
    """
    Fits a coherent Rabi sinc-squared line shape with a linear baseline
    for square / flat-top spectroscopy pulses.

    Parameters
    ----------
    x : array-like
        Frequency array (e.g. in GHz).
    y : array-like
        Signal / response array (e.g. Pe population or transmission/reflection).
    pulse_length : float
        Effective duration of the flat-top pulse (tau), in units consistent with x
        (e.g., if x is in GHz, tau is in ns or 1/x units).
    custom_settings : dict, optional
        Dictionary mapping parameter names to lmfit Parameter settings.

    Returns
    -------
    lmfit.model.ModelResult
        Fit result containing parameters:
        - 'nu_bs': center frequency
        - 'gbs': Rabi coupling rate
        - 'rabi_rate': 2 * gbs
        - 't_pi': calibrated pi-pulse duration (0.25 / gbs)
        - 'fwhm': estimated full-width at half-maximum (0.8858 / tau)
        - 'width' / 'null_width': null-to-null bandwidth (2 * sqrt((1/tau)^2 - 4*gbs^2))
    """
    x, y = np.asarray(x, float), np.asarray(y, float)

    lin_model = LinearModel()
    lin_params = lin_model.guess(y, x)

    bs_model = Model(bs_rabi_freq)
    med = np.median(y)
    peak_prom = np.max(y) - med
    dip_prom = med - np.min(y)

    if peak_prom >= dip_prom:
        # Peak (e.g. Pe population)
        baseline = np.percentile(y, 10)
        nu_bs_guess = x[np.argmax(y)]
        a_guess = np.max(y) - baseline
    else:
        # Dip (e.g. reflection / transmission)
        baseline = np.percentile(y, 90)
        nu_bs_guess = x[np.argmin(y)]
        a_guess = np.min(y) - baseline

    tau = pulse_length
    bs_params = bs_model.make_params(
        nu_bs=nu_bs_guess,
        gbs=1.0 / (4.0 * tau),
        tau=tau,
        a=a_guess,
    )
    bs_params["nu_bs"].set(min=x.min(), max=x.max())
    bs_params["gbs"].set(min=0.0)
    bs_params["tau"].set(vary=False)

    # Derived parameters for convenience
    bs_params.add("t_pi", expr="0.25 / max(gbs, 1e-12)")
    bs_params.add("rabi_rate", expr="2.0 * gbs")
    bs_params.add("fwhm", expr="0.8858 / tau")
    bs_params.add("width", expr="2.0 * sqrt(max(0.0, (1.0/tau)**2 - 4.0*gbs**2))")
    bs_params.add("null_width", expr="2.0 * sqrt(max(0.0, (1.0/tau)**2 - 4.0*gbs**2))")

    model = bs_model + lin_model
    params = model.make_params()
    params.add_many(*bs_params.values(), *lin_params.values())

    if custom_settings:
        for param_name, settings in custom_settings.items():
            if param_name in params:
                params[param_name].set(**settings)
            else:
                params.add(param_name, **settings)

    return model.fit(y, params, x=x)


def fit_spectroscopy(x, y, pulse_length=None, mode="auto", custom_settings=None):
    """
    General entry point for fitting spectroscopy data.

    Dispatches to:
      - `fit_flattop_spectroscopy`: when mode='flattop' or pulse_length is provided.
      - `fit_lorentzian_spectroscopy`: when mode='lorentzian' or (mode='auto' and pulse_length is None).

    Parameters
    ----------
    x : array-like
        Frequency array.
    y : array-like
        Signal / response array.
    pulse_length : float, optional
        Pulse duration for square/flat-top pulses. If provided, flattop model is used.
    mode : {'auto', 'lorentzian', 'flattop'}, default 'auto'
        Explicit model selection.
    custom_settings : dict, optional
        Overrides for lmfit parameters.

    Returns
    -------
    lmfit.model.ModelResult
    """
    mode_clean = mode.lower() if isinstance(mode, str) else "auto"
    if mode_clean == "flattop" or (mode_clean == "auto" and pulse_length is not None):
        if pulse_length is None:
            raise ValueError(
                "pulse_length must be specified when using flattop spectroscopy fit. "
                "If you intended a standard Lorentzian fit for Gaussian/CW pulses, "
                "set mode='lorentzian' or call fit_lorentzian_spectroscopy(x, y)."
            )
        return fit_flattop_spectroscopy(x, y, pulse_length=pulse_length, custom_settings=custom_settings)
    elif mode_clean in ("lorentzian", "auto"):
        return fit_lorentzian_spectroscopy(x, y, custom_settings=custom_settings)
    else:
        raise ValueError(
            f"Unrecognized spectroscopy mode: '{mode}'. "
            "Supported modes are 'lorentzian' (for Gaussian/CW pulses) and 'flattop' (for square/flattop pulses)."
        )


# Backward-compatibility alias
fit_spectroscopy_old = fit_lorentzian_spectroscopy


# =============================================================================
# ORCHESTRATOR
# =============================================================================
def expand_suffix(suffix, mode=None, alice_or_bob=None, filenum=None):
    """
    Turn a suffix into the filename suffix for one panel.

    "bs_a3_rabi"                    -> used as-is
    "bs_{a_or_b}{mode}_rabi"        -> "bs_a3_rabi"   (mode=3, alice_or_bob="alice")
    None                            -> ""

    Fields: {mode} {filenum} {a_or_b} {alice_or_bob}. Same in every analyze_*.
    Check what a suffix will produce without running an analysis:
        expand_suffix("bs_{a_or_b}{mode}_rabi", mode=3, alice_or_bob="alice")
    """
    if suffix is None:
        return ""
    if not isinstance(suffix, str):
        return suffix
    if "{" not in suffix:
        return suffix
    fields = {
        "mode": mode,
        "alice_or_bob": alice_or_bob or "",
        "a_or_b": (alice_or_bob[0] if alice_or_bob else ""),
        # int when it looks like one, so "{filenum:05d}" works on "42" as well as 42
        "filenum": int(filenum) if str(filenum).lstrip("-").isdigit() else filenum,
    }
    try:
        return suffix.format(**fields)
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(
            f"suffix template {suffix!r} could not be filled in: {e}. "
            f"Supported fields: {', '.join('{' + k + '}' for k in fields)} "
            f"(here mode={mode!r}, filenum={filenum!r}, alice_or_bob={alice_or_bob!r}). "
            f"If you meant a literal brace, double it: '{{{{' and '}}}}'."
        ) from None


def analyze_flattop_spectroscopy(
    *,
    filenums,
    modes,
    data_path,
    alice_or_bob,
    suffix=None,
    global_overrides=None,
    fit_overrides=None,
    plotfits=True,
    plotfills=True,
    show_info=True,
    pulse="bs",
    fig=None,
    ax=None,
    title=None,
):
    if fit_overrides is None:
        fit_overrides = {}

    tasks = list(zip(filenums, modes))
    n_files = len(tasks)
    ncols = int(np.ceil(np.sqrt(n_files)))
    nrows = int(np.ceil(n_files / ncols)) if ncols > 0 else 1
    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n_files // 5 + 1)

    results = []
    last_current = 0

    for ii, (filenum, mode) in enumerate(tasks):
        ax, c = axs[ii], colors[ii]
        current_suffix = f"bs_{alice_or_bob[0]}{mode}_spectroscopy" if suffix is None else expand_suffix(suffix, mode, alice_or_bob, filenum)

        try:
            data = LabData(data_path, filenum=filenum, suffix=current_suffix)
        except FileNotFoundError:
            ax.text(
                0.5,
                0.5,
                f"Not Found:\n{str(filenum).zfill(5)}_{current_suffix}.h5",
                ha="center",
                va="center",
                fontsize="small",
            )
            ax.axis("off")
            continue

        freq = data.xpts / 1e9
        y = data.P_e

        current = data.exp.get("flux_current", 0)
        last_current = current
        average_exponent = data.exp.get("average_exponent", 0)

        bs_ramp_len = data.q0[f"{pulse}_{alice_or_bob}_ramp_lens"][mode] * 1e6
        bs_len_raw = data.exp.get(f"{pulse}_length")

        if bs_len_raw in (None, "None"):
            bs_flat_len = data.q0[f"{pulse}_{alice_or_bob}_flat_lens"][mode] * 1e6
        else:
            bs_flat_len = bs_len_raw * 1e6 - 2 * bs_ramp_len

        if pulse == "bs":
            bs_range = data.q0[f"bs_{alice_or_bob}_dBm_ranges"][mode]
        else:
            bs_range = data.q0[f"sb_{alice_or_bob}_dBm_range"]
        bs_amp = data.exp.get(f"{pulse}_amplitude")
        if bs_amp in (None, "None"):
            bs_amp = data.q0[f"{pulse}_{alice_or_bob}_amps"][mode]

        current_settings = copy.deepcopy(global_overrides) if global_overrides else {}
        specific_overrides = fit_overrides.get((filenum, mode), {})

        for param_name, settings in specific_overrides.items():
            if param_name in current_settings:
                current_settings[param_name].update(settings)
            else:
                current_settings[param_name] = settings

        pulse_length = bs_flat_len + 2 * bs_ramp_len
        pulse_length *= 1e3
        result = fit_flattop_spectroscopy(freq, y, pulse_length, custom_settings=current_settings)

        bs_freq = result.params["nu_bs"].value
        bs_freq_err = result.params["nu_bs"].stderr or 0.0
        bs_width = result.params["width"].value
        gbs = result.params["gbs"].value * 2 * np.pi
        tbs = 0.5 * np.pi / gbs * 1e-3

        # 1. Calculate flux here so it can be added to the dataframe
        flux = flux_from_current(current, 73.1561e-3, -2.7060e-3)

        results.append(
            {
                "filenum": filenum,
                "mode": mode,
                "current": current,
                "flux": flux,  # Added to output dataframe
                "bs_freq": bs_freq,
                "bs_freq_err": bs_freq_err,
                "width": bs_width,
                "tbs": tbs,
                "bs_amp": bs_amp,
                "bs_flat_len": bs_flat_len,
                "fit_result": result,
                "x_raw": freq,
                "y_raw": y,
            }
        )

        # --- Plotting ---
        fcolor = to_rgba(c, alpha=0.25)
        ax.plot(
            freq,
            y,
            marker="o",
            linestyle="",
            color=c,
            markerfacecolor=fcolor,
            markeredgecolor=c,
            ms=8,
            label="Data",
        )

        freq_fine = np.linspace(freq.min(), freq.max(), 1000)
        fit_fine = result.eval(x=freq_fine)

        # Prediction Band (Confidence + Residual Noise)
        try:
            model_error = result.eval_uncertainty(x=freq_fine, sigma=1)
            residual_noise = np.std(result.residual)
            prediction_error = np.sqrt(model_error**2 + residual_noise**2)
            if plotfills:
                ax.fill_between(
                    freq_fine,
                    fit_fine - prediction_error,
                    fit_fine + prediction_error,
                    color=c,
                    alpha=0.15,
                    edgecolor="none",
                    label="Prediction Band",
                )
        except Exception:
            pass

        if plotfits:
            ax.plot(freq_fine, fit_fine, c=c, linestyle="-", label="Fit")
            ax.axvline(bs_freq, linestyle="--", color=c, label="Center Freq")

        # Center Frequency Highlights
        if bs_freq_err > 0 and plotfills:
            ax.axvspan(
                bs_freq - bs_freq_err,
                bs_freq + bs_freq_err,
                color=c,
                alpha=0.35,
                zorder=1,
            )

        # Text Block
        if show_info:
            info_text = (
                f"range = {bs_range} dBm\n"
                f"amp = {bs_amp:.4f}\n"
                rf"$t_{{BSflat}}$ = {bs_flat_len:.3f} $\mu$s" + "\n"
                rf"$t_{{BSramp}}$ = {bs_ramp_len:.3f} $\mu$s" + "\n"
                rf"$\nu_{{bs}} = {format_err(bs_freq, bs_freq_err)}$ GHz" + "\n"
                rf"n_avgs = $2^{{{average_exponent}}}$" + "\n"
                rf"Flux = {flux:.3f} $\Phi_0$"
            )

            props = dict(boxstyle="round", facecolor="white", alpha=0, edgecolor="none")
            ax.text(
                0.05,
                0.05,
                info_text,
                transform=ax.transAxes,
                fontsize="x-small",
                verticalalignment="bottom",
                bbox=props,
            )

        ax.set(xlabel="Frequency (GHz)", ylabel="$P_e$")
        ax.tick_params(axis="x", rotation=30)

        axtitle = (
            f"{alice_or_bob.capitalize()}-Storage {mode}"
            if mode != 0
            else f"{alice_or_bob.capitalize()}-SNAIL"
        )
        ax.set_title(f"{axtitle}, file {filenum}", fontsize="small")

    # Delete unused axes
    for idx in range(len(tasks), len(axs)):
        axs[idx].set_visible(False)

    if title is None:
        title = rf"Beamsplitter spectroscopy {alice_or_bob.capitalize()}. Current={last_current * 1e3:.3f} mA"
    fig.suptitle(title, y=1.02)
    plt.tight_layout()

    return pd.DataFrame(results), fig


# BS Rabi plotter
def _bs_fidelity(x):
    k1, k2, gbs = x
    tbs = 0.5 * jnp.pi / gbs
    return 0.5 * (jnp.exp(-k1 * tbs) + jnp.exp(-(k1 + k2) * tbs))


def _bs_fidelity_heated(x):
    k1, k2, k_heat, heat_pop, gbs = x
    tbs = 0.5 * jnp.pi / gbs
    return (1 / 2) * jnp.exp(-tbs * k1) * (
        1 + jnp.exp(-tbs * k2) - heat_pop * (1 - jnp.exp(-tbs * k_heat))
    ) + 1 / 2 * heat_pop * (1 - jnp.exp(-tbs * k_heat))


def format_err(val, err):
    """
    Rounds error to 2 sig figs, matches the value precision, and returns a LaTeX string.
    Gracefully handles missing errors from lmfit.
    """
    if pd.isna(val) or np.isinf(val):
        return r"\infty" if np.isinf(val) else "NaN"

    if pd.isna(err) or err is None or err == 0 or np.isinf(err):
        return rf"{val:.6g} \pm ?"

    # same rule as sigfig.round(val, err, cutoff=29): 2 sig figs on the error if it starts with 10-29, else 1
    err_order = np.floor(np.log10(abs(err)))
    sig = 2 if round(abs(err) / 10 ** (err_order - 1)) <= 29 else 1
    err_rounded = np.round(err, -int(err_order - sig + 1))
    val_rounded = np.round(val, -int(err_order - sig + 1)) + 0.0  # + 0.0 turns -0 into 0
    decimals = max(0, -int(err_order - sig + 1))

    return rf"{val_rounded:.{decimals}f} \pm {err_rounded:.{decimals}f}"


# =============================================================================
# 2. THE FIT WRAPPER
# =============================================================================
def rabi_func(t, A, k, gbs, phase, B):
    return A * np.exp(-k * t) * np.cos(2 * gbs * t + phase) + B


def fit_rabi(t, y, pi_guess=None, custom_settings=None, yerr=None):
    '''Fit Rabi oscillations using standard damped cosine model with FFT initial frequency estimation.'''
    t, y = np.asarray(t, float), np.asarray(y, float)
    model = Model(rabi_func)
    params = model.make_params()

    # Initial FFT estimation for frequency gbs if time step is regular
    dt = np.mean(np.diff(t)) if len(t) > 1 else 1.0
    f_fft = 0.0
    if dt > 0 and len(t) >= 4:
        fft_y = np.fft.rfft(y - np.mean(y))
        fft_freqs = np.fft.rfftfreq(len(y), d=dt)
        peak_idx = np.argmax(np.abs(fft_y[1:])) + 1 if len(fft_y) > 1 else 0
        if peak_idx < len(fft_freqs):
            f_fft = fft_freqs[peak_idx]

    if f_fft > 0:
        rough_gbs = np.pi * f_fft
    elif pi_guess is not None and pi_guess > 0:
        if pi_guess < 1e-3:
            pi_guess = pi_guess * 1e6
        rough_gbs = np.pi / (2 * pi_guess)
    else:
        rough_gbs = np.pi / (2 * 0.1)

    rough_A = (np.max(y) - np.min(y)) / 2.0
    rough_B = np.clip(np.mean(y), 0, 1)

    max_gbs = max(50.0, np.pi / (2 * dt)) if dt > 0 else 50.0

    params["A"].set(value=rough_A, min=0.01, max=1.0)
    params["k"].set(value=0.5, min=0.0, max=50.0)
    params["gbs"].set(value=rough_gbs, min=0.0, max=max_gbs)
    params["phase"].set(value=np.pi, min=0, max=2 * np.pi)
    params["B"].set(value=rough_B, min=0.0, max=1.0)

    if custom_settings:
        for param_name, settings in custom_settings.items():
            params[param_name].set(**settings)

    weights = 1 / yerr if yerr is not None else None
    return model.fit(y, params, t=t, weights=weights)


def fit_bs_rabi(t, y, pi_guess, custom_settings=None, yerr=None):
    '''Fit beamsplitter/sideband Rabi using the two-rate bs_decay_func model (k1, k2, gbs).'''
    model = Model(bs_decay_func)
    params = model.make_params()

    rough_A = np.max(y) - np.min(y)
    rough_B = np.clip(np.mean(y), 0, 1)
    rough_gbs = np.pi / (2 * pi_guess)

    params["A"].set(value=rough_A, min=0.01, max=2.0)
    params["k1"].set(value=1e-3, min=0, max=100)
    params["k2"].set(value=1e-3, min=0, max=100)
    params["gbs"].set(value=rough_gbs, min=0.005 * rough_gbs, max=5.0 * rough_gbs)
    params["B"].set(value=rough_B, min=0.0, max=1.0)

    if custom_settings:
        for param_name, settings in custom_settings.items():
            params[param_name].set(**settings)

    weights = 1 / yerr if yerr is not None else None
    return model.fit(y, params, t=t, weights=weights)


def fit_rabi_with_phase(t, y, pi_guess, custom_settings=None, yerr=None):
    model = Model(bs_decay_func_with_phase)
    params = model.make_params()

    rough_A = np.max(y) - np.min(y)
    rough_B = np.clip(np.mean(y), 0, 1)
    rough_gbs = np.pi / (2 * pi_guess)

    params["A"].set(value=rough_A, min=0.01, max=2.0)
    params["k1"].set(value=1e-3, min=0, max=100)
    params["k2"].set(value=1e-3, min=0, max=100)
    params["gbs"].set(value=rough_gbs, min=0.005 * rough_gbs, max=5.0 * rough_gbs)
    params["B"].set(value=rough_B, min=0.0, max=1.0)
    params["phase"].set(value=0, min=-np.pi, max=np.pi)

    if custom_settings:
        for param_name, settings in custom_settings.items():
            params[param_name].set(**settings)

    weights = 1 / yerr if yerr is not None else None
    return model.fit(y, params, t=t, weights=weights)


def fit_rabi_heated(t, y, pi_guess, custom_settings=None, yerr=None):
    model = Model(bs_decay_heating_func)
    params = model.make_params()

    rough_A = np.max(y) - np.min(y)
    rough_B = np.clip(np.mean(y), 0, 1)
    rough_gbs = np.pi / (2 * pi_guess)

    params["A"].set(value=rough_A, min=0.01, max=2.0)
    params["k1"].set(value=1e-3, min=0, max=100)
    params["k2"].set(value=1e-3, min=0, max=100)
    params["k_heat"].set(value=1e-3, min=0, max=100)
    params["heat_pop"].set(value=0.1, min=0.0, max=1.0)
    params["gbs"].set(value=rough_gbs, min=0.005 * rough_gbs, max=5.0 * rough_gbs)
    params["B"].set(value=rough_B, min=0.0, max=1.0)

    if custom_settings:
        for param_name, settings in custom_settings.items():
            params[param_name].set(**settings)

    weights = 1 / yerr if yerr is not None else None
    return model.fit(y, params, t=t, weights=weights)


# =============================================================================
# 3. THE MAIN ORCHESTRATOR
# =============================================================================
def analyze_flattop_rabi(
    *,
    file_mode_pairs,
    startfits,
    pi_times_fit,
    data_path,
    alice_or_bob,
    suffix=None,
    oldsuffix=False, #band-aid for now, we should find a more elegant solution
    global_overrides=None,
    fit_overrides=None,
    heated_fit=False,
    plotfits=True,
    plotfills=True,
    plotlines=True,
    show_info=True,
    pulse="bs",
    yerr=None,
    fig=None,
    ax=None,
    title=None,
):
    if suffix is None and not oldsuffix:
        raise ValueError('analyze_flattop_rabi needs suffix=..., e.g. suffix="bs_{a_or_b}{mode}_rabi"')
    if fit_overrides is None:
        fit_overrides = {}


    # Zip the pairs against your standard 1D arrays
    tasks = list(zip(file_mode_pairs, startfits, pi_times_fit))

    n = len(tasks)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols)) if ncols > 0 else 1
    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows]) * 1.4
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n // 5 + 1)

    results = []

    # Unpack the tuple-of-tuples cleanly
    for ii, ((filenum, mode), startfit, pi_guess) in enumerate(tasks):
        ax, c = axs[ii], colors[ii]

        # --- 1. Load Data via LabData (Assumed defined globally) ---
        if oldsuffix:
            current_suffix = f"bs_{alice_or_bob[0]}{mode}_rabi"
        else:
            current_suffix = expand_suffix(suffix, mode, alice_or_bob, filenum)
        
        try:
            data = LabData(data_path, filenum=filenum, suffix=current_suffix)
        except FileNotFoundError:
            ax.text(
                0.5,
                0.5,
                f"Not Found:\n{str(filenum).zfill(5)}_{current_suffix}.h5",
                ha="center",
                va="center",
                fontsize="small",
            )
            ax.axis("off")
            continue

        time = data.xpts * 1e6
        y = data.P_e

        bs_freq = data.q0[f"{pulse}_{alice_or_bob}_freqs"][mode] / 1e9
        bs_amp = (
            data.exp.get(f"{pulse}_amplitude")
            if data.exp.get(f"{pulse}_amplitude") not in (None, "None")
            else data.q0[f"{pulse}_{alice_or_bob}_amps"][mode]
        )
        if pulse == "bs":
            bs_drive_range = data.q0[f"bs_{alice_or_bob}_dBm_ranges"][mode]
        else:
            bs_drive_range = data.q0[f"sb_{alice_or_bob}_dBm_range"]

        current = data.exp.get("flux_current", 0)
        flux = flux_from_current(current, 73.1561e-3, -2.7060e-3)
        average_exponent = data.exp.get("average_exponent", 0)

        # --- 2. Hierarchy of Overrides ---
        current_settings = {}
        if global_overrides:
            current_settings = copy.deepcopy(global_overrides)

        specific_overrides = fit_overrides.get((filenum, mode), {})
        for param_name, settings in specific_overrides.items():
            if param_name in current_settings:
                current_settings[param_name].update(settings)
            else:
                current_settings[param_name] = settings

        start_idx = int(startfit)
        t_fit, y_fit = time[start_idx:], y[start_idx:]

        # --- 3. Fit ---
        try:
            if heated_fit:
                result = fit_rabi_heated(t_fit, y_fit, pi_guess, custom_settings=current_settings)
            else:
                result = fit_bs_rabi(t_fit, y_fit, pi_guess, custom_settings=current_settings)
        except Exception as e:
            print(f"Rabi fit failed for file {filenum}: {e}")
            ax.plot(time, y, marker="o", linestyle="", color=c)
            ax.set_title(f"file {filenum}: fit failed", fontsize="small")
            continue

        # --- 4. Parameter and Standard Error Extraction ---
        v = result.values
        err_k1 = result.params["k1"].stderr or 0.0
        err_k2 = result.params["k2"].stderr or 0.0
        err_gbs = result.params["gbs"].stderr or 0.0

        bs_t1 = 1 / v["k1"] if v["k1"] > 0 else np.inf
        bs_t2 = 1 / v["k2"] if v["k2"] > 0 else np.inf
        pi_time = np.pi / (2 * v["gbs"]) if v["gbs"] != 0 else 0.0

        t1_err = (bs_t1**2) * err_k1 if bs_t1 != np.inf else 0.0
        t2_err = (bs_t2**2) * err_k2 if bs_t2 != np.inf else 0.0
        pi_time_err = pi_time * (err_gbs / v["gbs"]) if v["gbs"] != 0 else 0.0

        # --- 5. Generalized Fidelity Error Propagation (JAX) ---
        # var_names = ["k1", "k2", "gbs"]
        # cov = np.zeros((3, 3))

        # if getattr(result, "covar", None) is not None:
        #     # Safely build the covariance matrix, allowing for fixed parameters
        #     for r_idx, name_i in enumerate(var_names):
        #         for c_idx, name_j in enumerate(var_names):
        #             if name_i in result.var_names and name_j in result.var_names:
        #                 idx_i = result.var_names.index(name_i)
        #                 idx_j = result.var_names.index(name_j)
        #                 cov[r_idx, c_idx] = result.covar[idx_i, idx_j]
        # else:
        #     cov = np.diag([err_k1**2, err_k2**2, err_gbs**2])

        if heated_fit:
            x_vals = jnp.array([v["k1"], v["k2"], v["k_heat"], v["heat_pop"], v["gbs"]])

            if result.covar is not None:

                if len(result.covar) != len(x_vals):
                    rows = range(1, len(x_vals)+1)
                    cols = rows
                    cov = result.covar[np.ix_(rows, cols)]
                else:
                    cov = result.covar
                
            else:
                cov = np.diag([err_k1**2, err_k2**2, v["k_heat"]**2, v["heat_pop"]**2, err_gbs**2])

            bs_fidelity_jax, cov_f = propagate(_bs_fidelity_heated, x_vals, cov)

        else:
            x_vals = jnp.array([v["k1"], v["k2"], v["gbs"]])

            if result.covar is not None:
                
                if len(result.covar) != len(x_vals):
                    rows = range(1, len(x_vals)+1)
                    cols = rows
                    cov = result.covar[np.ix_(rows, cols)]
                else:
                    cov = result.covar
            else:
                cov = np.diag([err_k1**2, err_k2**2, err_gbs**2])

            bs_fidelity_jax, cov_f = propagate(_bs_fidelity, x_vals, cov)
        

        bs_fidelity = float(bs_fidelity_jax)
        bs_fidelity_err = float(jnp.sqrt(jnp.abs(cov_f)))

        results.append(
            {
                "filenum": filenum,
                "mode": mode,
                "current": current,
                "flux": flux,
                "bs_freq": bs_freq,
                "bs_amp": bs_amp,
                "t1": bs_t1,
                "t1_err": t1_err,
                "t2": bs_t2,
                "t2_err": t2_err,
                "pi_time": pi_time,
                "fidelity": bs_fidelity,
                "fidelity_err": bs_fidelity_err,
                "fit_result": result,
                "x_raw": time,
                "y_raw": y,
            }
        )

        # --- 6. Plotting ---
        fcolor = to_rgba(c, alpha=0.25)

        # Cleaned up the raw data label
        ax.plot(
            time,
            y,
            marker="o",
            linestyle="",
            color=c,
            markerfacecolor=fcolor,
            markeredgecolor=c,
            ms=8,
            label="Data",
        )

        time_fine = np.linspace(time[0], time[-1], 10000)
        fit_fine = result.eval(t=time_fine)

        # --- Prediction Band ---
        try:
            model_error = result.eval_uncertainty(t=time_fine, sigma=1)
            residual_noise = np.std(result.residual)
            prediction_error = np.sqrt(model_error**2 + residual_noise**2)
            if plotfills:
                ax.fill_between(
                    time_fine,
                    fit_fine - prediction_error,
                    fit_fine + prediction_error,
                    color=c,
                    alpha=0.15,
                    edgecolor="none",
                    label="Prediction Band",
                )
        except Exception:
            pass

        if bs_t2 < time.max():
            if plotlines:
                ax.axvline(
                    bs_t2,
                    linestyle=":",
                    color=c,
                    label=rf"$T_{{2,BS}} = {format_err(bs_t2, t2_err)} \mu s$",
                )
        if plotfits:
            ax.plot(
                time_fine,
                fit_fine,
                linestyle="-",
                color=c,
                label=rf"$T_1={format_err(bs_t1, t1_err)} \mu s$",
            )
        if plotlines:
            ax.axvline(
                pi_time,
                linestyle="--",
                color=c,
                label=rf"$t_{{\pi}} = {format_err(pi_time, pi_time_err)} \mu s$"
                + "\n"
                + rf"$\mathscr{{F}}_{{BS}} = {format_err(bs_fidelity, bs_fidelity_err)}$",
            )

        # --- Text Box for Metadata ---
        if show_info:
            info_text = (
                rf"$\nu_{{bs}}$ = {bs_freq:.5f} GHz" + "\n"
                f"amp = {bs_amp:.4f}\n"
                f"range = {bs_drive_range} dBm\n"
                f"Current = {current * 1e3:.3f} mA\n"
                rf"Flux = {flux:.3f} $\Phi_0$" + "\n"
                rf"n_avgs = $2^{{{average_exponent}}}$"
            )

            props = dict(
                boxstyle="round",
                facecolor="white",
                alpha=0.8,
                edgecolor="lightgray",
                linewidth=1,
            )
            ax.text(
                0.05,
                0.05,
                info_text,
                transform=ax.transAxes,
                fontsize="x-small",
                verticalalignment="bottom",
                horizontalalignment="left",
                bbox=props,
            )

        ax.set(xlabel=r"t ($\mu s$)", ylabel="$P_e$")
        ax.set_xlim(-time.max() * 0.1, time.max() * 1.1)
        ax.set_ylim(-0.05, 1.05)

        axtitle = (f"Storage {mode}" if mode != 0 else "SNAIL") + f", file {filenum}"

        # Legend strictly for fit lines, moved out of the way of the text box
        ax.legend(fontsize="small", title=axtitle, loc="upper right")

    for idx in range(len(tasks), len(axs)):
        axs[idx].set_visible(False)

    # Removed current from suptitle
    if title is None:
        title = f"Beamsplitter Rabi {alice_or_bob.capitalize()}"
    fig.suptitle(title, y=1.02, fontsize=32)
    plt.tight_layout()

    return pd.DataFrame(results), fig


# BS bang-bang plotter
# =============================================================================
# 1. MATH & FORMATTING
# =============================================================================
def bangbang_envelope_func(n, A, gamma, B):
    return B + A * np.exp(-gamma * n)


# =============================================================================
# 2. FIT WRAPPER
# =============================================================================
def fit_bangbang(n_fit, y_fit, custom_settings=None):
    model = Model(bangbang_envelope_func)
    params = model.make_params()

    rough_B = np.clip(np.mean(y_fit[-3:]), 0.0, 1.0) if len(y_fit) >= 3 else 0.5
    rough_A = y_fit[0] - rough_B if len(y_fit) > 0 else 0.5
    rough_gamma = 0.02

    params["A"].set(value=rough_A, min=-1.2, max=1.2)
    params["B"].set(value=rough_B, min=0.0, max=1.0)
    params["gamma"].set(value=rough_gamma, min=0.0, max=1.0)

    if custom_settings:
        for param_name, settings in custom_settings.items():
            params[param_name].set(**settings)

    return model.fit(y_fit, params, n=n_fit)


# =============================================================================
# 3. ORCHESTRATOR (Powered by LabData)
# =============================================================================
def analyze_bangbang(
    *,
    filenums,
    startfits,
    modes,
    data_path,
    fit_mode="both",
    alice_or_bob,
    suffix,
    global_overrides=None,
    fit_overrides=None,
    plot_2d=False,
    sweep_2d_plot=None,

    fig=None,
    ax=None,):
    if fit_overrides is None:
        fit_overrides = {}

    tasks = list(zip(filenums, startfits, modes))
    n_files = len(tasks)
    ncols = int(np.ceil(np.sqrt(n_files)))
    nrows = int(np.ceil(n_files / ncols)) if ncols > 0 else 1
    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows]) * 1.4
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n_files // 5 + 1)

    envelopes_to_process = ["even", "odd"] if fit_mode == "both" else [fit_mode]
    results = []
    last_current = 0

    xs_even = []
    xs_odd = []
    ys_even = []
    ys_odd = []

    bs_amps = []
    bs_freqs = []

    for ii, (filenum, startfit, mode) in enumerate(tasks):
        ax, c = axs[ii], colors[ii]

        # --- Clean I/O ---
        current_suffix = expand_suffix(suffix, mode, alice_or_bob, filenum)
        try:
            data = LabData(data_path, filenum=filenum, suffix=current_suffix)
        except FileNotFoundError:
            ax.text(
                0.5,
                0.5,
                f"Not Found:\n{str(filenum).zfill(5)}_{current_suffix}.h5",
                ha="center",
                va="center",
            )
            ax.axis("off")
            continue

        n_pulses = data.xpts
        y = data.P_e

        bs_freq = data.exp.get("bs_freq")
        if bs_freq in (None, "None"):
            bs_freq = data.q0[f"bs_{alice_or_bob}_freqs"][mode] / 1e9
        bs_freqs.append(bs_freq)

        bs_amp = data.exp.get("bs_amplitude")
        if bs_amp in (None, "None"):
            bs_amp = data.q0[f"bs_{alice_or_bob}_amps"][mode]
        bs_amps.append(bs_amp)

        bs_ramp_len = data.exp.get("bs_ramp")
        if bs_ramp_len in (None, "None"):
            bs_ramp_len = data.q0[f"bs_{alice_or_bob}_ramp_lens"][mode]
        bs_length = data.exp.get("bs_length")
        if bs_length in (None, "None"):
            bs_pi_time_flat = data.q0[f"bs_{alice_or_bob}_flat_lens"][mode]
            pulse_duration_us = (bs_pi_time_flat + 2 * bs_ramp_len) * 1e6
        else:
            bs_pi_time_flat = bs_length - 2 * bs_ramp_len
            pulse_duration_us = (bs_length) * 1e6
        bs_pi_time_flat *= 1e6

        last_current = data.exp.get("flux_current", 0)

        ax.plot(
            n_pulses,
            y,
            marker="o",
            linestyle=":",
            color=c,
            markerfacecolor="none",
            markeredgecolor=to_rgba(c, alpha=0.2),
            ms=5,
            alpha=0.3,
        )
        ax.plot(
            [],
            [],
            " ",
            label=r"$\nu_{bs}=$" + f"{bs_freq / 1e9:.5f} GHz\namp = {bs_amp:.6f}",
        )

        for env_type in envelopes_to_process:
            mask = (n_pulses % 2 == 1) if env_type == "odd" else (n_pulses % 2 == 0)
            line_style = "--" if env_type == "odd" else "-."
            env_color = (
                c
                if env_type == "odd"
                else (to_rgba(c, alpha=0.8) if fit_mode == "both" else c)
            )
            fill_style = to_rgba(c, alpha=0.6) if env_type == "odd" else "none"

            n_env, y_env = n_pulses[mask], y[mask]
            if env_type == "odd":
                xs_odd.append(n_env)
                ys_odd.append(y_env)
            else:
                xs_even.append(n_env)
                ys_even.append(y_env)
            ax.plot(
                n_env,
                y_env,
                marker="o",
                linestyle="",
                color=env_color,
                markerfacecolor=fill_style,
                markeredgecolor=env_color,
                ms=7,
            )

            current_settings = (
                copy.deepcopy(global_overrides) if global_overrides else {}
            )
            specific_overrides = fit_overrides.get(
                (filenum, mode, env_type), fit_overrides.get((filenum, mode), {})
            )
            for param_name, settings in specific_overrides.items():
                if param_name in current_settings:
                    current_settings[param_name].update(settings)
                else:
                    current_settings[param_name] = settings

            result = fit_bangbang(
                n_env[int(startfit) :],
                y_env[int(startfit) :],
                custom_settings=current_settings,
            )

            val_A, val_B, val_gamma = (
                result.params["A"].value,
                result.params["B"].value,
                result.params["gamma"].value,
            )
            err_gamma = result.params["gamma"].stderr or 0.0

            n_fine = np.linspace(n_pulses[0], n_pulses[-1], 1000)

            # Error bands
            if err_gamma > 0:
                fit_upper = bangbang_envelope_func(
                    n_fine, val_A, max(0.0, val_gamma - err_gamma), val_B
                )
                fit_lower = bangbang_envelope_func(
                    n_fine, val_A, val_gamma + err_gamma, val_B
                )
                ax.fill_between(
                    n_fine,
                    np.minimum(fit_lower, fit_upper),
                    np.maximum(fit_lower, fit_upper),
                    color=env_color,
                    alpha=0.15,
                    edgecolor="none",
                )

            if val_gamma > 0:
                t_eff = pulse_duration_us / val_gamma
                pulse_fidelity = np.exp(-val_gamma)
                err_fidelity = pulse_fidelity * err_gamma
            else:
                t_eff, pulse_fidelity, err_fidelity = np.inf, 1.0, 0.0

            # --- UPDATED LEGEND FORMATTING ---
            label_text = (
                f"{env_type.capitalize()} Env:\n"
                f"$\\mathcal{{F}}_{{BS}} = {format_err(pulse_fidelity, err_fidelity)}$\n"
                f"$T_{{eff}} = {format_err(t_eff, 0) if t_eff != np.inf else 'NaN'} \\ \\mu s$"
            )

            ax.plot(
                n_fine,
                result.eval(n=n_fine),
                linestyle=line_style,
                color=env_color,
                lw=2,
                label=label_text,
            )

            results.append(
                {
                    "filenum": filenum,
                    "mode": mode,
                    "env_type": env_type,
                    "bs_freq": bs_freq,
                    "bs_amp": bs_amp,
                    "gamma": val_gamma,
                    "gamma_err": err_gamma,
                    "t_eff": t_eff,
                    "fidelity": pulse_fidelity,
                    "fidelity_err": err_fidelity,  # Explicit fidelity error captured
                    "bs_pi_time_flat": bs_pi_time_flat,
                    "bs_ramp_len": bs_ramp_len,
                    "fit_result": result,  # The raw lmfit object for debugging
                    "x_raw": n_env,
                    "y_raw": y_env,
                }
            )

        n_fine2 = np.linspace(n_pulses[0], n_pulses[-1] * 10, 10000)
        upper_fit = results[-2]["fit_result"].eval(n=n_fine2)
        lower_fit = results[-1]["fit_result"].eval(n=n_fine2)
        intersection_idx = np.argmin(np.abs(upper_fit - lower_fit))
        intersection_n = n_fine2[intersection_idx]
        results[-1].update({"intersection_n": intersection_n})

        ax.set(
            xlabel="Number of $\\pi$ pulses (n)",
            ylabel="$P_e$",
            xlim=(-n_pulses.max() * 0.1, n_pulses.max() * 1.1),
            ylim=(-0.05, 1.05),
        )
        axtitle = (f"Storage {mode}" if mode != 0 else "SNAIL") + f", file {filenum}"
        ax.legend(fontsize="small", title=axtitle, loc="upper right")

    for idx in range(len(tasks), len(axs)):
        axs[idx].set_visible(False)
    fig.suptitle(
        rf"Beamsplitter Bang-Bang {alice_or_bob.capitalize()}, Current={last_current * 1e3:.3f} mA",
        y=1.02,
        fontsize=32,
    )
    plt.tight_layout()

    if plot_2d:
        xs_even = np.array(xs_even)
        xs_odd = np.array(xs_odd)
        ys_even = np.array(ys_even)
        ys_odd = np.array(ys_odd)
        sweep = bs_amps if sweep_2d_plot == "amp" else bs_freqs
        fig2d, ax2d = plt.subplots(1, 2, figsize=(13, 4))
        ax2d[0].pcolormesh(xs_even, sweep, ys_even, shading="auto", cmap="viridis")
        ax2d[0].set_xlabel("Number of $\\pi$ pulses (n)")
        ax2d[0].set_ylabel(
            f"Beamsplitter {'Amplitude' if sweep_2d_plot == 'amp' else 'Frequency'}"
        )
        ax2d[0].set_title("Even Pulses")
        ax2d[1].pcolormesh(xs_odd, sweep, ys_odd, shading="auto", cmap="viridis")
        ax2d[1].set_xlabel("Number of $\\pi$ pulses (n)")
        ax2d[1].set_ylabel(
            f"Beamsplitter {'Amplitude' if sweep_2d_plot == 'amp' else 'Frequency'}"
        )
        ax2d[1].set_title("Odd Pulses")
        # todo make colorbar
        # plt.subplots_adjust(top=0.88)
        # cbar_ax = fig2d.add_axes([0.25, 0.92, 0.5, 0.02])
        # fig2d.colorbar(ax2d[0].collections[0], cax=cbar_ax, orientation='horizontal', label='$P_e$', pad = 0.5)

    return pd.DataFrame(results), fig


# Andre's error propagation function
def propagate(f, x, cov):
    f_x = f(x)
    dims = tuple(map(jnp.ndim, (f_x, x, cov)))
    cov = jnp.asarray(cov) if dims[2] >= 1 else cov

    n = jnp.shape(x)[0] if dims[1] >= 1 else 1
    m = jnp.shape(f_x)[0] if dims[0] >= 1 else 1
    if m < n:
        jac = jacrev(f)(x)
    else:
        jac = jacfwd(f)(x)

    # single variable scalar function
    if dims == (0, 0, 0):
        cov_f = jac * cov * jac

    # single variable scalar function (with batch dim)
    # and multivariable (scalar & vector) function
    elif dims in ((1, 1, 1), (0, 1, 2), (1, 1, 2)):
        cov_f = jac @ cov @ jac.T

    # single variable vector function
    elif dims == (1, 0, 0):
        cov_f = cov * jnp.outer(jac, jac)

    # multivariable scalar function (with batch dim)
    elif dims == (1, 2, 3):
        cov_f = jnp.einsum("bib,bij,bjb->b", jac, cov, jac)

    # single variable vector function (with batch dim)
    elif dims == (2, 1, 1):
        cov_f = jnp.einsum("ibb,b,jbb->bij", jac, cov, jac)

    # multivariable vector function (with batch dim)
    elif dims == (2, 2, 3):
        cov_f = jnp.einsum("ibjb,bjk,lbkb->bil", jac, cov, jac)

    else:
        raise ValueError(f"Unsupported input dimensions: {dims}")

    return f_x, cov_f


def diag_square(x):
    x2 = np.square(x)

    if np.ndim(x2) <= 1:
        return np.diag(x2)

    n = x2.shape[0]
    return np.einsum("ji,jk->ijk", x2, np.eye(n))


# T1 plotter
# =============================================================================
# 1. MATH & FORMATTING
# =============================================================================
def t1_decay_func(t, A, T1, B):
    return A * np.exp(-t / T1) + B


# =============================================================================
# 2. FIT WRAPPER
# =============================================================================
def fit_t1(t, y, custom_settings=None):
    model = Model(t1_decay_func)
    params = model.make_params()

    t_span = max(float(np.ptp(t)), 1.0) if len(t) > 0 else 1.0
    rough_B = float(np.mean(y[-max(2, int(len(y) * 0.15)):])) if len(y) > 3 else float(np.min(y))
    rough_A = float(y[0] - rough_B) if len(y) > 0 else float(np.ptp(y))
    rough_T1 = float(max(t_span / 2.0, 1.0))

    # Log-linearized initial estimate if monotonic decay
    try:
        y_shifted = y - rough_B
        valid = (y_shifted > 0.05 * abs(rough_A)) if rough_A > 0 else (y_shifted < 0.05 * rough_A)
        if np.sum(valid) >= 4:
            log_y = np.log(np.abs(y_shifted[valid]))
            slope, _ = np.polyfit(t[valid], log_y, 1)
            if slope < -1e-7:
                rough_T1 = float(np.clip(-1.0 / slope, 0.1, 50.0 * t_span))
    except Exception:
        pass

    params["A"].set(value=rough_A, min=-2.5, max=2.5)
    params["T1"].set(value=rough_T1, min=0.01, max=max(50.0 * t_span, 1e6))
    params["B"].set(value=rough_B, min=-0.5, max=1.5)

    if custom_settings:
        for param_name, settings in custom_settings.items():
            params[param_name].set(**settings)

    return model.fit(y, params, t=t)


def analyze_t1(
    *,
    filenums,
    modes,
    data_path,
    alice_or_bob=None,
    suffix=None,
    global_overrides=None,
    fit_overrides=None,
    fig=None,
    ax=None,
):
    if fit_overrides is None:
        fit_overrides = {}

    tasks = list(zip(filenums, modes))
    n = len(tasks)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols)) if ncols > 0 else 1
    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n // 5 + 1)

    results = []

    for ii, (filenum, mode) in enumerate(tasks):
        ax, c = axs[ii], colors[ii]

        if suffix is None:
            a_or_b = (alice_or_bob[0] if alice_or_bob else "a")
            current_suffix = f"bs_{a_or_b}{mode}_t1"
        else:
            current_suffix = expand_suffix(suffix, mode, alice_or_bob, filenum)

        try:
            data = LabData(data_path, filenum=filenum, suffix=current_suffix)
        except FileNotFoundError:
            ax.text(
                0.5,
                0.5,
                f"Not Found:\n{str(filenum).zfill(5)}_{current_suffix}.h5",
                ha="center",
                va="center",
            )
            ax.axis("off")
            continue

        time = data.xpts * 1e6
        y = data.P_e

        current = data.exp.get("flux_current", 0)
        flux = data.q0.get("flux", np.nan)

        current_settings = copy.deepcopy(global_overrides) if global_overrides else {}
        specific_overrides = fit_overrides.get((filenum, mode), {})

        for param_name, settings in specific_overrides.items():
            if param_name in current_settings:
                current_settings[param_name].update(settings)
            else:
                current_settings[param_name] = settings

        try:
            result = fit_t1(time, y, custom_settings=current_settings)
            t1_val = result.params["T1"].value
            t1_err = result.params["T1"].stderr or 0.0
        except Exception as e:
            print(f"T1 fit failed for file {filenum}: {e}")
            result = None
            t1_val, t1_err = np.nan, 0.0

        results.append(
            {
                "filenum": filenum,
                "mode": mode,
                "current": current,
                "flux": flux,
                "t1": t1_val,
                "t1_err": t1_err,
                "fit_result": result,
                "x_raw": time,
                "y_raw": y,
            }
        )

        fcolor = to_rgba(c, alpha=0.25)
        ax.plot(
            time,
            y,
            marker="o",
            linestyle="",
            color=c,
            markerfacecolor=fcolor,
            markeredgecolor=c,
            ms=8,
            label="Data",
        )

        if result is not None:
            time_fine = np.linspace(time.min(), time.max(), 1000)
            fit_fine = result.eval(t=time_fine)

            try:
                model_error = result.eval_uncertainty(t=time_fine, sigma=1)
                residual_noise = np.std(result.residual)
                prediction_error = np.sqrt(model_error**2 + residual_noise**2)
                ax.fill_between(
                    time_fine,
                    fit_fine - prediction_error,
                    fit_fine + prediction_error,
                    color=c,
                    alpha=0.15,
                    edgecolor="none",
                    label="Prediction Band",
                )
            except Exception:
                pass

            ax.plot(
                time_fine,
                fit_fine,
                c=c,
                linestyle="-",
                label=rf"$T_1 = {format_err(t1_val, t1_err)}\ \mu s$",
            )

            if not np.isnan(t1_val) and t1_val > 0:
                ax.axvline(t1_val, linestyle="--", color=c)
                if t1_err > 0 and not np.isnan(t1_err) and t1_err < 5 * t1_val:
                    ax.axvspan(max(time.min(), t1_val - t1_err), min(time.max(), t1_val + t1_err), color=c, alpha=0.18)

        info_lines = []
        info_lines.append(rf"$T_1 = {format_err(t1_val, t1_err)}\ \mu$s")
        info_lines.append(f"Current = {current * 1e3:.3f} mA")
        info_lines.append(rf"Flux = {flux:.3f} $\Phi_0$")
        red_chi2 = getattr(result, "redchi", np.nan) if result else np.nan
        if not np.isnan(red_chi2):
            info_lines.append(rf"$\chi^2_{{\rm red}} = {red_chi2:.2f}$")
        info_text = "\n".join(info_lines)

        props = dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.88,
            edgecolor="lightgray",
            linewidth=1.0,
        )
        ax.text(
            0.95,
            0.95,
            info_text,
            transform=ax.transAxes,
            fontsize="x-small",
            verticalalignment="top",
            horizontalalignment="right",
            bbox=props,
        )

        ax.set(xlabel=r"t ($\mu s$)", ylabel="$P_e$")
        ax.set_title(f"File {filenum}", fontsize="small")

    for idx in range(len(tasks), len(axs)):
        axs[idx].set_visible(False)

    if alice_or_bob in ["alice", "bob"]:
        sup_str = f"Buffer T1 ({alice_or_bob.capitalize()})"
    elif any(m in ["alice", "bob"] for _, m in tasks if m):
        sup_str = "Buffer T1"
    elif any(m is not None and not (isinstance(m, float) and np.isnan(m)) for _, m in tasks):
        sup_str = f"T1 ({current_suffix})"
    else:
        sup_str = "Transmon T1"
    fig.suptitle(sup_str, y=1.02, fontsize=16)
    plt.tight_layout()

    return pd.DataFrame(results), fig


# =============================================================================
# Ramsey / Echo Plotter
# =============================================================================
def ramsey_decay_func(t, A, T2, f, phi, B):
    return A * np.exp(-t / T2) * np.cos(2 * np.pi * f * t + phi) + B


def fit_ramsey(t, y, is_echo=False, custom_settings=None):
    model = Model(ramsey_decay_func)
    params = model.make_params()

    t_span = max(float(np.ptp(t)), 1.0) if len(t) > 0 else 1.0
    rough_A = float(np.ptp(y) / 2.0)
    if len(y) > 0 and y[0] < np.mean(y):
        rough_A = -rough_A
    rough_B = float(np.mean(y))
    rough_T2 = float(max(t_span / 2.0, 1.0))

    # Guess frequency from FFT with uniform resampling if needed
    guess_f = 0.001
    n = len(t)
    dt = float(np.mean(np.diff(t))) if n > 1 else 1.0
    if n > 4:
        try:
            t_interp = np.linspace(t.min(), t.max(), len(t) * 2)
            y_interp = np.interp(t_interp, t, y - np.mean(y))
            dt_interp = float(t_interp[1] - t_interp[0])
            freqs = np.fft.rfftfreq(len(t_interp), d=dt_interp)
            fft_vals = np.abs(np.fft.rfft(y_interp))
            if len(freqs) > 1:
                # ignore DC bin
                best_idx = 1 + np.argmax(fft_vals[1:])
                guess_f = float(freqs[best_idx])
        except Exception:
            guess_f = 1.0 / t_span

    params["f"].set(value=guess_f, min=0.0, max=max(50.0 / dt if dt > 0 else 100.0, 10.0))

    params["A"].set(value=rough_A, min=-2.5, max=2.5)
    params["T2"].set(value=rough_T2, min=0.01, max=max(50.0 * t_span, 1e6))
    params["B"].set(value=rough_B, min=-0.5, max=1.5)
    params["phi"].set(value=0.0, min=-np.pi, max=np.pi)

    if custom_settings:
        for param_name, settings in custom_settings.items():
            params[param_name].set(**settings)

    return model.fit(y, params, t=t)


def analyze_ramsey(
    *,
    filenums,
    modes,
    data_path,
    alice_or_bob=None,
    suffix=None,
    global_overrides=None,
    fit_overrides=None,
    is_echo=False,
    fig=None,
    ax=None,
):
    if fit_overrides is None:
        fit_overrides = {}

    tasks = list(zip(filenums, modes))
    n = len(tasks)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols)) if ncols > 0 else 1
    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n // 5 + 1)

    results = []

    for ii, (filenum, mode) in enumerate(tasks):
        ax, c = axs[ii], colors[ii]

        seq_str = "echo" if is_echo else "ramsey"
        if suffix is None:
            a_or_b = (alice_or_bob[0] if alice_or_bob else "a")
            current_suffix = f"bs_{a_or_b}{mode}_{seq_str}"
        else:
            current_suffix = expand_suffix(suffix, mode, alice_or_bob, filenum)

        try:
            data = LabData(data_path, filenum=filenum, suffix=current_suffix)
        except FileNotFoundError:
            expected_file = (
                f"{str(filenum).zfill(5)}_{current_suffix}.h5"
                if current_suffix
                else f"{str(filenum).zfill(5)}.h5"
            )
            ax.text(
                0.5,
                0.5,
                f"File {filenum}\nMode {mode}\nNot Found\n(Expected: {expected_file})",
                ha="center",
                va="center",
                fontsize=8,
                color="red",
            )
            ax.axis("off")
            continue

        time = data.xpts
        if time.ndim > 1:
            time = time[0]
        time = time * 1e6

        y = data.P_e

        current = data.exp.get("flux_current", 0)
        flux = data.q0.get("flux", np.nan)

        current_settings = copy.deepcopy(global_overrides) if global_overrides else {}
        specific_overrides = fit_overrides.get((filenum, mode), {})

        for param_name, settings in specific_overrides.items():
            if param_name in current_settings:
                current_settings[param_name].update(settings)
            else:
                current_settings[param_name] = settings

        try:
            result = fit_ramsey(time, y, is_echo=is_echo, custom_settings=current_settings)
            t2_val = result.params["T2"].value
            t2_err = result.params["T2"].stderr or 0.0
            f_val = result.params["f"].value
            f_err = result.params["f"].stderr or 0.0
        except Exception as e:
            print(f"Ramsey fit failed for file {filenum}, mode {mode}: {e}")
            result = None
            t2_val, t2_err, f_val, f_err = np.nan, 0.0, np.nan, 0.0

        results.append(
            {
                "filenum": filenum,
                "mode": mode,
                "current": current,
                "flux": flux,
                "t2": t2_val,
                "t2_err": t2_err,
                "f": f_val,
                "f_err": f_err,
                "fit_result": result,
                "x_raw": time,
                "y_raw": y,
            }
        )

        fcolor = to_rgba(c, alpha=0.25)
        ax.plot(
            time,
            y,
            marker="o",
            linestyle="",
            color=c,
            markerfacecolor=fcolor,
            markeredgecolor=c,
            ms=8,
            label="Data",
        )

        if result is not None:
            time_fine = np.linspace(time.min(), time.max(), 1000)
            fit_fine = result.eval(t=time_fine)

            try:
                model_error = result.eval_uncertainty(t=time_fine, sigma=1)
                residual_noise = np.std(result.residual)
                prediction_error = np.sqrt(model_error**2 + residual_noise**2)
                ax.fill_between(
                    time_fine,
                    fit_fine - prediction_error,
                    fit_fine + prediction_error,
                    color=c,
                    alpha=0.15,
                    edgecolor="none",
                    label="Prediction Band",
                )
            except Exception:
                pass

            lbl = (
                rf"$T_2^* = {format_err(t2_val, t2_err)}\ \mu s$"
                if not is_echo
                else rf"$T_{{2,E}} = {format_err(t2_val, t2_err)}\ \mu s$"
            )
            if not is_echo:
                lbl += "\n" + rf"$f = {format_err(f_val, f_err)}$ MHz"

            ax.plot(time_fine, fit_fine, c=c, linestyle="-", label=lbl)

            if not np.isnan(t2_val) and t2_val > 0:
                ax.axvline(t2_val, linestyle="--", color=c)
                if t2_err > 0 and not np.isnan(t2_err) and t2_err < 5 * t2_val:
                    ax.axvspan(max(time.min(), t2_val - t2_err), min(time.max(), t2_val + t2_err), color=c, alpha=0.18)
        else:
            ax.text(
                0.5, 0.5, "Fit Failed", transform=ax.transAxes,
                ha="center", va="center", color="red", alpha=0.5, fontsize=12,
                rotation=30
            )

        info_lines = []
        info_lines.extend([
            f"Current = {current * 1e3:.3f} mA",
            rf"Flux = {flux:.3f} $\Phi_0$",
        ])
        red_chi2 = getattr(result, "redchi", np.nan) if result else np.nan
        if not np.isnan(red_chi2):
            info_lines.append(rf"$\chi^2_{{\rm red}} = {red_chi2:.2f}$")
        info_text = "\n".join(info_lines)

        props = dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.88,
            edgecolor="lightgray",
            linewidth=1.0,
        )
        ax.text(
            0.95,
            0.95,
            info_text,
            transform=ax.transAxes,
            fontsize="x-small",
            verticalalignment="top",
            horizontalalignment="right",
            bbox=props,
        )

        ax.set(xlabel=r"t ($\mu s$)", ylabel="$P_e$")
        ax.set_xlim(-time.max() * 0.1, time.max() * 1.1)

        if mode in ["alice", "bob"]:
            axtitle = f"Buffer ({mode}), file {filenum}"
        elif mode is not None and not (isinstance(mode, float) and np.isnan(mode)):
            axtitle = (f"Storage {mode}" if mode != 0 else "SNAIL") + f", file {filenum}"
        elif "ef" in str(current_suffix):
            axtitle = f"Qubit e-f, file {filenum}"
        else:
            axtitle = f"Transmon, file {filenum}"
        ax.legend(fontsize="small", title=axtitle, loc="upper right")

    for idx in range(len(tasks), len(axs)):
        axs[idx].set_visible(False)

    title_prefix = "Echo" if is_echo else "Ramsey"
    if alice_or_bob in ["alice", "bob"]:
        sup_str = f"Buffer {title_prefix} ({alice_or_bob.capitalize()})"
    elif any(m in ["alice", "bob"] for _, m in tasks if m):
        sup_str = f"Buffer {title_prefix}"
    elif any(m is not None and not (isinstance(m, float) and np.isnan(m)) for _, m in tasks):
        sup_str = f"{title_prefix} ({current_suffix})"
    elif "ef" in str(current_suffix):
        sup_str = f"Qubit e-f {title_prefix}"
    else:
        sup_str = f"Transmon {title_prefix}"
    fig.suptitle(sup_str, y=1.02, fontsize=16)
    plt.tight_layout()

    return pd.DataFrame(results), fig


def print_fit_result(result_list, multiplier, line_break=False):
    results = [float(result) * multiplier for result in result_list]
    if line_break:
        if results:
            results = [f"{result}," for result in results]
            results[0] = "[" + results[0]
            results[-1] = results[-1][:-1] + "]"
        else:
            print("[]")
        for result in results:
            print(result)
    else:
        print(results)


# =============================================================================
# MATH HELPERS
# =============================================================================
def temperature_q(nu, rat):
    Kb = 1.38e-23
    h = 2 * np.pi * 1.054e-34
    return h * nu / (Kb * np.log(1 / rat))


def occupation_r(nu, T):
    Kb = 1.38e-23
    h = 2 * np.pi * 1.054e-34
    return 1 / (np.exp(h * nu / (Kb * T)) - 1)


def nth_from_contrast(contrasts):
    ratio = contrasts[1] / contrasts[0]
    return 1 / (ratio - 1)


# =============================================================================
# HELPER FUNCTIONS FOR OVERRIDES
# =============================================================================
def _merge_param_dicts(base, override):
    """Recursively merges parameter setting dictionaries."""
    merged = copy.deepcopy(base) if base else {}
    if not override:
        return merged
    for param, settings in override.items():
        if param in merged and isinstance(merged[param], dict) and isinstance(settings, dict):
            merged[param].update(settings)
        else:
            merged[param] = copy.deepcopy(settings)
    return merged

def _extract_fit_configs(override_dict):
    """Splits an override dictionary into 'bs', 'bs_cold', 'bs_hot', and 'sat' sections."""
    bs_cfg = {}
    bs_cold_cfg = {}
    bs_hot_cfg = {}
    sat_cfg = {}

    if not override_dict:
        return bs_cfg, bs_cold_cfg, bs_hot_cfg, sat_cfg

    # Explicit section keys
    if "sat" in override_dict or "saturation" in override_dict:
        sat_cfg = override_dict.get("sat", override_dict.get("saturation", {}))
    if "bs" in override_dict:
        bs_cfg = override_dict["bs"]
    if "bs_cold" in override_dict:
        bs_cold_cfg = override_dict["bs_cold"]
    if "bs_hot" in override_dict:
        bs_hot_cfg = override_dict["bs_hot"]

    # Auto-route top-level parameter names if section keys were omitted
    sat_params = {"nth_sat", "tau"}
    bs_params = {"gbs", "k1", "k2", "A"}
    for k, v in override_dict.items():
        if k in sat_params:
            sat_cfg[k] = v
        elif k in bs_params:
            bs_cfg[k] = v

    return bs_cfg, bs_cold_cfg, bs_hot_cfg, sat_cfg

# =============================================================================
# FIT WRAPPERS
# =============================================================================
def fit_bs_contrast(t, y, startfit, fixed_gbs=None, custom_settings=None):
    """
    Fits standard beamsplitter decay to extract contrast (A) and gbs.
    If fixed_gbs is provided, the frequency is locked (used for heated sweeps).
    Accepts custom_settings dictionary to set/freeze parameters.
    """
    model = Model(bs_decay_func)
    params = model.make_params()

    mean_y = (np.max(y) + np.min(y)) / 2
    A_guess = (np.max(y) - np.min(y)) / 2

    # Invert guess if starting below the mean
    if len(y) > startfit and y[startfit] < mean_y:
        A_guess = -A_guess

    params["A"].set(value=A_guess, min=-1.0, max=1.0)
    params["k1"].set(value=0.01, min=1e-5)
    params["k2"].set(value=0.01, min=1e-5)

    if fixed_gbs is not None:
        params["gbs"].set(value=fixed_gbs, vary=False)
        params["B"].set(value=0.0)
    else:
        params["gbs"].set(value=2.0, vary=True, min=0.01)
        params["B"].set(value=np.min(y), min=-1.0, max=1.0)

    # Apply fit overrides if specified
    if custom_settings:
        for param_name, settings in custom_settings.items():
            if param_name in params:
                params[param_name].set(**settings)

    return model.fit(y[startfit:], params, t=t[startfit:])


def exp_sat_func(t, nth_sat, tau, B):
    """
    nth_sat: The thermal saturation limit as t -> inf
    B: Initial nth at t = 0
    """
    return (nth_sat - B) * (1 - np.exp(-t / tau)) + B


def fit_heating_saturation(t, y, custom_settings=None):
    """
    Uses lmfit to find tau, the baseline (B), and saturation limit (nth_sat).
    Accepts custom_settings dictionary to set/freeze parameters.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    model = Model(exp_sat_func)
    params = model.make_params()

    initial_nth = y[0] if len(y) > 0 else 0
    sat_nth = np.mean(y[-3:]) if len(y) > 3 else (y[-1] if len(y) > 0 else 0.1)
    rough_tau = np.mean(t) if len(t) > 0 else 1.0

    params['nth_sat'].set(value=sat_nth, min=0)
    params['tau'].set(value=rough_tau, min=1e-5)
    params['B'].set(value=initial_nth, min=0)

    # Apply fit overrides if specified
    if custom_settings:
        for param_name, settings in custom_settings.items():
            if param_name in params:
                params[param_name].set(**settings)

    return model.fit(y, params, t=t)


# =============================================================================
# adding context to saved figures
# =============================================================================


def get_physical_cell(nb_path):
    """Deterministically finds the cell number using Jupyter's hidden cell IDs."""
    ipy = get_ipython()
    if not ipy or not nb_path:
        return "Unknown_Cell"

    try:
        # 1. Intercept the hidden metadata from the frontend's execution request
        # This contains the unique ID of the cell that triggered this code
        parent_request = ipy.kernel.get_parent()
        cell_id = parent_request.get("metadata", {}).get("cellId")

        # 2. Open the .ipynb file from the hard drive
        with open(nb_path, "r", encoding="utf-8") as f:
            nb_data = json.load(f)

        cell_num = 1
        matching_cells = []

        # 3. Look for the exact ID match
        for cell in nb_data.get("cells", []):
            # Jupyter v4.5+ standard stores it in cell['id']
            # Some older/custom frontends nest it in cell['metadata']['id']
            current_id = cell.get("id") or cell.get("metadata", {}).get("id")

            if cell_id and current_id == cell_id:
                return f"Cell {cell_num}"

            # --- BRUTE FORCE FALLBACK ---
            # If the frontend didn't send an ID, fall back to our string matching
            if not cell_id and cell.get("cell_type") == "code":
                exec_count = ipy.execution_count
                current_code = ipy.history_manager.input_hist_raw[exec_count].strip()
                source_code = "".join(cell.get("source", [])).strip()

                if current_code == source_code:
                    matching_cells.append(str(cell_num))

            cell_num += 1

        # Return fallback results if ID matching wasn't an option
        if not cell_id:
            if not matching_cells:
                return "Unsaved_Cell_State"
            if len(matching_cells) == 1:
                return f"Cell {matching_cells[0]}"
            return f"Cells [{', '.join(matching_cells)}]"

        return "Cell_Not_Found"

    except Exception as e:
        print(
            f"⚠️ Warning: Metadata extraction failed! Plot saved, but cell location is missing. Error: {repr(e)}"
        )
        return "Parse_Error"


_CODE_VERSION = None


def get_code_version():
    """
    Which copy of this file you actually imported. Stamped into every save_plot.

    Imported from the git checkout -> a commit, e.g. "7299965" ("-dirty" means
    there were uncommitted edits, so it matches no commit exactly).
    Imported from a copy somewhere else -> that copy's full path.
    """
    global _CODE_VERSION
    if _CODE_VERSION is None:
        here = Path(__file__).resolve()
        try:
            _CODE_VERSION = subprocess.check_output(
                ["git", "describe", "--tags", "--always", "--dirty"],
                cwd=here.parent, stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except Exception:
            _CODE_VERSION = ""
        if not _CODE_VERSION:
            _CODE_VERSION = str(here)
    return _CODE_VERSION


def get_notebook_context(data_files=None):
    """Gathers context, including physical cell location."""
    try:
        nb_path = str(ipynbname.path())
    except Exception:
        nb_path = None

    physical_loc = get_physical_cell(nb_path)

    # Format the data files cleanly
    if data_files:
        if isinstance(data_files, str):
            data_files = [data_files]
        files_str = f" | Data: {', '.join(data_files)}"
    else:
        files_str = ""

    nb_name = Path(nb_path).name if nb_path else "Unknown_Notebook"
    return f"Notebook: {nb_name} | {physical_loc}{files_str} | Code: {get_code_version()}"


def save_plot(fname, fig=None, data_files=None, **kwargs):
    """
    Saves a figure with injected physical notebook metadata.
    Acts as a drop-in replacement for plt.savefig().
    """
    if fig is None:
        fig = plt.gcf()

    context = get_notebook_context(data_files)
    ext = Path(fname).suffix.lower()
    metadata = kwargs.pop("metadata", {})

    if ext == ".pdf":
        metadata["Subject"] = context
    elif ext in [".png", ".svg"]:
        metadata["Description"] = context

    kwargs["metadata"] = metadata
    fig.savefig(fname, **kwargs)


# =============================================================================
# GENERIC SPECTROSCOPY ORCHESTRATOR
# =============================================================================
def analyze_spectroscopy(
    *,
    filenums,
    modes,
    data_path,
    suffix,
    fit_type="lorentzian",
    pulse_length=None,
    global_overrides=None,
    fit_overrides=None,
    fig=None,
    ax=None,
    title=None,
    alice_or_bob=None,
):
    """
    Fit and plot spectroscopy for one or more (filenum, mode) pairs in a grid.

    See expand_suffix() for how `suffix` templates work; the same templates
    are accepted by analyze_rabi, analyze_t1, analyze_ramsey, and the
    analyze_flattop_* functions.
    """
    if fit_overrides is None:
        fit_overrides = {}
    tasks = list(zip(filenums, modes))
    n_files = len(tasks)
    ncols = int(np.ceil(np.sqrt(n_files)))
    nrows = int(np.ceil(n_files / ncols)) if ncols > 0 else 1
    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n_files // 5 + 1)
    results = []

    for ii, (filenum, mode) in enumerate(tasks):
        ax, c = axs[ii], colors[ii]
        current_suffix = expand_suffix(suffix, mode, alice_or_bob, filenum)

        try:
            data = LabData(data_path, filenum=filenum, suffix=current_suffix)
        except FileNotFoundError:
            ax.text(0.5, 0.5, f"Not Found:\n{str(filenum).zfill(5)}_{current_suffix}.h5", ha="center", va="center", fontsize="small")
            ax.axis("off")
            continue
        freq = data.xpts / 1e9 if data.xpts.max() > 1e6 else data.xpts
        y = data.P_e
        current = data.exp.get("flux_current", 0)
        flux = data.q0.get("flux", np.nan)

        current_settings = copy.deepcopy(global_overrides) if global_overrides else {}
        specific_overrides = fit_overrides.get((filenum, mode), {})
        for param_name, settings in specific_overrides.items():
            if param_name in current_settings:
                current_settings[param_name].update(settings)
            else:
                current_settings[param_name] = settings

        if fit_type == "flattop":
            p_len = pulse_length if pulse_length is not None else 2.0
            result = fit_flattop_spectroscopy(freq, y, pulse_length=p_len, custom_settings=current_settings)
            center = result.params["nu_bs"].value
            center_err = result.params["nu_bs"].stderr or 0.0
            width = result.params["width"].value
            fwhm = result.params["fwhm"].value
        else:
            result = fit_lorentzian_spectroscopy(freq, y, custom_settings=current_settings)
            center = result.params["center"].value
            center_err = result.params["center"].stderr or 0.0
            fwhm = result.params["fwhm"].value
            width = fwhm

        results.append({
            "filenum": filenum, "mode": mode, "current": current, "flux": flux,
            "center": center, "center_err": center_err,
            "width": width, "fwhm": fwhm,
            "fit_result": result, "x_raw": freq, "y_raw": y
        })

        fcolor = to_rgba(c, alpha=0.25)
        ax.plot(freq, y, marker="o", linestyle="", color=c, markerfacecolor=fcolor, markeredgecolor=c, ms=8)
        freq_fine = np.linspace(freq.min(), freq.max(), 1000)
        fit_fine = result.eval(x=freq_fine)
        ax.plot(freq_fine, fit_fine, c=c, linestyle="-")
        ax.axvline(center, linestyle="--", color=c)
        if center_err > 0 and not np.isnan(center_err):
            ax.axvspan(max(freq.min(), center - center_err), min(freq.max(), center + center_err), color=c, alpha=0.18)
        info_text = f"Center = {center:.4f} GHz\nFlux = {flux:.3f} $\\Phi_0$"
        ax.text(0.05, 0.05, info_text, transform=ax.transAxes, fontsize="x-small", verticalalignment="bottom", bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="lightgray"))
        ax.set(xlabel="Frequency (GHz)", ylabel="$P_e$")
        ax.set_title(f"File {filenum}", fontsize="small")

    for idx in range(len(tasks), len(axs)): axs[idx].set_visible(False)
    if fig is None or ax is None:
        sup_str = title if title is not None else f"Spectroscopy ({current_suffix})"
        fig.suptitle(sup_str, y=1.02)
        plt.tight_layout()
    return pd.DataFrame(results), fig

# =============================================================================
# GENERIC RABI ORCHESTRATOR
# =============================================================================
def analyze_rabi(*, filenums, modes, data_path, suffix, pi_guess=2.0, global_overrides=None, fit_overrides=None, fig=None, ax=None, raise_on_failure=True, title=None, alice_or_bob=None, **kwargs):
    """
    Fit and plot Rabi data for one or more (filenum, mode) pairs in a grid.

    See expand_suffix() for how `suffix` templates work; the same templates
    are accepted by analyze_spectroscopy, analyze_t1, analyze_ramsey, and the
    analyze_flattop_* functions.
    """
    if fit_overrides is None: fit_overrides = {}
    tasks = list(zip(filenums, modes))
    n_files = len(tasks)
    ncols = int(np.ceil(np.sqrt(n_files)))
    nrows = int(np.ceil(n_files / ncols)) if ncols > 0 else 1
    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n_files // 5 + 1)
    results = []

    for ii, (filenum, mode) in enumerate(tasks):
        ax, c = axs[ii], colors[ii]
        current_suffix = expand_suffix(suffix, mode, alice_or_bob, filenum)

        try:
            data = LabData(data_path, filenum=filenum, suffix=current_suffix)
        except FileNotFoundError:
            ax.text(0.5, 0.5, f"Not Found:\n{str(filenum).zfill(5)}_{current_suffix}.h5", ha="center", va="center", fontsize="small")
            ax.axis("off")
            continue
        t = data.xpts * 1e6 if data.xpts.max() < 1e-3 else data.xpts
        y = data.P_e
        current = data.exp.get("flux_current", 0)
        flux = data.q0.get("flux", np.nan)
        
        current_settings = copy.deepcopy(global_overrides) if global_overrides else {}
        specific_overrides = fit_overrides.get((filenum, mode), {})
        for param_name, settings in specific_overrides.items():
            if param_name in current_settings: current_settings[param_name].update(settings)
            else: current_settings[param_name] = settings
            
        raw_pi_guess = kwargs.get("pi_time_guess", pi_guess)
        current_pi_guess = raw_pi_guess(data) if callable(raw_pi_guess) else raw_pi_guess
        if current_pi_guess is None:
            current_pi_guess = 0.1
        elif current_pi_guess < 1e-3:
            current_pi_guess = current_pi_guess * 1e6

        try:
            result = fit_rabi(t, y, pi_guess=current_pi_guess, custom_settings=current_settings)
            gbs = result.params["gbs"].value
            gbs_err = result.params["gbs"].stderr or 0.0
            half_period = np.pi / (2 * gbs) if gbs != 0 else np.nan
            # NEW (Dec 2026): pi time = peak of the fitted curve nearest the half period.
            # Half the period is only the peak when the fitted phase is 0 or pi; a
            # distorted trace shifts the phase (cd25 00003_ge_len_rabi_iter2: half
            # period 0.1015 us, real peak ~0.065 us). Ignores the small shift from decay.
            phase = result.params["phase"].value
            phase_err = result.params["phase"].stderr or 0.0
            m = np.round(1 + phase / np.pi)
            pi_time = (m * np.pi - phase) / (2 * gbs) if gbs != 0 else np.nan
            pi_time_err = np.hypot(phase_err / (2 * gbs), pi_time * gbs_err / gbs) if gbs != 0 else 0.0
        except Exception as e:
            print(f"Fit failed for file {filenum}: {e}")
            result = None
            pi_time, pi_time_err, half_period = np.nan, 0.0, np.nan

        # CHANGED (Dec 2026): Rabi frequency from the half period, not from pi_time.
        rabi_freq = 1.0 / (2.0 * half_period) if (half_period and not np.isnan(half_period) and half_period != 0) else np.nan
        results.append({
            "filenum": filenum, "mode": mode, "current": current, "flux": flux,
            "pi_time": pi_time, "pi_time_err": pi_time_err, "rabi_freq": rabi_freq,
            "fit_result": result, "x_raw": t, "y_raw": y,
        })

        fcolor = to_rgba(c, alpha=0.25)
        ax.plot(t, y, marker="o", linestyle="", color=c, markerfacecolor=fcolor, markeredgecolor=c, ms=8, label="Data")
        if result is not None:
            t_fine = np.linspace(t.min(), t.max(), 1000)
            fit_fine = result.eval(t=t_fine)
            try:
                model_err = result.eval_uncertainty(t=t_fine, sigma=1)
                ax.fill_between(t_fine, fit_fine - model_err, fit_fine + model_err, color=c, alpha=0.15)
            except Exception:
                pass
            ax.plot(t_fine, fit_fine, c=c, linestyle="-", label="Fit")
            
        if not np.isnan(pi_time) and t.min() <= pi_time <= t.max():
            ax.axvline(pi_time, linestyle="--", color=c, lw=1.5)
            if pi_time_err > 0 and not np.isnan(pi_time_err):
                ax.axvspan(max(t.min(), pi_time - pi_time_err), min(t.max(), pi_time + pi_time_err), color=c, alpha=0.18)
                
        if mode in ["alice", "bob"]:
            mode_str = f"Buffer ({mode})"
        elif mode is not None and not (isinstance(mode, float) and np.isnan(mode)):
            mode_str = f"Storage {mode}" if mode != 0 else "SNAIL"
        elif "ef" in str(current_suffix):
            mode_str = "Qubit e-f"
        else:
            mode_str = "Qubit g-e"
            
        red_chi2 = getattr(result, "redchi", np.nan) if result else np.nan
        info_lines = [
            rf"$\tau_\pi = {format_err(pi_time, pi_time_err)}\ \mu$s" if pi_time < 1e3 else rf"$\tau_\pi = {pi_time:.3f}$",
        ]
        if not np.isnan(red_chi2):
            info_lines.append(rf"$\chi^2_{{\rm red}} = {red_chi2:.2f}$")
        info_lines.extend([
            rf"Flux = {flux:.3f} $\Phi_0$",
        ])
        info_text = "\n".join(info_lines)
        ax.text(0.95, 0.95, info_text, transform=ax.transAxes, fontsize="x-small", verticalalignment="top", horizontalalignment="right", bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="lightgray"))
        xlbl = kwargs.get("xlabel", "Pulse Length or Amp")
        ax.set(xlabel=xlbl, ylabel="$P_e$")
        ax.set_title(f"File {filenum} ({mode_str} Rabi)", fontsize="small")
        
    for idx in range(len(tasks), len(axs)): axs[idx].set_visible(False)
    if title is not None:
        sup_str = title
    elif any(m in ["alice", "bob"] for _, m in tasks if m):
        sup_str = "Buffer Rabi"
    elif any(m is not None and not (isinstance(m, float) and np.isnan(m)) for _, m in tasks):
        sup_str = f"Rabi ({current_suffix})"
    elif "ef" in str(current_suffix):
        sup_str = "Qubit e-f Rabi"
    else:
        sup_str = "Qubit g-e Rabi"
    fig.suptitle(sup_str, y=1.02, fontsize=16)
    plt.tight_layout()
    return pd.DataFrame(results), fig


def load_bf_channel(file_paths, column_name):
    """
    Loads and concatenates Bluefors logs. 
    Accepts a single file path, a list of file paths, or a glob pattern string.
    """
    if isinstance(file_paths, str):
        file_paths = glob.glob(file_paths) if "*" in file_paths else [file_paths]
    
    dfs = []
    for fp in file_paths:
        try:
            df = pd.read_csv(fp, names=["date_str", "time_str", column_name], header=None)
            df["time"] = pd.to_datetime(df["date_str"] + df["time_str"], format="%d-%m-%y%H:%M:%S", errors="coerce")
            dfs.append(df.dropna(subset=["time"]))
        except Exception as e:
            print(f"⚠️ Warning: Could not load '{fp}': {e}")
            
    if not dfs:
        return None
        
    full_df = pd.concat(dfs, ignore_index=True)
    return full_df.sort_values("time").drop_duplicates(subset=["time"])[["time", column_name]]

# =============================================================================
# ORCHESTRATOR
# =============================================================================
def analyze_bs_heating_population(
    *,
    filenum_pairs,
    heating_modes,
    swap_modes,
    data_path,
    alice_or_bob_heating="alice",
    alice_or_bob_swap="bob",
    startfits=None,
    buffer_freq_override=None,
    plot_individual_rabis=False,
    independent_rabi_scale=False,
    global_overrides=None,
    fit_overrides=None,
    bf_logs=None,  
    fig=None,
    ax=None,
    static_nths=None,
):
    """
    Analyzes SNAIL thermal population via beamsplitter and Rabi measurements.
    Optionally syncs Bluefors log temperature based on h5 file modification time.
    """
    import os
    from datetime import datetime

    if startfits is None:
        startfits = [0] * len(filenum_pairs)
    if fit_overrides is None:
        fit_overrides = {}
    if global_overrides is None:
        global_overrides = {}

    # --- Pre-load Bluefors Log(s) ---
    df_bf = None
    if bf_logs is not None:
        if isinstance(bf_logs, dict):
            for channel_name, file_path in bf_logs.items():
                df_channel = load_bf_channel(file_path, column_name=channel_name)
                if df_bf is None:
                    df_bf = df_channel
                else:
                    df_bf = pd.merge(df_bf, df_channel, on='time', how='outer')
            df_bf = df_bf.sort_values('time').reset_index(drop=True)
        elif isinstance(bf_logs, (str, list)):
            df_bf = load_bf_channel(bf_logs, column_name='mxc_temp')

    tasks = list(zip(filenum_pairs, heating_modes, swap_modes, startfits))
    n = len(tasks)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols)) if ncols > 0 else 1

    if fig is None or ax is None:
        figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axs = np.atleast_1d(ax)
    axs = axs.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"] * (n // 5 + 1)

    results = []
    rabi_figs = []

    # Extract global overrides
    g_bs, g_bs_cold, g_bs_hot, g_sat = _extract_fit_configs(global_overrides)

    for ii, (item, h_mode, s_mode, startfit) in enumerate(tasks):
        ax_main, c = axs[ii], colors[ii]
        suffix = f"heating_{h_mode}_swap_{s_mode}"
        
        # Detect if we have a single pair [7,8] or a group of pairs [[7,8], [9,10]]
        if isinstance(item[0], (int, np.integer)):
            file_groups = [item] 
        else:
            file_groups = item 

        # Use the first pair in the group for dictionary lookups and metadata
        primary_filenums = file_groups[0]
        task_key = tuple(primary_filenums)

        task_override = (
            fit_overrides.get(task_key)
            or fit_overrides.get(primary_filenums[0])
            or fit_overrides.get((h_mode, s_mode), {})
        )
        t_bs, t_bs_cold, t_bs_hot, t_sat = _extract_fit_configs(task_override)

        dataset_sat_settings = _merge_param_dicts(g_sat, t_sat)
        dataset_bs_settings = _merge_param_dicts(g_bs, t_bs)
        dataset_bs_cold = _merge_param_dicts(_merge_param_dicts(g_bs, g_bs_cold), _merge_param_dicts(t_bs, t_bs_cold))
        dataset_bs_hot = _merge_param_dicts(_merge_param_dicts(g_bs, g_bs_hot), _merge_param_dicts(t_bs, t_bs_hot))

        # Combined lists for the saturation fit
        combined_heating_times = []
        combined_nths = []
        combined_rabi_fits_cold = []
        combined_rabi_fits_hot = []
        combined_contrasts_cold = []
        combined_contrasts_hot = []
        
        h5_time = pd.NaT
        buffer_freq = buffer_freq_override

        for g_idx, filenums in enumerate(file_groups):
            try:
                data0 = LabData(data_path, filenum=filenums[0], suffix=suffix)
                data1 = LabData(data_path, filenum=filenums[1], suffix=suffix)
            except FileNotFoundError:
                print(f"Files {filenums} Not Found")
                continue

            # Grab timestamp and buffer freq only from the very first file in the group
            if g_idx == len(file_groups) - 1:
                try:
                    file_path = getattr(data1, 'filepath', os.path.join(data_path, f"{str(filenums[1]).zfill(5)}_{suffix}.h5"))
                    file_timestamp = os.path.getmtime(file_path)
                    h5_time = datetime.fromtimestamp(file_timestamp)
                except Exception as exceptionname:
                    print(exceptionname)

                if buffer_freq_override is None:
                    buffer_freq = data0.q0.get(f"cav_{alice_or_bob_swap}_freq")
                    if buffer_freq is None:
                        print(f"⚠️ Warning (Files {filenums}): 'cav_{alice_or_bob_swap}_freq' not found in config. Using 0 Hz.")
                        buffer_freq = 0

                storage_mode = int(h_mode[1])
                heating_buffer_a_or_b = h_mode[0]
                heating_buffer = 'alice' if heating_buffer_a_or_b == 'a' else 'bob'
                bs_freq = data0.q0.get(f'bs_{heating_buffer}_freqs')[storage_mode]

            heating_times = data0.ypts * 1e6
            time = data0.xpts * 1e6

            if plot_individual_rabis:
                n_sweeps = len(heating_times)
                r_cols = 4
                r_rows = int(np.ceil(n_sweeps / r_cols))
                rabi_fig, rabi_axs = plt.subplots(r_rows, r_cols, figsize=(4 * r_cols, 3 * r_rows))
                rabi_axs = np.atleast_1d(rabi_axs).flatten()
                rabi_fig.suptitle(f"Rabi Sweeps - Files {filenums} (Mode {h_mode})", y=1.02)
            else:
                rabi_fig, rabi_axs = None, None

            for sweep_idx in range(len(heating_times)):
                y0 = data0.P_e[sweep_idx] if hasattr(data0, 'P_e') else data0.I[sweep_idx]
                y1 = data1.P_e[sweep_idx] if hasattr(data1, 'P_e') else data1.I[sweep_idx]

                sweep_override = {}
                if "sweeps" in task_override and sweep_idx in task_override["sweeps"]:
                    sweep_override = task_override["sweeps"][sweep_idx]
                elif (task_key, sweep_idx) in fit_overrides:
                    sweep_override = fit_overrides[(task_key, sweep_idx)]

                sw_bs, sw_cold, sw_hot, _ = _extract_fit_configs(sweep_override)

                final_bs_cold = _merge_param_dicts(_merge_param_dicts(dataset_bs_cold, sw_bs), sw_cold)
                final_bs_hot = _merge_param_dicts(_merge_param_dicts(dataset_bs_hot, sw_bs), sw_hot)

                res0 = fit_bs_contrast(time, y0, startfit, custom_settings=final_bs_cold)
                contrast0 = abs(res0.params["A"].value)
                fixed_gbs = res0.params["gbs"].value

                res1 = fit_bs_contrast(time, y1, startfit, fixed_gbs=fixed_gbs, custom_settings=final_bs_hot)
                contrast1 = abs(res1.params["A"].value)

                combined_rabi_fits_cold.append(res0)
                combined_rabi_fits_hot.append(res1)
                combined_contrasts_cold.append(contrast0)
                combined_contrasts_hot.append(contrast1)

                if plot_individual_rabis and rabi_axs is not None:
                    rax = rabi_axs[sweep_idx]
                    t_fine = np.linspace(time.min(), time.max(), 500)

                    c0 = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
                    c1 = plt.rcParams["axes.prop_cycle"].by_key()["color"][1]

                    fit0 = res0.eval(t=t_fine)
                    rax.plot(time, y0, 'o', color=c0, alpha=0.5, ms=4)
                    rax.plot(t_fine, fit0, '-', color=c0, label=f"Cold C={contrast0:.3f}")

                    fit1 = res1.eval(t=t_fine)
                    if independent_rabi_scale:
                        rax_hot = rax.twinx()
                        rax.tick_params(axis='y', colors=c0)
                        rax_hot.tick_params(axis='y', colors=c1)
                        rax_hot.spines['left'].set_color(c0)
                        rax_hot.spines['right'].set_color(c1)
                    else:
                        rax_hot = rax

                    rax_hot.plot(time, y1, 's', color=c1, alpha=0.5, ms=4)
                    rax_hot.plot(t_fine, fit1, '-', color=c1, label=f"Hot C={contrast1:.3f}")

                    if independent_rabi_scale:
                        y0_ptp = np.ptp(y0) if np.ptp(y0) > 0 else 1
                        rax.set_ylim(np.min(y0) - 0.1 * y0_ptp, np.max(y0) + 0.1 * y0_ptp)
                        y1_ptp = np.ptp(y1) if np.ptp(y1) > 0 else 1
                        rax_hot.set_ylim(np.min(y1) - 0.1 * y1_ptp, np.max(y1) + 0.1 * y1_ptp)
                        lines, labels = rax.get_legend_handles_labels()
                        lines2, labels2 = rax_hot.get_legend_handles_labels()
                        rax_hot.legend(lines + lines2, labels + labels2, fontsize="x-small", loc="best")
                    else:
                        y_all = np.concatenate([y0, y1])
                        y_ptp = np.ptp(y_all) if np.ptp(y_all) > 0 else 1
                        rax.set_ylim(np.min(y_all) - 0.1 * y_ptp, np.max(y_all) + 0.1 * y_ptp)
                        rax.legend(fontsize="x-small", loc="best")

                    rax.set_title(f"t_heat = {heating_times[sweep_idx]:.2f} µs", fontsize="small")

                ratio = contrast1 / contrast0
                temp = temperature_q(buffer_freq, ratio)
                nth = occupation_r(buffer_freq, temp)
                
                combined_heating_times.append(heating_times[sweep_idx])
                combined_nths.append(nth)

            if plot_individual_rabis:
                for idx in range(len(heating_times), len(rabi_axs)):
                    rabi_fig.delaxes(rabi_axs[idx])
                rabi_fig.tight_layout()
                rabi_figs.append(rabi_fig)

        # Skip fitting if no data was found
        if not combined_heating_times:
            ax_main.text(0.5, 0.5, "No Data Found", ha="center", va="center")
            ax_main.axis("off")
            continue

        # --- PERFORM THE COMBINED FIT ---
        combined_heating_times = np.asarray(combined_heating_times)
        combined_nths = np.asarray(combined_nths)
        
        # Sort by heating time in case data files were provided out of order
        sort_idx = np.argsort(combined_heating_times)
        combined_heating_times = combined_heating_times[sort_idx]
        combined_nths = combined_nths[sort_idx]

        if static_nths is not None and static_nths[ii] is not None:
            combined_heating_times = np.r_[0, combined_heating_times]
            combined_nths = np.r_[static_nths[ii], combined_nths]

        res_sat = fit_heating_saturation(combined_heating_times, combined_nths, custom_settings=dataset_sat_settings)
        tau = res_sat.params["tau"].value
        nth_sat = res_sat.params["nth_sat"].value
        

        results.append({
            "filenums": primary_filenums, # Logs under the primary file pair
            "heating_mode": h_mode,
            "swap_mode": s_mode,
            "time": h5_time,
            "tau": tau,
            "nth_sat": nth_sat,
            "buffer_freq": buffer_freq,
            "bs_freq": bs_freq,
            "heating_times": combined_heating_times,
            "nths": combined_nths,
            "contrasts_cold": np.asarray(combined_contrasts_cold)[sort_idx],
            "contrasts_hot": np.asarray(combined_contrasts_hot)[sort_idx],
            "rabi_fits_cold": combined_rabi_fits_cold,
            "rabi_fits_hot": combined_rabi_fits_hot,
            "fit_result": res_sat
        })

        fcolor = to_rgba(c, alpha=0.25)
        ax_main.plot(combined_heating_times, combined_nths, marker="o", linestyle="", color=c,
                     markerfacecolor=fcolor, markeredgecolor=c, ms=8)

        t_fine = np.linspace(combined_heating_times.min(), combined_heating_times.max(), 1000)
        fit_fine = res_sat.eval(t=t_fine)
        ax_main.plot(t_fine, fit_fine, c=c, linestyle="-")

        ax_main.axvline(tau, color="k", linestyle="--", alpha=0.5, label=rf"$\tau$ = {tau:.3f} $\mu$s")
        ax_main.axhline(nth_sat, color="k", linestyle="-.", alpha=0.5, label=rf"$n_{{th}}^{{sat}}$ = {nth_sat:.3f}")

        ax_main.set(xlabel=r"Heating Time ($\mu$s)", ylabel=r"$n_{th}$")
        ax_main.set_title(f"Heated w/ {alice_or_bob_heating.capitalize()}-S{h_mode}", fontsize="small")
        ax_main.legend(fontsize="x-small")

    for idx in range(len(tasks), len(axs)):
        fig.delaxes(axs[idx])

    if fig is None or ax is None:
        fig.suptitle("Beamsplitter Heating Saturation", y=1.02)
        plt.tight_layout()

    df_results = pd.DataFrame(results)

    if bf_logs and not df_results.empty:
        df_results = df_results.sort_values("time")
        for col_name, log_path in bf_logs.items():
            df_chan = load_bf_channel(log_path, col_name)
            if df_chan is not None:

                df_results = pd.merge_asof(
                    df_results,
                    df_chan,
                    on="time",
                    direction="backward",
                    tolerance=pd.Timedelta("1.5minutes")
                )
        df_results = df_results.sort_index()

    if plot_individual_rabis:
        return df_results, fig, rabi_figs

    return df_results, fig, None

# =============================================================================
# Clean API Aliases
# =============================================================================

def analyze_bs_spectroscopy(*args, **kwargs):
    """Alias for Beamsplitter Spectroscopy."""
    kwargs.setdefault('title', "Beamsplitter Spectroscopy")
    return analyze_flattop_spectroscopy(*args, **kwargs)

def analyze_sb_spectroscopy(*args, **kwargs):
    """Alias for Sideband Spectroscopy."""
    kwargs.setdefault('title', "Sideband Spectroscopy")
    kwargs.setdefault('pulse', "sb")
    if kwargs.get('suffix') is None:
        raise ValueError("analyze_sb_spectroscopy needs suffix=... (otherwise it would look for the beamsplitter file name)")
    return analyze_flattop_spectroscopy(*args, **kwargs)

def analyze_transmon_spectroscopy(*args, **kwargs):
    """Alias for Transmon Spectroscopy."""
    kwargs.setdefault('title', "Transmon Spectroscopy")
    kwargs.setdefault('fit_type', "lorentzian")
    return analyze_spectroscopy(*args, **kwargs)

def analyze_cavity_spectroscopy(*args, **kwargs):
    """Alias for Cavity Spectroscopy."""
    kwargs.setdefault('title', "Cavity Spectroscopy")
    kwargs.setdefault('fit_type', "lorentzian")
    return analyze_spectroscopy(*args, **kwargs)

def analyze_bs_rabi(*args, **kwargs):
    """Alias for Beamsplitter Rabi."""
    kwargs.setdefault('title', "Beamsplitter Rabi")
    return analyze_flattop_rabi(*args, **kwargs)

def analyze_sb_rabi(*args, **kwargs):
    """Alias for Sideband Rabi."""
    kwargs.setdefault('title', "Sideband Rabi")
    kwargs.setdefault('pulse', "sb")
    if kwargs.get('suffix') is None or kwargs.get('oldsuffix'):
        raise ValueError("analyze_sb_rabi needs suffix=... and no oldsuffix (otherwise it would look for the beamsplitter file name)")
    return analyze_flattop_rabi(*args, **kwargs)

def analyze_transmon_rabi(*args, **kwargs):
    """Alias for Transmon Rabi."""
    kwargs.setdefault('title', "Transmon Rabi")
    return analyze_rabi(*args, **kwargs)


# =============================================================================
# BEAMSPLITTER RABI: MATRIX PENCIL, FLOQUET ENVELOPE, LU, LU + AMP NOISE
# Moved out of fits_and_plots_Tom_claudefix1.ipynb on 2026-11-03.
# The fit math is copied unchanged from the notebook. Every change is marked
# with a "CHANGED:" comment so it can be checked against the notebook.
#
# Two one-call functions:
#   analyze_bs_mpm(...)   matrix pencil on each trace -> table of terms, fit figure, residual figure
#   analyze_bs_fits(...)  Floquet envelope fit (seeded by MPM), Lu formula fit, and Lu + sigma_g fit
#                         on each trace -> one table, fit figure, residual figure
# =============================================================================
def matrix_pencil_rabi(t, y, num_modes=None, pencil_param=None, max_modes=10):
    """
    Matrix pencil fit of y(t) = sum_k a_k exp(lam_k t), with lam_k = -gamma_k + i*omega_k.
    The constant offset is just one of the poles (lam ~ 0), so num_modes COUNTS it.
    num_modes=None picks the number of poles by BIC (same criterion as the lmfit stage).
    Use this for model order and seeds only; final numbers come from fit_bs_floquet.
    Returns (eval_fit, df): one df row per physical term (a cosine's +/- frequency twins are merged).
    """
    t = np.asarray(t, float).flatten()
    y = np.asarray(y, float).flatten()
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    t, keep = np.unique(t, return_index=True)
    y = y[keep]
    N = len(y)

    # MPM needs a uniform grid. Interpolating is fine here because MPM only seeds the final fit.
    t_u = np.linspace(t[0], t[-1], N)
    y_u = np.interp(t_u, t, y)
    dt = t_u[1] - t_u[0]

    # Hankel matrix -> SVD -> shift invariance -> poles z_k
    L = pencil_param or N // 3
    Y = np.lib.stride_tricks.sliding_window_view(y_u, L + 1)  # Y[i, j] = y[i + j]
    _, s, Vh = np.linalg.svd(Y, full_matrices=False)

    def poles_and_amps(M):
        V = Vh[:M].T
        z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:]).astype(complex)
        lam = np.log(z) / dt
        # amplitudes by linear least squares on the raw (non-interpolated) data
        X = np.exp(np.outer(t - t[0], lam))
        a = np.linalg.lstsq(X, y, rcond=None)[0]
        rss = np.sum((y - np.real(X @ a)) ** 2)
        return lam, a, rss

    # model order: BIC = N ln(RSS/N) + k ln N, with k = 2 real parameters per pole
    # (real exp: rate + amplitude; cosine pair: rate, freq, amplitude, phase)
    if num_modes is None:
        bic = [N * np.log(poles_and_amps(M)[2] / N) + 2 * M * np.log(N) for M in range(1, max_modes + 1)]
        num_modes = int(np.argmin(bic)) + 1
    print(f"MPM num_modes = {num_modes}; singular values / s0:", np.round(s[:10] / s[0], 4))

    lam, a, _ = poles_and_amps(num_modes)
    a = a * np.exp(-lam * t[0])  # refer amplitudes to t = 0

    # one row per physical term; the negative-frequency twin of each cosine is dropped
    T = t[-1] - t[0]
    rows = []
    for k in range(len(lam)):
        f = lam[k].imag / (2 * np.pi)
        if f < 0:
            continue
        if f * T >= 1:
            name = "Cosine"
        elif abs(lam[k].real) * T < 0.1:
            name = "DC Offset"
        elif f == 0:
            name = "Exp"
        else:
            name = "Slow pair"  # < 1 period in the record: really two unresolved real exps
        rows.append(
            {
                "Mode": name,
                "Freq (MHz)": f,
                "Decay (us^-1)": -lam[k].real,  # negative = growing: red flag, num_modes too big
                "Amplitude": (2 if f > 0 else 1) * abs(a[k]),  # cosine amplitude for pairs
                "Phase (rad)": np.angle(a[k]),  # 0 or pi for real terms = sign of the exp
            }
        )
    df_params = pd.DataFrame(rows)

    def eval_fit(t_eval):
        return np.real(np.exp(np.outer(np.asarray(t_eval), lam)) @ a)

    return eval_fit, df_params


def bs_floquet_model(t, p, n_modes=4):
    """Floquet envelope model. CHANGED: was called `model` in the notebook (too generic a name here)."""
    v = p.valuesdict()
    y = v["Pss"] + sum(
        v[f"A{m}"] * np.exp(v[f"lam{m}"] * t) for m in range(1, n_modes + 1)
    )
    Omega = 2.0 * v["gbs"]
    return y + 2.0 * np.exp(-v["Gamma_ab"] * t) * (
        v["Cx"] * np.cos(Omega * t) + v["Cy"] * np.sin(Omega * t)
    )


def guess_gbs(t, y, frac=0.05):
    tu = np.linspace(t[0], t[-1], t.size)
    y = np.interp(tu, t, y)
    t, dt = tu, tu[1] - tu[0]
    w = max(3, int(frac * t.size) | 1)
    d = (y - np.convolve(y, np.ones(w) / w, mode="same"))[w // 2 : y.size - w // 2]
    f = np.fft.rfftfreq(d.size, dt)
    amp = np.abs(np.fft.rfft(d * np.hanning(d.size)))
    amp[0] = 0.0
    return np.pi * f[np.argmax(amp)]


def fit_bs_floquet(t, P, lam0, A0, gbs=None, fix_gbs=False, floor=None, n_shots=None):
    """lam0, A0: seeds for the real exponentials (from MPM), slowest rate first.
    Rates are ordered by construction: lam_m = lam_{m-1} - d_m with d_m >= 0.
    floor: readout floor; if given, imposes Pbar(0) - 2*Cx = floor.
    n_shots: shots per point; if given, residuals are weighted by binomial sigma = sqrt(P(1-P)/n_shots).
    CHANGED: was called `fit` in the notebook. n_shots is new; n_shots=None gives exactly the notebook fit."""
    t, P = np.asarray(t, float), np.asarray(P, float)
    ok = np.isfinite(t) & np.isfinite(P)
    t, P = t[ok], P[ok]
    t, keep = np.unique(t, return_index=True)
    P = P[keep]
    span = t[-1] - t[0]
    head, tail = max(5, t.size // 50), max(5, t.size // 20)
    n_modes = len(lam0)

    p = lmfit.Parameters()
    p.add("lam1", value=lam0[0], max=-1e-9)
    for m in range(2, n_modes + 1):
        p.add(f"d{m}", value=lam0[m - 2] - lam0[m - 1], min=0)  # gap to the previous rate
        p.add(f"lam{m}", expr=f"lam{m - 1} - d{m}")
    for m in range(1, n_modes + 1):
        p.add(f"A{m}", value=A0[m - 1])
    p.add("Cx", value=max(0.25 * np.ptp(P[:head]), 1e-3))
    p.add("Cy", value=0.0)
    p.add("Gamma_ab", value=2.0 / span, min=1e-9)
    p.add("gbs", value=gbs if gbs else guess_gbs(t, P), min=0.0, vary=not fix_gbs)
    A_sum = " + ".join(f"A{m}" for m in range(1, n_modes + 1))
    if floor is None:
        p.add("Pss", value=P[-tail:].mean())
    else:
        p.add("Pss", expr=f"{floor} + 2*Cx - ({A_sum})")  # Pbar(0) - 2Cx = floor

    # CHANGED: optional binomial weights (w = 1 when n_shots is None, same as the notebook)
    Pc = np.clip(P, 0.01, 0.99)
    w = 1 / np.sqrt(Pc * (1 - Pc) / n_shots) if n_shots else 1.0
    res = lmfit.minimize(lambda q, t, y: (bs_floquet_model(t, q, n_modes) - y) * w, p, args=(t, P))
    v = res.params
    lam = np.array([v[f"lam{m}"].value for m in range(1, n_modes + 1)])  # already slowest first
    A = np.array([v[f"A{m}"].value for m in range(1, n_modes + 1)])

    # gap significance: d / stderr < 2 (or no stderr) means those two modes are not resolved
    gap_sig = [
        v[f"d{m}"].value / v[f"d{m}"].stderr if v[f"d{m}"].stderr else 0.0
        for m in range(2, n_modes + 1)
    ]

    # CHANGED: the fidelity formula moved into _bs_fidelity_floquet (same math), so the error propagation uses it too
    Pbar_tbs, contrast_tbs, F_tbs, F_raw = _bs_fidelity_floquet(v.valuesdict(), n_modes)

    return dict(
        Pss=v["Pss"].value,
        lam=lam,
        A=A,
        Gamma_ab=v["Gamma_ab"].value,
        C0=np.hypot(v["Cx"].value, v["Cy"].value),
        theta0=np.arctan2(v["Cy"].value, v["Cx"].value),
        gbs=v["gbs"].value,
        tbs=np.pi / (2.0 * v["gbs"].value),
        floor_check=v["Pss"].value + A.sum() - 2 * v["Cx"].value,  # should match the readout floor
        gap_sig=gap_sig,
        Pbar_tbs=Pbar_tbs,
        contrast_tbs=contrast_tbs,
        F_tbs=F_tbs,
        F_raw=F_raw,
        result=res,
    )


def _bs_fidelity_floquet(u, n_modes):
    """Andre's fidelity from the Floquet envelope fit. u = fit parameter values (params.valuesdict()).
    Returns (Pbar_tbs, contrast_tbs, F_tbs, F_raw)."""
    tbs = np.pi / (2 * u["gbs"])
    Pbar_tbs = u["Pss"] + sum(u[f"A{m}"] * np.exp(u[f"lam{m}"] * tbs) for m in range(1, n_modes + 1))
    contrast_tbs = np.exp(-u["Gamma_ab"] * tbs)

    # Andre's fidelity F = 1/2 (2 sum_m A_m e^{lam_m t} + e^{-Gamma_ab t}) at t = tbs. The sum includes Pss.
    # It assumes ideal readout (Pbar(0) = 1/2). With readout P_meas = a + b P, the population term
    # 2 Pbar(t) becomes (Pbar(t) - a) / (Pbar(0) - a) = 1 + (Pbar(t) - Pbar(0)) / (2 Cx),
    # using Pbar(0) - a = 2 Cx. This equals 1 at t = 0 for any readout, and reduces to 2 Pbar(t) when a = 0, b = 1.
    Pbar0 = u["Pss"] + sum(u[f"A{m}"] for m in range(1, n_modes + 1))
    N_tbs = 1 + (Pbar_tbs - Pbar0) / (2 * u["Cx"])
    F_tbs = 0.5 * (N_tbs + contrast_tbs)
    F_raw = 0.5 * (2 * Pbar_tbs + contrast_tbs)  # Andre's formula on raw P_e, no readout correction
    return Pbar_tbs, contrast_tbs, F_tbs, F_raw


def fidelity_err_stat(F_of_values, params, covar, var_names):
    """1-sigma statistical error on a fidelity, from a fit's covariance matrix.
    F_of_values: function that takes params.valuesdict() and returns F.
    Takes the numerical derivative of F with respect to each free fit parameter, then
    sigma_F^2 = grad . covar . grad. Constrained parameters (lmfit expr) follow automatically.
    This only covers noise in the data. It does NOT cover a wrong model; the fit-window spread does that."""
    if covar is None:
        return np.nan
    p = copy.deepcopy(params)
    F0 = F_of_values(p.valuesdict())
    grad = []
    for name in var_names:
        v0 = p[name].value
        h = 1e-6 * max(abs(v0), 1e-6)
        p[name].value = v0 + h
        if p[name].value == v0:  # sitting on its upper bound: step down instead
            h = -h
            p[name].value = v0 + h
        grad.append((F_of_values(p.valuesdict()) - F0) / h)
        p[name].value = v0
    grad = np.array(grad)
    return float(np.sqrt(grad @ covar @ grad))


def bs_decay_func_gauss(t, A, k1, k2, gbs, B, phase, sigma_g):
    """Lu formula (bs_decay_func_with_phase) plus quasistatic amplitude noise.
    If g is Gaussian-distributed shot to shot (mean gbs, std sigma_g) and frozen within each shot,
    averaging cos(2 g t) over shots gives exp(-2 sigma_g^2 t^2) cos(2 gbs t). Only the contrast term gets it.
    sigma_g is in the same units as gbs (rad/us). sigma_g/gbs = fractional pump-amplitude noise, since g ~ xi."""
    contrast = np.exp(-k2 * t) * np.exp(-2 * sigma_g**2 * t**2)
    return (A / 2) * np.exp(-k1 * t) * (1 + contrast * np.cos(2 * gbs * t + phase)) + B


def fit_rabi_gauss(t, y, lu_params, yerr=None):
    """Fit bs_decay_func_gauss, starting from a finished Lu fit (fit_rabi_with_phase).
    lu_params: the Lu fit's .params. Their values, bounds and fixed/free flags are copied over,
    so if A and B were fixed in the Lu fit they stay fixed here.
    The fit is run from two starts, sigma_g = 0 (exactly the Lu solution) and sigma_g = 5% of g,
    and the one with the lower chi^2 is kept. With sigma_g = 0 the model IS the Lu model, so the
    result can never be worse than the Lu fit; if it is, the fit got stuck and this guards against it."""
    model = Model(bs_decay_func_gauss)
    weights = 1 / np.asarray(yerr) if yerr is not None else None
    best = None
    for start in (0.0, 0.05):
        params = model.make_params()
        for name in ["A", "k1", "k2", "gbs", "B", "phase"]:
            p = lu_params[name]
            params[name].set(value=p.value, min=p.min, max=p.max, vary=p.vary)
        g = abs(lu_params["gbs"].value)
        params["sigma_g"].set(value=start * g, min=0, max=g)  # cap at 100% of g
        res = model.fit(y, params, t=t, weights=weights)
        if best is None or res.chisqr < best.chisqr:
            best = res
    return best


def _bs_fidelity_gauss(k1, k2, sigma_g, gbs):
    """Same as _bs_fidelity, with the extra Gaussian factor on the contrast term."""
    tbs = 0.5 * np.pi / gbs
    return 0.5 * (np.exp(-k1 * tbs) + np.exp(-(k1 + k2) * tbs) * np.exp(-2 * sigma_g**2 * tbs**2))


def analyze_bs_mpm(*, filenums, modes, data_path, alice_or_bob, suffix="bs_{a_or_b}{mode}_rabi", num_modes=None, xlim=None):
    """
    Matrix pencil on each beamsplitter Rabi trace. Same fit and legend as the notebook's MPM cells.

    filenums, modes: one entry per trace, e.g. filenums=[20, 25], modes=[1, 2]
    num_modes: None = chosen by BIC per trace; an int forces it (it counts the DC offset)
    xlim: e.g. (0, 30) to zoom in on the first oscillations; None = whole trace
    Returns (df, fig, fig_res): df has one row per MPM term, fig has data + MPM curve,
    fig_res has data - MPM curve (structure there means the MPM is missing a term).
    CHANGED vs notebook: the lmfit comparison is gone from here (it lives in analyze_bs_fits),
    the legend shows the real number of terms instead of "None modes", and there is a residual figure.
    """
    tasks = list(zip(filenums, modes))
    ncols = int(np.ceil(np.sqrt(len(tasks))))
    nrows = int(np.ceil(len(tasks) / ncols))
    figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    fig_res, axs_res = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axs, axs_res = axs.flatten(), axs_res.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    all_dfs = []

    for ii, (filenum, mode) in enumerate(tasks):
        data = LabData(data_path, filenum=filenum, suffix=expand_suffix(suffix, mode, alice_or_bob, filenum))
        time = np.asarray(data.xpts, float).flatten() * 1e6
        if "P_e" in data.data_dict:
            y, ylabel = np.asarray(data.P_e, float).flatten(), r"$P_e$"
        else:
            y, ylabel = np.asarray(data.avgi, float).flatten(), "I"
        valid = ~np.isnan(y)
        time, y = time[valid], y[valid]
        time, unique_indices = np.unique(time, return_index=True)
        y = y[unique_indices]
        pair = f"{alice_or_bob[0]}{mode}"

        eval_fit, df_params = matrix_pencil_rabi(time, y, num_modes=num_modes)
        df_params.insert(0, "FileNum", filenum)
        df_params.insert(1, "BS pair", pair)
        all_dfs.append(df_params)

        # panel title: pick out the base decay (k1), the Rabi cosine (k1 + k2), and a heating term, as in the notebook.
        # The full list of terms is in the returned table.
        actual_modes = df_params[df_params["Mode"] != "DC Offset"].sort_values(by="Amplitude", ascending=False)
        parts = []
        labeled = set()
        gamma_base = 0
        base = actual_modes[(actual_modes["Freq (MHz)"] < 0.01) & (np.abs(actual_modes["Phase (rad)"]) < np.pi / 2)]
        if len(base) > 0:
            gamma_base = base.iloc[0]["Decay (us^-1)"]
            T1_mpm = 1 / gamma_base if gamma_base > 1e-6 else np.inf
            parts.append(f"$k_1$={gamma_base:.4f} ($T_1\\approx${T1_mpm:.1f} $\\mu s$)")
            labeled.add(base.iloc[0].name)
        rabi = actual_modes[actual_modes["Freq (MHz)"] > 0.05]
        if len(rabi) > 0:
            gamma_rabi = rabi.iloc[0]["Decay (us^-1)"]
            f_rabi = rabi.iloc[0]["Freq (MHz)"]
            k2_mpm = gamma_rabi - gamma_base
            T2_mpm = 1 / k2_mpm if k2_mpm > 1e-6 else np.inf
            pi_time_mpm = 1 / (2 * f_rabi) if f_rabi > 1e-6 else np.inf
            fid_mpm = 0.5 * (np.exp(-gamma_base * pi_time_mpm) + np.exp(-gamma_rabi * pi_time_mpm))
            parts.append(f"$k_2$={k2_mpm:.4f} ($T_\\phi\\approx${T2_mpm:.1f} $\\mu s$)")
            parts.append(f"$f_{{rabi}}$={f_rabi:.4f} MHz")
            parts.append(f"F$\\approx${fid_mpm:.4f}")
            labeled.add(rabi.iloc[0].name)
        heat = actual_modes[(actual_modes["Freq (MHz)"] < 0.01) & (np.abs(actual_modes["Phase (rad)"]) > np.pi / 2)]
        if len(heat) > 0:
            gamma_heat = heat.iloc[0]["Decay (us^-1)"]
            Theat_mpm = 1 / gamma_heat if gamma_heat > 1e-6 else np.inf
            parts.append(f"$k_{{heat}}$={gamma_heat:.4f} ($T_{{heat}}\\approx${Theat_mpm:.1f} $\\mu s$)")
            labeled.add(heat.iloc[0].name)
        n_other = 0
        if len(actual_modes) > 0:
            max_amp = actual_modes["Amplitude"].max()
            n_other = sum(idx not in labeled and row["Amplitude"] > 0.05 * max_amp for idx, row in actual_modes.iterrows())
        title = f"File {filenum} ({pair}), {len(df_params)} MPM terms" + (f", {n_other} more big term{'s' if n_other > 1 else ''} in table" if n_other else "")
        title += "\n" + "   ".join(parts[:2]) + "\n" + "   ".join(parts[2:])

        c = colors[ii % len(colors)]
        ax = axs[ii]
        ax.plot(time, y, "o", color=c, markerfacecolor=to_rgba(c, 0.25), markeredgecolor=c, ms=8, label="data")
        time_fine = np.linspace(time[0], time[-1], 1000)
        ax.plot(time_fine, eval_fit(time_fine), c="black", lw=2.5, label="MPM fit")
        ax.set(xlabel=r"t ($\mu s$)", ylabel=ylabel, xlim=xlim)
        ax.set_title(title, fontsize="small")

        ax = axs_res[ii]
        resid = y - eval_fit(time)
        ax.plot(time, resid, ".", color=c)
        ax.axhline(0, color="0.5", lw=1)
        ax.set(xlabel=r"t ($\mu s$)", ylabel=f"{ylabel} - MPM", xlim=xlim)
        ax.set_title(f"File {filenum} ({pair}), rms = {np.sqrt(np.mean(resid**2)):.4f}", fontsize="small")

    for idx in range(len(tasks), len(axs)):
        axs[idx].set_visible(False)
        axs_res[idx].set_visible(False)
    fig.suptitle(f"{alice_or_bob.capitalize()} BS Rabi, matrix pencil")
    fig.tight_layout()
    # one legend for the whole figure, below the panels, so nothing covers the data
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2)
    fig_res.suptitle(f"{alice_or_bob.capitalize()} BS Rabi, matrix pencil residuals")
    fig_res.tight_layout()
    return pd.concat(all_dfs, ignore_index=True), fig, fig_res


def analyze_bs_fits(*, filenums, modes, data_path, alice_or_bob, suffix="bs_{a_or_b}{mode}_rabi",
                    num_modes=None, n_env=None, floor=None, n_shots=None, lu_settings=None, xlim=None,
                    windows=(25, 50, 100, 200)):
    """
    Three fits on each beamsplitter Rabi trace, side by side:
      Floquet envelope fit (seeded by matrix pencil; black)   -> F_tbs, F_raw
      Lu formula fit, fit_rabi_with_phase (red dashed)         -> F_lu
      Lu formula + quasistatic amp noise sigma_g (blue dotted) -> F_gauss, sigma_g

    num_modes: MPM model order (None = BIC). Only used to seed the Floquet fit.
    n_env: number of exps in the Floquet fit (None = pick 1..3 by BIC; an extra exp must lower BIC by > 6)
    floor: readout floor for the Floquet fit (None = free)
    n_shots: shots per point. If given, all three fits are weighted by sqrt(P(1-P)/n_shots),
             so reduced chi^2 ~ 1 means shot-noise limited. If None, fits are unweighted and
             reduced chi^2 is only good for comparing the three fits on the same trace.
    lu_settings: extra settings for the Lu fit, e.g. {"A": {"value": 1, "vary": False}}.
             Whatever is fixed in the Lu fit is also fixed in the Lu + sigma_g fit.
    xlim: e.g. (0, 30) to zoom in on the first oscillations; None = whole trace
    windows: fit windows in us for the error bars. Every fit is redone on t <= each window, and
             the Floquet fit is also redone with the other number of exps. None = skip (faster).

    Error bars, for each of F_tbs, F_lu, F_gauss:
      <F>_err_stat:   from the fit covariance (noise only; assumes the model is right)
      <F>_err_window: half the range of F over the fit windows (and over n_env, for Floquet).
                      If the model is wrong or the rates change during the trace, this is big.
      F_by_window: the individual F values behind <F>_err_window, so you can check them.

    Returns (df, fig, fig_res). df has one row per trace. The last columns (t, y, floquet, lu, gauss,
    F_by_window) hold the data and fit objects for follow-up plots; drop them before displaying:
        display(df.drop(columns=["t", "y", "floquet", "lu", "gauss", "F_by_window"]))
    """
    lu_settings = lu_settings or {}
    tasks = list(zip(filenums, modes))
    ncols = int(np.ceil(np.sqrt(len(tasks))))
    nrows = int(np.ceil(len(tasks) / ncols))
    figsize = np.array(plt.rcParams["figure.figsize"]) * np.array([ncols, nrows])
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    fig_res, axs_res = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axs, axs_res = axs.flatten(), axs_res.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    rows = []

    for ii, (filenum, mode) in enumerate(tasks):
        data = LabData(data_path, filenum=filenum, suffix=expand_suffix(suffix, mode, alice_or_bob, filenum))
        time = np.asarray(data.xpts, float).flatten() * 1e6
        if "P_e" in data.data_dict:
            y, ylabel = np.asarray(data.P_e, float).flatten(), r"$P_e$"
        else:
            y, ylabel = np.asarray(data.avgi, float).flatten(), "I"
        # CHANGED: NaNs and duplicate times are removed once here, so all three fits see the same points
        valid = ~np.isnan(y)
        time, y = time[valid], y[valid]
        time, unique_indices = np.unique(time, return_index=True)
        y = y[unique_indices]
        pair = f"{alice_or_bob[0]}{mode}"

        # seed the fringe with the strongest MPM cosine
        _, df_mpm = matrix_pencil_rabi(time, y, num_modes=num_modes)
        osc = df_mpm[df_mpm["Mode"] == "Cosine"].sort_values("Amplitude", ascending=False)
        gbs_guess = np.pi * osc["Freq (MHz)"].iloc[0] if len(osc) else None

        # seeds (rate, signed amplitude) for the real exps, biggest first. A slow pair is
        # two unresolved exps, so it becomes two seeds on either side of its rate.
        ex = df_mpm[df_mpm["Mode"].isin(["Exp", "Slow pair"])]
        ex = ex[ex["Amplitude"] > 0.02 * df_mpm["Amplitude"].max()]
        seeds = []
        for _, row in ex.sort_values("Amplitude", ascending=False).iterrows():
            g, A = row["Decay (us^-1)"], row["Amplitude"] * np.cos(row["Phase (rad)"])
            seeds += [(0.5 * g, A / 2), (1.5 * g, A / 2)] if row["Mode"] == "Slow pair" else [(g, A)]
        if not seeds:
            seeds = [(1.0 / (time[-1] - time[0]), 0.1)]

        # Floquet envelope fit: try 1..3 exps; an extra exp has to lower the BIC by more than 6 to be kept
        tries = [n_env] if n_env else range(1, min(len(seeds), 3) + 1)
        r = None
        for n in tries:
            s_n = sorted(seeds[:n])  # slowest rate first
            r_n = fit_bs_floquet(time, y, lam0=[-g for g, _ in s_n], A0=[A for _, A in s_n],
                                 gbs=gbs_guess, floor=floor, n_shots=n_shots)
            if r is None or r_n["result"].bic < r["result"].bic - 6:
                r = r_n
        n_used = len(r["lam"])

        # Lu formula fit. Its contrast decays as exp(-(k1+k2) t), so the fidelity uses k1 + k2 (_bs_fidelity)
        yc = np.clip(y, 0.01, 0.99)
        sigma = np.sqrt(yc * (1 - yc) / n_shots) if n_shots else None  # same weights as the Floquet fit
        lu = fit_rabi_with_phase(time, y, pi_guess=2.0,
                                 custom_settings={"gbs": {"value": gbs_guess or r["gbs"]}, **lu_settings}, yerr=sigma)
        u_lu = lu.params.valuesdict()
        # CHANGED: Lu F computed with _bs_fidelity_gauss at sigma_g = 0. Same formula as _bs_fidelity, but in
        # float64 numpy; _bs_fidelity is jax float32, which is too coarse for the numerical derivative below.
        F_lu = _bs_fidelity_gauss(u_lu["k1"], u_lu["k2"], 0.0, abs(u_lu["gbs"]))

        # Lu + sigma_g, started from the Lu fit
        gauss = fit_rabi_gauss(time, y, lu.params, yerr=sigma)
        u_g = gauss.params.valuesdict()
        F_gauss = _bs_fidelity_gauss(u_g["k1"], u_g["k2"], u_g["sigma_g"], abs(u_g["gbs"]))

        # statistical error bars: fit covariance pushed through each F formula
        F_tbs_err_stat = fidelity_err_stat(lambda u: _bs_fidelity_floquet(u, n_used)[2], r["result"].params,
                                           r["result"].covar, r["result"].var_names)
        F_lu_err_stat = fidelity_err_stat(lambda u: _bs_fidelity_gauss(u["k1"], u["k2"], 0.0, abs(u["gbs"])),
                                          lu.params, lu.covar, lu.var_names)
        F_gauss_err_stat = fidelity_err_stat(lambda u: _bs_fidelity_gauss(u["k1"], u["k2"], u["sigma_g"], abs(u["gbs"])),
                                             gauss.params, gauss.covar, gauss.var_names)

        # window error bars: redo all three fits on t <= each window, same seeds and settings
        F_by_window = {"full": (r["F_tbs"], F_lu, F_gauss)}
        s_used = sorted(seeds[:n_used])
        for Tw in (windows or []):
            m = time <= Tw
            if m.sum() < 20 or Tw >= time.max():
                continue
            tw, yw = time[m], y[m]
            sw = sigma[m] if sigma is not None else None
            rw = fit_bs_floquet(tw, yw, lam0=[-g for g, _ in s_used], A0=[A for _, A in s_used],
                                gbs=gbs_guess, floor=floor, n_shots=n_shots)
            luw = fit_rabi_with_phase(tw, yw, pi_guess=2.0,
                                      custom_settings={"gbs": {"value": gbs_guess or r["gbs"]}, **lu_settings}, yerr=sw)
            gw = fit_rabi_gauss(tw, yw, luw.params, yerr=sw)
            uw, ugw = luw.params.valuesdict(), gw.params.valuesdict()
            F_by_window[f"t<={Tw}"] = (
                rw["F_tbs"],
                _bs_fidelity_gauss(uw["k1"], uw["k2"], 0.0, abs(uw["gbs"])),
                _bs_fidelity_gauss(ugw["k1"], ugw["k2"], ugw["sigma_g"], abs(ugw["gbs"])),
            )
        # Floquet only: the other number of exps on the full trace (if there are seeds for it)
        n_alt = 2 if n_used == 1 else 1
        if windows and len(seeds) >= n_alt:
            s_alt = sorted(seeds[:n_alt])
            r_alt = fit_bs_floquet(time, y, lam0=[-g for g, _ in s_alt], A0=[A for _, A in s_alt],
                                   gbs=gbs_guess, floor=floor, n_shots=n_shots)
            F_by_window[f"full, n_env={n_alt}"] = (r_alt["F_tbs"], np.nan, np.nan)
        F_win = np.array(list(F_by_window.values()), float)
        F_tbs_err_window, F_lu_err_window, F_gauss_err_window = (np.nanmax(F_win, 0) - np.nanmin(F_win, 0)) / 2

        # fit panel
        tf = np.linspace(time.min(), time.max(), 1000)
        Pbar = r["Pss"] + sum(A * np.exp(l * tf) for A, l in zip(r["A"], r["lam"]))
        C = 2 * r["C0"] * np.exp(-r["Gamma_ab"] * tf)
        c = colors[ii % len(colors)]
        ax = axs[ii]
        ax.plot(time, y, "o", ms=7, color=c, markerfacecolor=to_rgba(c, 0.25), markeredgecolor=c, label="data")
        ax.plot(tf, bs_floquet_model(tf, r["result"].params, n_used), "k-", lw=2, label="Floquet envelope fit")
        ax.plot(tf, lu.eval(t=tf), "r--", lw=1.5, label="Lu formula fit")
        ax.plot(tf, gauss.eval(t=tf), "b:", lw=1.5, label=r"Lu + $\sigma_g$ fit")
        ax.plot(tf, Pbar, "--", color="0.35", lw=1.5, label=r"$\bar{P}(t)$")
        ax.plot(tf, Pbar + C, ":", color="0.35", lw=1.2)
        ax.plot(tf, Pbar - C, ":", color="0.35", lw=1.2, label=r"$\bar{P} \pm \mathcal{C}$")
        ax.set(xlabel=r"t ($\mu s$)", ylabel=ylabel, xlim=xlim)
        # numbers go in the panel title so they never cover the data; line styles are in one figure legend
        ax.set_title(
            f"File {filenum} ({pair})   $g_{{bs}}/\\pi$={r['gbs'] / np.pi:.4f} MHz   $t_{{bs}}$={r['tbs']:.3f} $\\mu s$\n"
            f"$\\Gamma_{{\\alpha\\beta}}$={r['Gamma_ab']:.4f}   $\\lambda_1$={r['lam'][0]:+.4f}   "
            f"$\\sigma_g/g$={100 * u_g['sigma_g'] / abs(u_g['gbs']):.1f}$\\%$\n"
            f"F = {r['F_tbs']:.4f} (Floquet), {F_lu:.4f} (Lu), {F_gauss:.4f} (Lu+$\\sigma_g$)",
            fontsize="small",
        )

        # residual panel: structure here means a wrong model or a bad minimum.
        # A Gaussian envelope starts flat and an exponential starts with a slope, so look at early times.
        ax = axs_res[ii]
        # Lu is drawn as open red circles under the small blue Lu + sigma_g dots: when sigma_g = 0 the two
        # residuals are identical, and you see a blue dot inside a red ring
        ax.plot(time, y - bs_floquet_model(time, r["result"].params, n_used), "k.", ms=3, label="Floquet")
        ax.plot(time, y - lu.eval(t=time), "o", ms=5, mfc="none", mec="r", mew=0.8, label="Lu")
        ax.plot(time, y - gauss.eval(t=time), ".", ms=3, color="b", label=r"Lu + $\sigma_g$")
        ax.axhline(0, color="0.5", lw=1)
        ax.set(xlabel=r"t ($\mu s$)", ylabel=f"{ylabel} residual", xlim=xlim)
        ax.set_title(f"File {filenum} ({pair})   redchi: Floquet {r['result'].redchi:.3g}, "
                     f"Lu {lu.redchi:.3g}, Lu+$\\sigma_g$ {gauss.redchi:.3g}", fontsize="small")

        rows.append(dict(
            FileNum=filenum,
            pair=pair,
            n_env=n_used,
            gbs_over_2pi_MHz=r["gbs"] / (2 * np.pi),  # CHANGED: column was "gbs" in the notebook; same number
            tbs_us=r["tbs"],
            Gamma_ab=r["Gamma_ab"],
            **{f"A{m + 1}": A for m, A in enumerate(r["A"])},
            **{f"lam{m + 1}": l for m, l in enumerate(r["lam"])},
            C0=r["C0"],
            theta0=r["theta0"],
            Pss=r["Pss"],
            floor_check=r["floor_check"],
            gap_sig=np.round(r["gap_sig"], 1),
            Pbar_tbs=r["Pbar_tbs"],
            contrast_tbs=r["contrast_tbs"],
            F_tbs=r["F_tbs"],
            F_tbs_err_stat=F_tbs_err_stat,
            F_tbs_err_window=F_tbs_err_window,
            F_raw=r["F_raw"],
            F_lu=F_lu,
            F_lu_err_stat=F_lu_err_stat,
            F_lu_err_window=F_lu_err_window,
            F_gauss=F_gauss,
            F_gauss_err_stat=F_gauss_err_stat,
            F_gauss_err_window=F_gauss_err_window,
            k1_lu=u_lu["k1"],
            k2_lu=u_lu["k2"],
            k1_gauss=u_g["k1"],
            k2_gauss=u_g["k2"],
            sigma_g=u_g["sigma_g"],
            sigma_g_err=gauss.params["sigma_g"].stderr,  # huge or None when sigma_g sits at 0: nothing detected
            sigma_g_over_g=u_g["sigma_g"] / abs(u_g["gbs"]),
            redchi=r["result"].redchi,
            redchi_lu=lu.redchi,
            redchi_gauss=gauss.redchi,
            bic=r["result"].bic,
            t=time, y=y, floquet=r, lu=lu, gauss=gauss, F_by_window=F_by_window,
        ))

    for idx in range(len(tasks), len(axs)):
        axs[idx].set_visible(False)
        axs_res[idx].set_visible(False)
    fig.suptitle(f"{alice_or_bob.capitalize()} BS Rabi: Floquet envelope vs Lu vs Lu + amp noise")
    fig.tight_layout()
    fig_res.suptitle(f"{alice_or_bob.capitalize()} BS Rabi residuals")
    fig_res.tight_layout()
    # one legend per figure, below the panels, so nothing covers the data
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=6)
    fig_res.legend(*axs_res[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3)
    return pd.DataFrame(rows), fig, fig_res


def plot_bs_fidelities(df):
    """F at t_bs from the three fits of analyze_bs_fits, one column of points per BS pair.
    df: one analyze_bs_fits table, or several joined with pd.concat([df_a, df_b], ignore_index=True).
    Error bar = sqrt(err_stat^2 + err_window^2). Both parts are columns in df.
    Returns fig."""
    x = np.arange(len(df))
    fig, ax = plt.subplots()
    for dx, col, fmt, mfc, label in [
        (-0.15, "F_tbs", "ko", None, "Floquet (Andre's F, readout-corrected)"),
        (0.0, "F_lu", "rs", "none", "Lu"),
        (0.15, "F_gauss", "b^", None, r"Lu + $\sigma_g$"),
    ]:
        err = np.hypot(df[f"{col}_err_stat"].astype(float), df[f"{col}_err_window"].astype(float))
        ax.errorbar(x + dx, df[col], yerr=err, fmt=fmt, mfc=mfc, capsize=3, label=label)
    ax.set_xticks(x, df["pair"])
    ax.set(xlabel="BS pair", ylabel=r"F at $t_{bs}$")
    ax.legend()
    return fig


def analyze_bs_error_budget(*, modes, pairs, driven=None, t2_type="ramsey", title="",
                            tier_labels=("Static decoherence", "Pump on, detuned", "Total BS decoherence"),
                            loss_label="Photon loss", dephasing_label="Dephasing"):
    """
    Beamsplitter error budget for several pairs: static vs drive-induced vs swap-specific.

    modes  : undriven coherences of every mode, us. Measure once, reused by every pair.
             Give either T2 or Tphi (pure dephasing time) per mode.
             {"Bob": {"T1": 400, "T2": 460}, "S3": {"T1": 500, "Tphi": 1000}, ...}
    pairs  : one entry per beamsplitter. t_bs in us, fitted Lu/Yao rates in 1/us.
             {"Bob-S3": {"modes": ("Bob", "S3"), "t_bs": 2.0, "kappa_1": ..., "kappa_phi": ...}, ...}
    driven : optional. Coherences of the pair's two modes with THAT pair's pump on but
             detuned (no swap), us. Keyed by pair name; pairs left out get no middle bar.
             {"Bob-S3": {"Bob": {"T1": ..., "T2": ...}, "S3": {"T1": ..., "T2": ...}}, ...}
    t2_type: "ramsey" or "echo". Ramsey includes slow noise the swap suppresses,
             so a Ramsey-based static bar is an upper bound on static error (printed as a reminder).
    tier_labels, loss_label, dephasing_label: legend text, change freely for papers/talks.

    Predicted BS rates from mode coherences are averages over the pair's two modes:
      kappa_1   = mean(1/T1)
      kappa_phi = mean(1/T2 - 1/(2 T1))      (pure dephasing)
    Infidelity, Lu form: 1 - F = 1 - 0.5*[exp(-k1 t) + exp(-(k1+kphi) t)],
    split into loss ~ k1*t and dephasing ~ kphi*t/2 (first order).

    Returns (df, fig, ax). One df row per (pair, tier); infidelities are fractions, plot is in %.
    """
    tier_names = ["static", "pump on, detuned", "beamsplitter fit"]

    rows = []
    for pair, p in pairs.items():
        t = p["t_bs"]
        sources = [{m: modes[m] for m in p["modes"]},
                   driven.get(pair) if driven is not None else None,
                   None]
        for tier, src in zip(tier_names, sources):
            if tier == "beamsplitter fit":
                if p.get("kappa_1") is None or p.get("kappa_phi") is None:
                    continue  # no fit yet: show the static prediction only
                k1, kphi = p["kappa_1"], p["kappa_phi"]
            elif src is None:
                continue  # no detuned-pump data for this pair
            else:
                k1 = np.mean([1 / m["T1"] for m in src.values()])
                # pure dephasing: given directly as Tphi, or from T2 via 1/T2 - 1/(2 T1)
                kphi = np.mean([1 / m["Tphi"] if "Tphi" in m else 1 / m["T2"] - 1 / (2 * m["T1"])
                                for m in src.values()])
            F = 0.5 * (np.exp(-k1 * t) + np.exp(-(k1 + kphi) * t))
            rows.append({"pair": pair, "tier": tier, "t_bs (us)": t,
                         "kappa_1 (1/us)": k1, "kappa_phi (1/us)": kphi,
                         "loss err": k1 * t, "dephasing err": kphi * t / 2, "1-F": 1 - F})
    df = pd.DataFrame(rows)

    # excess over the static prediction, per pair
    static_err = df[df["tier"] == "static"].set_index("pair")["1-F"]
    df["excess over static"] = df["1-F"] - df["pair"].map(static_err)

    # grouped bars: one group per pair, one bar per measured tier (color), bars in a
    # group touch; dark part = loss, light part on top = dephasing.
    # Okabe-Ito colors (colorblind-safe); light = same color blended toward white (opaque)
    # blue / reddish purple / orange: well separated from each other
    colors = ["#0072B2", "#CC79A7", "#E69F00"]
    light = lambda c: tuple(1 - (1 - np.array(to_rgb(c))) * 0.45)
    fig, ax = plt.subplots()
    pair_names = list(pairs)
    x = np.arange(len(pair_names))
    width = 0.3
    for j, pair in enumerate(pair_names):
        d = df[df["pair"] == pair].reset_index(drop=True)
        for i, r in d.iterrows():
            xi = x[j] + (i - (len(d) - 1) / 2) * width
            color = colors[tier_names.index(r["tier"])]
            ax.bar(xi, r["loss err"] * 100, width, color=color)
            ax.bar(xi, r["dephasing err"] * 100, width, bottom=r["loss err"] * 100,
                   color=light(color))
    ax.set_xlim(-0.6, len(pair_names) - 0.4)  # keeps bar width sane with few pairs
    # x labels: storage mode under each pair, buffer name once under its group of pairs
    # (written per pair, "Alice S1  Alice S2 ...", they collide at paper font sizes)
    buffers = [pairs[p]["modes"][0] for p in pair_names]
    ax.set_xticks(x)
    ax.set_xticklabels([pairs[p]["modes"][1] for p in pair_names])
    group_names = list(dict.fromkeys(buffers))  # unique buffers, in order
    group_centers = [np.mean([xi for xi, b in zip(x, buffers) if b == g]) for g in group_names]
    ax.set_xticks(group_centers, group_names, minor=True)
    ax.xaxis.remove_overlapping_locs = False  # else a group label landing on a pair's tick is dropped
    ax.tick_params(axis="x", which="minor", length=0, pad=1.6 * plt.rcParams["font.size"])
    ax.set_ylabel("Swap infidelity (%)")
    ax.set_title(title)
    # two legend boxes. Left: what each color is (only the tiers that actually appear).
    # Right: the shading key, which applies to every color (dark = loss, light = dephasing).
    present = [i for i, t in enumerate(tier_names) if t in set(df["tier"])]
    # fontsize="small" = one step below the axis-label size, whatever font.size is set to
    ax.margins(y=0.4)  # headroom so the legends sit above the bars
    color_legend = ax.legend([Patch(color=colors[i]) for i in present],
                             [tier_labels[i] for i in present], loc="upper left",
                             fontsize="small")
    ax.add_artist(color_legend)  # keep this box when the second legend is drawn
    ax.legend([tuple(Patch(color=colors[i]) for i in present),
               tuple(Patch(color=light(colors[i])) for i in present)],
              [loss_label, dephasing_label], loc="upper right", fontsize="small",
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})

    if t2_type == "ramsey":
        print("Note: static bars use Ramsey T2, so the static dephasing is an upper bound "
              "(the swap suppresses slow noise that Ramsey picks up).")

    return df, fig, ax
#!/usr/bin/env python
# coding: utf-8
"""
The following code can be used to simulate the dynamics of all-fiber ultrafast lasers. The simulation has the 
scale of ps in time, THz in frequency & fiber length in Km.

Propagation in fiber is simulated using the extended Nonlinear Schrodinger Equation which is solved with a finite-difference scheme,
specifically, RK4 in the Interaction Picture Method with the Nonlinear Operator in the Fourier Domain. Adaptive stepsize scheme is 
implemented using the Conserved Quantity Error Method.
for ref read: 
1) Johan Hult, "A Fourth-Order Runge–Kutta in the Interaction Picture Method for Simulating Supercontinuum Generation in Optical Fibers," J. Lightwave Technol. 25, 3770-3775 (2007)
2) Alexander M. Heidt, "Efficient Adaptive Step Size Method for the Simulation of Supercontinuum Generation in Optical Fibers," J. Lightwave Technol. 27, 3984-3991 (2009)
3) A. A. Rieznik, A. M. Heidt, P. G. Konig, V. A. Bettachini and D. F. Grosz, "Optimum Integration Procedures for Supercontinuum Simulation," in IEEE Photonics Journal, vol. 4, no. 2, pp. 552-560, April 2012, doi: 10.1109/JPHOT.2012.2188281.

Support for the NOLM based figure-8 laser structure is provided with a specialised function of the same name.
The code is still a work in progress with plans of adding support for NALM & NAbLM based lasers and functions 
relating to further analysis of the outputs of the simulation.

This code was written as part of my Master's Research Project at the Defence Institute of Advanced Technology (DIAT), Pune-India
for my degree in Applied Physics-Photonics.

"""

# In[1]:


from time import time
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import TextIO, Callable, List, Optional
from scipy.constants import pi, h, c
import matplotlib.pyplot as plt
from matplotlib import cm, ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend import LineCollection
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import rcParams
import tqdm

c = c/1000         #nm/ps

# In[2]:


import numpy as np

xp = np

from scipy.fft import fft as _fft
from scipy.fft import ifft as _ifft
from scipy.fft import fftshift as _fftshift
from scipy.fft import fftfreq as _fftfreq

fft = _fft
ifft = _ifft
fftshift = _fftshift
fftfreq = _fftfreq


# In[3]:


def gpu():
    """
    Function for intialising CuPy backend
    """
    global xp, fft, ifft, fftshift, fftfreq

    import cupy as cp
    import cupyx.scipy.fft as cufft

    xp = cp
    fft = cufft.fft
    ifft = cufft.ifft
    fftshift = cufft.fftshift
    fftfreq = cufft.fftfreq

    print("GPU backend enabled (CuPy)")


# In[4]:


def cpu():
    """
    Function for intialising NumPy backend
    NOTE: If no backend is specified then the default backend intialised is Numpy and SciPy
    """
    global xp, fft, ifft, fftshift, fftfreq

    import numpy as np
    from scipy.fft import fft as _fft
    from scipy.fft import ifft as _ifft
    from scipy.fft import fftshift as _fftshift
    from scipy.fft import fftfreq as _fftfreq

    xp = np
    fft = _fft
    ifft = _ifft
    fftshift = _fftshift
    fftfreq = _fftfreq

    print("CPU backend enabled (NumPy)")


# In[5]:


def to_cpu(arr):
    """
    Parameters
    ----------
    arr : CuPy Array

    Returns
    -------
    TYPE : NumPy Array
        This function saves any array stored in the GPU to the CPU.
        Returns the same array back as input if the input was already stored in CPU.
    """
    try:
        import cupy
        if isinstance(arr, cupy.ndarray):
            return cupy.asnumpy(arr)
    except:
        pass
    return arr


# In[6]:


class Experiment:
    """
    This class is to be used to save output pulse arrays, plots and animations generated using the code in a
    folder of choice. One can (and should) freely modify the file path and naming convention in the __init__ function
    according to their convenience.
    """
    def __init__(self, gain_typ, gain_val, Psat_dBm_val, BPF_val, base_dir= r"D:\Your\File\Path", name=None):
        """
        Parameters
        ----------
        gain_typ : str
            Gain fiber type eg: Erbium, Ytterbium etc.
        gain_val : float
            Gain Value of the gain fiber
        Psat_dBm_val : float
            Pump Power to the gain fiber
        BPF_val : TYPE
            Bandpass filter width in nm
        base_dir : TYPE, optional
            The default is r"D:\Main\Thesis_Plots".
        name : TYPE, optional
            For any further specific name to be given for the simulation run. The default is None.

        """
        self.base_dir = self.base_dir = Path(base_dir) / gain_typ / f"g={gain_val} dB" / f"Psat={Psat_dBm_val} dBm" / f"BPF={BPF_val}nm"
        #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if name:
            self.run_name = f"{name}_{gain_typ}_{gain_val}dB_{Psat_dBm_val}dBm_{BPF_val}nm"#_{timestamp}"
        else:
            self.run_name = f"{gain_typ}_{gain_val}dB_{Psat_dBm_val}dBm_{BPF_val}nm"#_{timestamp}"

        self.run_dir = self.base_dir / self.run_name
        self.fig_dir = self.run_dir / "figures"
        self.data_dir = self.run_dir / "data"

        self.fig_counter = 1

        for d in [self.run_dir, self.fig_dir, self.data_dir]:
            d.mkdir(parents=True, exist_ok=True)

        print("Experiment folder:", self.run_dir.resolve())

    # ---------- FIGURE SAVING ----------
    def save_fig(self, fig, name, dpi=300, auto_number=True, close=True):
        if auto_number:
            filename = f"{self.fig_counter:02d}_{name}.png"
            self.fig_counter += 1
        else:
            filename = f"{name}.png"

        path = self.fig_dir / filename
        fig.savefig(path, dpi=dpi, bbox_inches="tight")

        print("Saved figure:", path)

        if close:
            plt.close(fig)

    # ---------- ANIMATION SAVING ----------
    def save_animation(self,anim,name,fps=25,dpi=100,
        auto_number=True,
        writer="ffmpeg",
        ext="gif",
        close_fig=True,
    ):
        if auto_number:
            filename = f"{self.fig_counter:02d}_{name}.{ext}"
            self.fig_counter += 1
        else:
            filename = f"{name}.{ext}"

        path = self.fig_dir / filename

        anim.save(path, writer=writer, fps=fps, dpi=dpi)

        print("Saved animation:", path)

        if close_fig:
            plt.close(anim._fig)

    # ---------- DATA SAVING ----------
    def save_array(self, array, name):
        path = self.data_dir / f"{name}.npy"
        np.save(path, to_cpu(array))
        print("Saved array:", path)

    def save_text(self, text, filename):
        path = self.data_dir / filename
        with open(path, "w") as f:
            f.write(text)
        print("Saved log:", path)

    def save_json(self, data_dict, filename):
        path = self.data_dir / filename
        with open(path, "w") as f:
            json.dump(data_dict, f, indent=4)
        print("Saved json:", path)


# In[7]:


@dataclass
class Arrays:
    """
    This class helps in defining the simulation arrays of time and frequency required 
    for the simulation to run. One needs to input the time window(in ps), number of fft points and
    carrier wavelength (in nm).
    Optionally, one can input the instance of the 'Experiment' class for automatic saving of the 
    array configuration used in the simulation run

    Supported functions:
    t_array: creates a time array from -ve to +ve time
    f_array: creates frequency bins using fftfreq --> same ver. for omega exists with same name structure
    """

    time_window: float
    fft_points: int
    carrier_lambda: float
    experiment: Optional["Experiment"] = None   

    center_freq_THz: float = field(init=False)
    print_config: bool = True

    def __post_init__(self):
        self.center_freq_THz = c / self.carrier_lambda
        self.omega0 = 2 * pi * self.center_freq_THz

        self.t = self.t_array()
        self.dt = self.time_window / self.fft_points
        self.tmin_s = self.t[0]
        self.tmax_s = self.t[-1]

        self.f = self.f_array()
        self.df = 1 / (self.dt * self.fft_points)
        self.f_c = fftshift(self.f)
        self.fmin_Hz = self.f_c[0]
        self.fmax_Hz = self.f_c[-1]


        self.w = 2 * pi * self.f
        self.w_c = fftshift(self.w)
        self.fabs = fftshift(self.f + self.center_freq_THz)
        self.lamb = c / self.fabs

        if self.print_config:
            self.describe_config()

    def t_array(self):
        t = xp.linspace(0, self.time_window, self.fft_points)
        return t - np.mean(t)

    def f_array(self):
        return fftfreq(self.fft_points, self.dt)

    def config_text(self):
        return (
            "\n### timeFreq Configuration Parameters ###\n"
            f"Number of points = {len(self.t)}\n"
            f"Start time = {self.tmin_s:.3f} ps\n"
            f"Stop time = {self.tmax_s:.3f} ps\n"
            f"Time resolution = {self.dt*1e3:.3f} fs\n\n"
            f"Center frequency = {self.center_freq_THz:.3f} THz\n"
            f"Start frequency = {self.fmin_Hz:.3f} THz\n"
            f"Stop frequency = {self.fmax_Hz:.3f} THz\n"
            f"Frequency resolution = {self.df*1e3:.3f} GHz\n"
        )

    def describe_config(self):
        text = self.config_text()

        if self.experiment:
            self.experiment.save_text(text, "arrays_config.txt")
        else:
            print(text)


# In[8]:


@dataclass
class Fiber:
    """
    This class helps in defining and storing information regarding a fiber of given length.
    If specifying gain fiber then add info regarding gain and saturation pump power.
    
    Optionally, one can input the instance of the 'Experiment' class for automatic saving of the 
    fiber configuration used in the simulation run
    """
    name: str
    length_km: float
    mode_diameter: float
    beta2_ps2_km: float
    beta3_ps3_km: float
    carrier_lamb: float
    loss_dB_km: float = 0
    gain_dB_km: float = 0
    Psat_dBm: float = 0

    experiment: Optional["Experiment"] = None   

    gamma: float = field(init=False)
    loss_per_km: float = field(init=False, default=0.0)
    gain_per_km: float = field(init=False, default=0.0)
    Psat: float = field(init=False, default=0.0)

    describe_fiber_flag: bool = True

    def __post_init__(self):
        # dispersion
        self.beta2 = self.beta2_ps2_km
        self.beta3 = self.beta3_ps3_km

        # gain / loss conversion
        self.loss_per_km = self.loss_dB_km / 4.343
        self.gain_per_km = 10**(self.gain_dB_km/10)  #self.gain_dB_km / 4.343
        self.loss_per_m = self.loss_per_km / 1000
        self.gain_per_m = self.gain_per_km / 1000

        # saturation power
        self.Psat = (10 ** (self.Psat_dBm / 10)) / 1000

        # mode area
        self.mode_area = pi * (self.mode_diameter / 2) ** 2

        # nonlinear index
        self.n2 = 2.6

        # nonlinear coefficient
        self.gamma = (2 * pi * self.n2) / (self.carrier_lamb * self.mode_area * 1e-4)

        if self.describe_fiber_flag:
            self.describe_config()

    # ---------- structured export ----------
    def info_dict(self):
        return {
            "length_km": self.length_km,
            "beta2_ps2_km": self.beta2,
            "beta3_ps3_km": self.beta3,
            "gamma_W_km^-1": self.gamma,
            "loss_km^-1": self.loss_per_km,
            "gain_km^-1": self.gain_per_km,
            "Psat_W": self.Psat,
        }

    # ---------- text description ----------
    def config_text(self):
        return (
            "\n### Fiber Configuration Parameters ###\n"
            f"Length = {self.length_km} km\n"
            f"beta2 = {self.beta2:.3f} ps^2/km\n"
            f"beta3 = {self.beta3:.3f} ps^3/km\n"
            f"Gamma = {self.gamma:.6f} (W km)^-1\n"
            f"Small Signal Gain = {self.gain_per_km:.6f} km^-1\n"
            f"Saturation Power = {self.Psat:.6f} W\n"
            f"Attenuation = {self.loss_per_km:.6f} km^-1\n"
        )

    def describe_config(self):
        text = self.config_text()

        if self.experiment:
            self.experiment.save_text(text, f"{self.name}_fiber_config.txt")
            self.experiment.save_json(self.info_dict(), f"{self.name}_fiber_config.json")
        else:
            print(text)


# In[9]:


def get_phase(pulse):
    """
    Parameters
    ----------
    pulse : NumPy Array
        Pulse array

    Returns
    -------
    phase : Numpy Array
        The phase of the pulse in question centered at t = 0.
    """
    u = to_cpu(pulse)
    phase = np.unwrap(np.angle(u))
    phase = phase - phase[int(len(phase) / 2)]
    return phase

def get_chirp(pulse, t):
    """
    Parameters
    ----------
    pulse : Numpy Array
        Pulse array
    t : Numpy Array
        Time axis(array)

    Returns
    -------
    chirp : Numpy
        The chirp of the pulse.

    """
    phase = get_phase(pulse)
    chirp = -np.gradient(phase, t,axis=-1)
    return chirp


# In[10]:


def raman_response(time_arr):
    fa = 0.79
    fb = 0.21
    tau_1 = 12.2e-3
    tau_2 = 32e-3
    tau_b = 96e-3
    prefactor = tau_1*(tau_1**(-2) + tau_2**(-2))

    t = time_arr - time_arr[0] 

    res = fa*(prefactor*xp.exp(-t/tau_2)*xp.sin(t/tau_1)) + \
        fb*(((2*tau_b - t)/(tau_b**2))*xp.exp(-t/tau_b))
    return res

def raman_response_fft(time_arr):
    res = raman_response(time_arr)
    return fft(res)


# In[11]:


def dispersion_operator(sim: Arrays, fib: Fiber):
    D = 1j*((fib.beta2*(sim.w**2 / 2)) + (fib.beta3*(sim.w**3 / 6))) - fib.loss_per_km/2
    return D

def nonlinear_factor(pulse, sim: Arrays, fib: Fiber, raman_fft):
    fr = 0.245
    frn = 1-fr
    A = xp.abs(pulse)
    A *= A

    NL = -1j*fib.gamma*(1 + (sim.w/sim.omega0))*fft(frn*pulse*A + \
                        fr*pulse*sim.dt*(ifft(raman_fft*fft(A))))
    return NL


# In[12]:


def gauss_filter(f, fwhm_nm, order, central_lamda):
    fwhm_THz = (c/(central_lamda**2))*fwhm_nm
    f0 = fwhm_THz / (2.0 * xp.sqrt(xp.log(2.0)))
    fil = (1 + 0j)*xp.sqrt(xp.exp(-(f/f0)**(2*order)))
    return fil

def lorentz_filter(f, fwhm_nm, central_lamda):
    fwhm_THz = (c/(central_lamda**2))*fwhm_nm
    fil = (1 + 0j)*xp.sqrt((1/(1 + (f/fwhm_THz)**2)))
    return fil


# In[13]:


def coupler(u1i, u2i, rho):
    u_cw = xp.sqrt(rho)*u1i + 1j*xp.sqrt(1-rho)*u2i
    u_ccw = 1j*xp.sqrt(1-rho)*u1i + xp.sqrt(rho)*u2i
    return u_cw, u_ccw


# In[14]:


def rand_sech(nt, time_window,tfwhm,fib: Fiber):
    t = xp.linspace(-time_window/2, time_window/2, nt)

    P_peak = 5 * abs(fib.beta2) / fib.gamma / tfwhm**2

    u0 = xp.sqrt(P_peak) / xp.cosh(t / tfwhm)

    noise_power = 10**(25/10)
    noise = xp.random.normal(scale=xp.sqrt(noise_power), size=nt)

    u0 *= xp.abs(noise)

    return u0


# In[15]:


def Noise(t, stdDev):
    noise_profile = xp.random.normal(loc=0.0, scale = stdDev,
                                            size = len(t))*(1+0j)
    noise_phase = xp.random.uniform(-pi, pi,size = len(t))
    noise_field = noise_profile*xp.exp(1j*noise_phase)
    return noise_field

def soliton_peak_calc(fib: Fiber, soliton_order, fwhm):
    N = soliton_order**2
    t0 = (fwhm*N) / (2.0 * xp.log(1.0 + xp.sqrt(2.0)))
    peak = xp.abs(fib.beta2)/(fib.gamma*t0**2)
    return peak

def get_pulse_field(PulseType: str,
              fib: Fiber,
              t,
              FWHM: float,
              soliton_ord: float,
              chirp: float,
              carrier_wavelength: float,
              offset: float,
              order = None,
              want_noise = False,
              stdDev = 0.0
              ):

    PeakPower = soliton_peak_calc(fib, soliton_ord, FWHM)

    if PulseType.lower() == "gaussian":
        # Gaussian relation between FWHM and t0 (sigma*sqrt(2*ln2))
        t0 = FWHM / (2.0 * xp.sqrt(np.log(2.0)))
        pul =  xp.sqrt(PeakPower) * xp.exp(-(1.0 + 1.0j * chirp) / 2.0 * ((t - offset) / t0)**2)
        #pul *= xp.exp(-1j * ((2*pi*c)/carrier_wavelength) * t)

    elif PulseType.lower() == "sech":
        t0 = FWHM / (2.0 * xp.log(1.0 + xp.sqrt(2.0)))
        pul = (xp.sqrt(PeakPower) / xp.cosh((t - offset) / t0)) * xp.exp(-0.5j * chirp * ((t - offset) / t0)**2)
        #pul *= xp.exp(-1j * ((2*pi*c)/carrier_wavelength) * t)

    elif PulseType.lower() == "cw":
        pul = (1+0j)*xp.sqrt(PeakPower)*xp.ones_like(t)
        #pul *= xp.exp(-1j * ((2*pi*c)/carrier_wavelength) * t)

    noise = Noise(t, stdDev)

    if want_noise:
        if stdDev is None:
            raise ValueError("stdDev must be provided when want_noise=True")
        pul = noise * pul

    return pul

def get_pulse_field_peak(PulseType: str,
              t,
              FWHM: float,
              PeakPower: float,
              chirp: float,
              carrier_wavelength: float,
              offset: float,
              order = None,
              want_noise = False,
              stdDev = 0.0
              ):

    if PulseType.lower() == "gaussian":
        # Gaussian relation between FWHM and t0 (sigma*sqrt(2*ln2))
        t0 = FWHM / (2.0 * xp.sqrt(np.log(2.0)))
        pul =  xp.sqrt(PeakPower) * xp.exp(-(1.0 + 1.0j * chirp) / 2.0 * ((t - offset) / t0)**2)
        #pul *= xp.exp(-1j * ((2*pi*c)/carrier_wavelength) * t)

    elif PulseType.lower() == "sech":
        t0 = FWHM / (2.0 * xp.log(1.0 + xp.sqrt(2.0)))
        pul = (xp.sqrt(PeakPower) / xp.cosh((t - offset) / t0)) * xp.exp(-0.5j * chirp * ((t - offset) / t0)**2)
        #pul *= xp.exp(-1j * ((2*pi*c)/carrier_wavelength) * t)

    elif PulseType.lower() == "cw":
        pul = (1+0j)*xp.sqrt(PeakPower)*xp.ones_like(t)
        #pul *= xp.exp(-1j * ((2*pi*c)/carrier_wavelength) * t)

    noise = Noise(t, stdDev)

    if want_noise:
        if stdDev is None:
            raise ValueError("stdDev must be provided when want_noise=True")
        pul = noise * pul

    return pul


# In[16]:


def propagator(pulse, dz_init, raman_fft, LOP, sim: Arrays, fib: Fiber, err):
    u0 = pulse
    u0_spec = fft(u0)

    propagated_length = 0
    dz = dz_init

    while propagated_length < fib.length_km:
        if propagated_length + dz > fib.length_km:
            dz = fib.length_km - propagated_length

        PhotoN_int  = xp.abs(xp.sum(fftshift(u0_spec*xp.conjugate(u0_spec))/(sim.fabs*2*pi)))/h
        #print(PhotoN_int)

        halfstep = xp.exp(dz*0.5*LOP)
        uip  = halfstep*u0_spec
        k1   = halfstep*dz*nonlinear_factor(u0, sim, fib, raman_fft)

        uhalf2 = (ifft(uip + k1/2))
        k2   = dz*nonlinear_factor(uhalf2, sim, fib, raman_fft) 

        uhalf3 = (ifft(uip + k2/2))
        k3   = dz*nonlinear_factor(uhalf3, sim, fib, raman_fft) 

        uhalf4 = (ifft(halfstep *(uip + k3)))
        k4   = dz*nonlinear_factor(uhalf4, sim, fib, raman_fft)

        uaux = halfstep*(uip + k1/6 + k2/3 + k3/3) + k4/6

        propagated_length += dz

        PhotoN_fin = xp.abs(xp.sum(fftshift(uaux*xp.conjugate(uaux))/(sim.fabs*2*pi)))/h
        #print(PhotoN_fin)

        delta = xp.abs((PhotoN_fin - PhotoN_int)/PhotoN_int)
        #print(delta)
        if delta > 2*err:
            propagated_length = propagated_length - dz
            #print("Step discarded")
            dz =   dz/2
        else:
            #print("Step accepted")
            #print(propagated_length/fib.length_km * 100)
            u0_spec = uaux
            u0     = ifft(u0_spec)
            #print(u0)
            if err < delta < 2*err:
                dz = dz/(2**0.2)
            elif delta < err:
                dz = dz*(2**0.2)

    out_pulse   = u0
    return out_pulse


# In[17]:


def propagator_gain(pulse, dz_init,rep_rate, raman_fft, LOP0, sim: Arrays, fib: Fiber, err):
    u0 = pulse
    u0_spec = fft(u0)

    propagated_length = 0
    dz = dz_init
    #fil = lorentz_filter(arr.f, filt_nm, sim.carrier_lambda)
    #count = 0
    while propagated_length < fib.length_km:
        if propagated_length + dz > fib.length_km:
            dz = fib.length_km - propagated_length   

        Pavg   = xp.sum(xp.abs(u0)**2)*sim.dt*rep_rate*1e-12
        #print(np.sum(u0*np.conj(u0)))
        #print("Pavg",Pavg)
        g_sat  = fib.gain_per_km/(1 + Pavg/fib.Psat)
        #print("Pavg / Psat =", Pavg / fib.Psat)
        #print("g_sat",g_sat)
        #print("g_sat_w",g_sat)
        LOP    = LOP0 + 0.5*g_sat   #2*pi*g_sat*fil*0.5

        PhotoN_int  =  xp.abs(xp.sum(fftshift(u0_spec*xp.conjugate(u0_spec)*xp.exp(dz*g_sat))/(sim.fabs*2*pi)))/h
        #print(PhotoN_int)

        halfstep = xp.exp(dz*0.5*LOP)
        uip  = halfstep*u0_spec
        k1   = halfstep*dz*nonlinear_factor(u0, sim, fib, raman_fft)

        uhalf2 = (ifft(uip + k1/2))
        k2   = dz*nonlinear_factor(uhalf2, sim, fib, raman_fft) 

        uhalf3 = (ifft(uip + k2/2))
        k3   = dz*nonlinear_factor(uhalf3, sim, fib, raman_fft) 

        uhalf4 = (ifft(halfstep *(uip + k3)))
        k4   = dz*nonlinear_factor(uhalf4, sim, fib, raman_fft)

        uaux = halfstep*(uip + k1/6 + k2/3 + k3/3) + k4/6

        propagated_length += dz

        PhotoN_fin = xp.abs(xp.sum(fftshift(uaux*xp.conjugate(uaux))/(sim.fabs*2*pi)))/h
        #print(PhotoN_fin)

        delta = xp.abs((PhotoN_fin - PhotoN_int)/PhotoN_int)
        #print(delta)
        if delta > 2*err:
            propagated_length = propagated_length - dz
            #print("Step discarded")
            dz =   dz/2
        else:
            #print("Step accepted")
            #print(propagated_length/fib.length_km * 100)
            u0_spec = uaux
            u0     = ifft(u0_spec)
            #print(u0)
            if err < delta < 2*err:
                dz = dz/(2**0.2)
            elif delta < err:
                dz = dz*(2**0.2)

    out_pulse   = u0
    return out_pulse


# In[18]:



def propagator_memory(pulse, dz_init, raman_fft, LOP, sim: Arrays, fib: Fiber, err):
    '''Numpy ONLY'''
    u0 = pulse
    u0_spec = fft(u0)

    spectrumMatrix = []
    spectrumMatrix.append(u0_spec)

    propagated_length = 0
    dz = dz_init

    while propagated_length < fib.length_km:
        if propagated_length + dz > fib.length_km:
            dz = fib.length_km - propagated_length

        PhotoN_int  = np.abs(np.sum(fftshift(u0_spec*np.conjugate(u0_spec))/(sim.fabs*2*np.pi)))/h

        halfstep = np.exp(dz*0.5*LOP)
        uip  = halfstep*u0_spec
        k1   = halfstep*dz*nonlinear_factor(u0, sim, fib, raman_fft)

        uhalf2 = (ifft(uip + k1/2))
        k2   = dz*nonlinear_factor(uhalf2, sim, fib, raman_fft) 

        uhalf3 = (ifft(uip + k2/2))
        k3   = dz*nonlinear_factor(uhalf3, sim, fib, raman_fft) 

        uhalf4 = (ifft(halfstep *(uip + k3)))
        k4   = dz*nonlinear_factor(uhalf4, sim, fib, raman_fft)

        uaux = halfstep*(uip + k1/6 + k2/3 + k3/3) + k4/6

        propagated_length += dz

        PhotoN_fin = np.abs(np.sum(fftshift(uaux*np.conjugate(uaux))/(sim.fabs*2*np.pi)))/h
        #print(PhotoN_fin)

        delta = np.abs((PhotoN_fin - PhotoN_int)/PhotoN_int)
        #print(delta)
        if delta > 2*err:
            propagated_length = propagated_length - dz
            #print("Step discarded")
            dz =   dz/2
        else:
            #print("Step accepted")
            #print(propagated_length/fib.length_km * 100)
            u0_spec = uaux
            u0     = ifft(u0_spec)
            spectrumMatrix.append(u0_spec)
            #print(u0)
            if err < delta < 2*err:
                dz = dz/(2**0.2)
            elif delta < err:
                dz = dz*(2**0.2)

    out_pulse   = u0
    pulseMatrix   = ifft(np.array(spectrumMatrix))
    return out_pulse, pulseMatrix

def propagator_gain_memory(pulse, dz_init,rep_rate, raman_t, LOP0, sim: Arrays, fib: Fiber, err):
    '''Numpy ONLY'''
    u0 = pulse
    u0_spec = fft(u0)

    spectrumMatrix = []
    spectrumMatrix.append(u0_spec)

    propagated_length = 0
    dz = dz_init
    count = 0
    while propagated_length < fib.length_km:
        if propagated_length + dz > fib.length_km:
            dz = fib.length_km - propagated_length

        Pavg   = np.sum(np.abs(u0)**2)*sim.dt*rep_rate*1e-12
        #print("Pavg",Pavg)
        g_sat  = fib.gain_per_km/(1 + Pavg/fib.Psat)
        print("Pavg / Psat =", Pavg / fib.Psat)
        #print("g_sat",g_sat)
        #print("g_sat_w",g_sat)
        LOP    = LOP0 + g_sat/2

        PhotoN_int  = np.abs(np.sum((u0_spec*np.conjugate(u0_spec)*np.exp(dz*g_sat))/(sim.fabs*2*np.pi)))/h
        halfstep = np.exp(dz*0.5*LOP)
        uip  = halfstep*u0_spec
        k1   = halfstep*dz*nonlinear_factor(u0, sim, fib, raman_t)

        uhalf2 = ifft(uip + k1/2)
        k2   = dz*nonlinear_factor(uhalf2, sim, fib, raman_t) 

        uhalf3 = ifft(uip + k2/2)
        k3   = dz*nonlinear_factor(uhalf3, sim, fib, raman_t) 

        uhalf4 = ifft(halfstep *(uip + k3))
        k4   = dz*nonlinear_factor(uhalf4, sim, fib, raman_t)

        uaux = halfstep*(uip + k1/6 + k2/3 + k3/3) + k4/6

        propagated_length += dz

        PhotoN_fin = np.abs(np.sum((uaux*np.conjugate(uaux))/(sim.fabs*2*np.pi)))/h

        delta = np.abs((PhotoN_fin - PhotoN_int)/PhotoN_int)
        if delta > 2*err:
            propagated_length = propagated_length - dz
            #print("Step discarded")
            dz =   dz/2
        else:
            #print("Step accepted")
            #print(propagated_length/fib.length_km * 100)
            u0_spec = uaux
            u0     = ifft(u0_spec)
            spectrumMatrix.append(u0_spec)
            #print(u0)
            if err < delta < 2*err:
                dz = dz/(2**0.2)
            elif delta < err:
                dz = dz*(2**0.2)
                count += 1 
                #print(count)      

    out_pulse   = u0
    pulseMatrix   = ifft(np.array(spectrumMatrix))
    return out_pulse, pulseMatrix


# In[19]:


def NOLM(init_pulse, array : Arrays, fib1: Fiber, fib2: Fiber, nolm: Fiber, amp_fib: Fiber, fil, nolm_cc, out_cc, roundtrips, err, dz, exp:Experiment= None):

    outputPulseMatrix = xp.zeros((roundtrips, len(array.t)), dtype=xp.complex128)
    outputPulseMatrix[0, :] = init_pulse

    raman = raman_response_fft(array.t)

    LOP_fib1 = dispersion_operator(array, fib1)
    #LOP_fib2 = dispersion_operator(array, fib2)
    #LOP_nolm = dispersion_operator(array, nolm)
    LOP_amf1 = dispersion_operator(array, amp_fib)

    rep_rate = c/((fib1.length_km + fib2.length_km + nolm.length_km + amp_fib.length_km)*1.44)
    print(rep_rate)

    u0 = init_pulse

    print("Simulation is running......")

    start_time = time()
    for i in range(roundtrips):
        loop_time = time()
        u = u0

        u = propagator(u, dz, raman, LOP_fib1, array, fib1, err)

        #print("at gain fiber......")
        u = propagator_gain(u, dz, rep_rate, raman, LOP_amf1, array, amp_fib, 30,err) 

        u = propagator(u, dz, raman, LOP_fib1, array, fib2, err)

        #print("at nolm")
        uf,ub = coupler(u, 0, nolm_cc)

        uf = propagator(uf, dz, raman, LOP_fib1, array, nolm, err)
        ub = propagator(ub, dz, raman, LOP_fib1, array, nolm, err)

        ur, ut = coupler(ub, uf, nolm_cc)

        u = ut

        ufeed, uout = coupler(u,0, out_cc)

        outputPulseMatrix[i, :] = uout

        u0 = (ifft(fft(ufeed)*np.sqrt(fil)))

        loop_time_end = time()
        l_time = loop_time_end - loop_time
        print(f"loop time elapsed {i+1}   - {l_time:>10.3f} s")
    print("Simulation has finished")
    end_time = time()

    sim_time = end_time - start_time
    print(f"Simulation time elapsed - {sim_time:>10.3f} s")
    
    if exp:
        exp.save_array(outputPulseMatrix, "outputPulseMatrix_array")
        exp.save_array(array.t, "time_array")
        exp.save_array(array.f, "freq_array")
        exp.save_array(array.lamb, "lambda_array")
    return outputPulseMatrix

# In[20]:
    
    
def get_fwhm(sig, array_t: Arrays, pulse_bool=True):
    u = to_cpu(sig)
    if pulse_bool:
        u = np.abs(u)
        u *= u
    else:
        u = fftshift(fft(u))
        u = np.abs(u)
        u *= u

    u = u / np.max(u)
    idx = np.where(u >= 0.5)[0]

    if len(idx) == 0:
        print("Signal never reaches half-maximum.")
        return None

    gaps = np.where(np.diff(idx) > 1)[0]
    if len(gaps) > 0:
        print("Multiple peaks detected... try something else")

    fwhm = array_t[idx[-1]] - array_t[idx[0]] 
    
    if pulse_bool:
        print(f"FWHM of the signal is {fwhm:.2f} ps")
    else:
        print(f"FWHM of the signal is {fwhm:.2f} THz")

def get_autocorrelation(sig, array: Arrays):
    u = to_cpu(sig)
    
    AC = ifft(np.abs(fft(u))**2).real
    
    AC = AC/np.max(AC)
    
    AC = fftshift(AC)
    
    plt.plot(array.t, AC)
    return AC

# In[21]:


def plot_pulse(exp, t, pulse_arr,name, label="",
               xlabel = "", ylabel = "", title="",
               roundtrip=0,
               xlim=None, ylim=None,
               normalize = False,
               save = False):

    fig = plt.figure()
    pulse_arr = to_cpu(pulse_arr)

    pulse_arr = pulse_arr*np.conj(pulse_arr)

    if normalize:
        pulse_arr[roundtrip] = pulse_arr[roundtrip]/np.max(pulse_arr[roundtrip])

    plt.plot(t, pulse_arr[roundtrip], label = label)

    if label:
        plt.legend()

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if xlim:
        plt.xlim(*xlim)
    if ylim:
        plt.ylim(*ylim)

    if save:
        exp.save_fig(fig, name)

def plot_spectrum(exp, lamb, pulse_arr,name, label="",
               xlabel = "", ylabel = "", title="",
               roundtrip=0,
               xlim=None, ylim=None,
               normalize = False,
               save = False):

    fig = plt.figure()
    pulse_arr = to_cpu(pulse_arr)

    spec = fftshift(fft(pulse_arr[roundtrip]))
    spec = spec*np.conj(spec)
    spec = to_cpu(spec)

    f = lamb

    if normalize:
        spec = spec/np.max(spec)

    plt.plot(f, spec, label = label)

    if label:
        plt.legend()

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if xlim:
        plt.xlim(*xlim)
    if ylim:
        plt.ylim(*ylim)

    if save:
        exp.save_fig(fig, name)

def plot_contour_evolution(exp,
                      x: Arrays,
                      pulse_arr,
                      name,
                      domain="temporal",   # "temporal" | "spectral"
                      scale="linear",      # "linear" | "log" | "db"
                      clim=None,           # (vmin, vmax) OR None
                      xlabel=None,
                      ylabel="Roundtrips",
                      title=None,
                      color="inferno",
                      save=True):

    tot_roundtrips = np.arange(pulse_arr.shape[0])

    # ----- field -----
    if domain == "temporal":
        field = pulse_arr
        if xlabel is None:
            xlabel = "Time (ps)"
        if title is None:
            title = "Temporal evolution per cavity roundtrip"
        X, Y = np.meshgrid(x, tot_roundtrips)

    elif domain == "spectral":
        field = np.abs(np.fft.fftshift(np.fft.fft(pulse_arr, axis=1), axes=1))**2
        if xlabel is None:
            xlabel = "Frequency (THz)"
        if title is None:
            title = "Spectral evolution per cavity roundtrip"
        X, Y = np.meshgrid(x, tot_roundtrips)

    else:
        raise ValueError("domain must be 'temporal' or 'spectral'")

    Z = np.abs(field)**2

    # ----- scaling -----
    eps = 1e-20

    if scale == "linear":
        plot_data = Z
        contour_kwargs = dict(levels=100)
        cbar_label = "Intensity (Linear)"

    elif scale == "log":
        plot_data = np.maximum(Z, eps)
        contour_kwargs = dict(locator=ticker.LogLocator())
        cbar_label = "Intensity (Log)"

    elif scale == "db":
        plot_data = 10 * np.log10(np.maximum(Z, eps))
        contour_kwargs = dict(levels=100)
        cbar_label = "Intensity (dB)"

    else:
        raise ValueError("scale must be 'linear', 'log', or 'db'")

    # ----- color limits -----
    if clim is not None:
        vmin, vmax = clim
        contour_kwargs.update(dict(vmin=vmin, vmax=vmax))

    # ----- plot -----
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, plot_data, cmap=color, **contour_kwargs)

    cbar = fig.colorbar(cs)
    cbar.set_label(cbar_label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if save:
        exp.save_fig(fig, name)

    return fig, ax

def compute_clim(x, pulse_arr, domain="temporal", scale="linear"):
    eps = 1e-20

    if domain == "spectral":
        field = fftshift(fft(pulse_arr))
    else:
        field = pulse_arr

    Z = np.abs(field)**2

    if scale == "log":
        data = np.maximum(Z, eps)
    elif scale == "db":
        data = 10 * np.log10(np.maximum(Z, eps))
    else:
        data = Z

    return float(np.min(data)), float(np.max(data))

'''clim = compute_clim(t, pulse_arr_run1, domain="temporal", scale="db")

contour_evolution(exp, t, pulse_arr_run1, "run1",
                  domain="temporal", scale="db", clim=clim)

contour_evolution(exp, t, pulse_arr_run2, "run2",
                  domain="temporal", scale="db", clim=clim)'''

def plot_phase(exp, t, pulse_arr,name, label="",
               xlabel = "", ylabel = "", title="",
               roundtrip=0,
               xlim=None, ylim=None,
               save = False):

    fig = plt.figure()
    pulse_arr = to_cpu(pulse_arr)

    y = get_phase(pulse_arr[roundtrip])

    plt.plot(t, y, label= label)

    if label:
        plt.legend()

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if xlim:
        plt.xlim(*xlim)
    if ylim:
        plt.ylim(*ylim)

    if save:
        exp.save_fig(fig, name)

def plot_chirp(exp, t, pulse_arr,name, label="",
               xlabel = "", ylabel = "", title="",
               roundtrip=0,
               xlim=None, ylim=None,
               save = False):

    fig = plt.figure()
    pulse_arr = to_cpu(pulse_arr)

    y = get_chirp(pulse_arr[roundtrip])

    plt.plot(t, y, label= label)

    if label:
        plt.legend()

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if xlim:
        plt.xlim(*xlim)
    if ylim:
        plt.ylim(*ylim)

    if save:
        exp.save_fig(fig, name)

def animate_pulse_evolution(
    exp,
    pulse_arr,
    time_axis,
    interval=40,
    normalize=False,
    save=True,
):
    pulse_arr = to_cpu(pulse_arr)
    intensity = np.abs(pulse_arr)**2
    n_roundtrips = intensity.shape[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    line, = ax.plot(time_axis, intensity[0])

    ax.set_title("Pulse Evolution per Roundtrip")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Power (W)")
    ax.set_ylim(0, 1 if normalize else intensity.max())
    #ax.set_xlim(-50,50)

    def update(frame):
        y = intensity[frame]
        if normalize and y.max() != 0:
            y = y / y.max()
        line.set_ydata(y)
        ax.set_title(f"Roundtrip {frame}")
        return line,

    anim = FuncAnimation(fig, update, frames=n_roundtrips, interval=interval)

    plt.tight_layout()

    if save:
        exp.save_animation(anim, "pulse_evolution", ext="gif")

    return anim


def animate_spectrum_evolution(
    exp,
    pulse_arr,
    time_axis,
    interval=40,
    normalize=False,
    save=True,
):
    pulse_arr = to_cpu(pulse_arr)
    dt = time_axis[1] - time_axis[0]
    n_roundtrips, n_time = pulse_arr.shape

    freq = np.fft.fftshift(np.fft.fftfreq(n_time, d=dt))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(pulse_arr, axis=1), axes=1))**2

    fig, ax = plt.subplots(figsize=(8, 5))
    line, = ax.plot(freq, spectrum[0])
    title = ax.set_title("Roundtrip 0")

    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Spectral Power (a.u)")
    ax.set_ylim(0, 1 if normalize else spectrum.max())
    #ax.set_xlim(-0.5,0.5)
    def update(frame):
        y = spectrum[frame]
        if normalize and y.max() != 0:
            y = y / y.max()
        line.set_ydata(y)
        title.set_text(f"Roundtrip {frame}")
        return line, title

    anim = FuncAnimation(fig, update, frames=n_roundtrips, interval=interval)
    plt.tight_layout()

    if save:
        exp.save_animation(anim, "spectrum_evolution", ext="gif")

    return anim

def animate_chirp_evolution(
    exp,
    pulse_arr,
    time_axis,
    interval=400,
    normalize=True,
    save=True,
):
    pulse_arr = to_cpu(pulse_arr)
    chirp = get_chirp(pulse_arr, time_axis)
    n_roundtrips = chirp.shape[0]

    fig, ax = plt.subplots(figsize=(8, 4))
    line, = ax.plot(time_axis, chirp[0])

    ax.set_title("Chirp Evolution per Roundtrip")
    ax.set_xlabel("Time")
    ax.set_ylabel("Chirp")
    ax.set_ylim(-1, 1 if normalize else (chirp.min(), chirp.max()))

    def update(frame):
        y = chirp[frame]
        if normalize and y.max() != 0:
            y = y / np.max(np.abs(y))
        line.set_ydata(y)
        ax.set_title(f"Roundtrip {frame}")
        return line,

    anim = FuncAnimation(fig, update, frames=n_roundtrips, interval=interval)
    plt.tight_layout()

    if save:
        exp.save_animation(anim, "chirp_evolution", ext="gif")

    return anim

def animate_pulse_and_chirp(
    exp,
    pulse_arr,
    time_axis,
    interval=400,
    normalize_intensity=True,
    normalize_chirp=True,
    save=True,
):
    pulse_arr = to_cpu(pulse_arr)
    intensity = np.abs(pulse_arr)**2
    chirp = get_chirp(pulse_arr, time_axis)
    n_roundtrips = pulse_arr.shape[0]

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()

    line_intensity, = ax1.plot(time_axis, intensity[0], color="red", label="Intensity")
    line_chirp, = ax2.plot(time_axis, chirp[0], linestyle="--", color="blue", label="Chirp")

    title = ax1.set_title("Roundtrip 0")

    ax1.set_xlabel("Time")
    ax1.set_ylabel("Intensity")
    ax2.set_ylabel("Chirp")

    ax1.set_ylim(0, 1 if normalize_intensity else intensity.max())
    ax2.set_ylim(-1, 1 if normalize_chirp else (chirp.min(), chirp.max()))

    ax1.legend(loc="upper right")

    def update(frame):
        y_int = intensity[frame]
        y_chirp = chirp[frame]

        if normalize_intensity and y_int.max() != 0:
            y_int = y_int / y_int.max()

        if normalize_chirp and y_chirp.max() != 0:
            y_chirp = y_chirp / np.max(np.abs(y_chirp))

        line_intensity.set_ydata(y_int)
        line_chirp.set_ydata(y_chirp)
        title.set_text(f"Roundtrip {frame}")

        return line_intensity, line_chirp, title

    anim = FuncAnimation(fig, update, frames=n_roundtrips, interval=interval)
    plt.tight_layout()

    if save:
        exp.save_animation(anim, "pulse_chirp_evolution", ext="gif")

    return anim

def animate_pulse_and_spectrum(
    exp,
    pulse_arr,
    time_axis,
    interval=400,
    normalize_intensity=True,
    normalize_spectrum=True,
    save=True,
):
    pulse_arr = to_cpu(pulse_arr)
    intensity = np.abs(pulse_arr)**2
    dt = time_axis[1] - time_axis[0]
    n_roundtrips, n_time = pulse_arr.shape

    freq = np.fft.fftshift(np.fft.fftfreq(n_time, d=dt))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(pulse_arr, axis=1), axes=1))**2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    line_intensity, = ax1.plot(time_axis, intensity[0])
    line_spectrum, = ax2.plot(freq, spectrum[0])

    title = fig.suptitle("Roundtrip 0")

    ax1.set_xlabel("Time (ps)")
    ax1.set_ylabel("Intensity")
    ax1.set_ylim(0, 1 if normalize_intensity else intensity.max())

    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel("Spectral Power")
    ax2.set_ylim(0, 1 if normalize_spectrum else spectrum.max())

    def update(frame):
        y_int = intensity[frame]
        y_spec = spectrum[frame]

        if normalize_intensity and y_int.max() != 0:
            y_int = y_int / y_int.max()

        if normalize_spectrum and y_spec.max() != 0:
            y_spec = y_spec / y_spec.max()

        line_intensity.set_ydata(y_int)
        line_spectrum.set_ydata(y_spec)
        title.set_text(f"Roundtrip {frame}")

        return line_intensity, line_spectrum, title

    anim = FuncAnimation(fig, update, frames=n_roundtrips, interval=interval)
    plt.tight_layout()

    if save:
        exp.save_animation(anim, "pulse_spectrum_evolution", ext="gif")

    return anim

def plot_3d_pulse_evolution(
    exp,
    pulse_arr,
    time_axis,
    normalize=False,
    cmap=cm.jet,
    elev=30,
    azim=-60,
    save=True
):
    pulse_arr = to_cpu(pulse_arr)
    intensity = np.abs(pulse_arr)**2

    if normalize and intensity.max() != 0:
        intensity = intensity / intensity.max()

    roundtrips = np.arange(pulse_arr.shape[0])
    TT, RR = np.meshgrid(time_axis, roundtrips)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    surface = ax.plot_surface(TT, RR, intensity, cmap=cmap)

    ax.set_title("Temporal Evolution of Pulse per Cavity Roundtrip")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Roundtrip Number")
    ax.set_zlabel("Intensity")

    ax.view_init(elev=elev, azim=azim)

    fig.colorbar(surface, ax=ax, shrink=0.6, pad=0.1)

    plt.tight_layout()

    if save:
        exp.save_fig(fig, name="3D_evolution")

    plt.show()
    return fig, ax

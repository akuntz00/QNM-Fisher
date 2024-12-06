#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from QNM_utilities import *
from sympy import *
from sensitivity import Sn
import scipy.integrate as integrate
import numba as nb
from numba import njit
from QQNMs.fetcher import QuadraticQNM_equatorialSym
import math


############ CONSTANTS AND CHOICE OF QNMs ######################
# Physical units
TSUN = 4.9169e-6 #Mass of the sun converted in seconds GM/c**3
clight=2.99792458e8 #m/s
Mpc=3.0857e22 #m

#epsilon parameter for conditioning fisher matrix
epsiloncond=1E-9

#Frequency bounds for LISA
fmin = 1E-5
fmax = 1.

# Which modes to include in the waveform and over which to compute the Fisher matrix. 
# Possible choices are 220, 221, 210, 211, 330, 331, 320, 440 and the retrograde modes r220, r210.
# If we include them all, the dimension of the Fisher is 20*20 (4 params for each mode).
linearModes = ['220', '221', '210', '330', '440', '211', '320', '331', 'r220', 'r210'] 
#linearModes = ['220', '221', '210', '330', '440'] 
#linearModes = ['220', '210', '330', '440'] 

# Parameter controlling the inclusion of quadratic modes
# 0 for not including nonlinear modes at all in the model, 
# 1: include the dominant QQNM both in the template and in the parameter estimation from Fisher,
# 2: include the dominant QQNM both in the template but not in the parameter estimation from Fisher (i.e. we assume we know this quadratic mode)
# The current implementation for 2 uses a fit from NR for the amplitude of QQNM
# 3: All nonlinear modes coming from interactions among all linear modes will be included in the waveform template, but not in parameter estimation from Fisher (i.e. we assume we know all quadratic modes). 
# The current implementation of 3 uses QQNMs for Schwarzschild BH computed in perturbation theory in 2405.06012, 2406.14611
includeNL = 1
nbLinearModes = len(linearModes)



#################### SYMPY DEFINITIONS ################

### First we need to define all params of the fisher: amplitude, phase, real and imaginary part of omega for each mode. We use sympy for symbolic derivatives.
# cf notes for the definition of angles:
# theta, phi: angles of the GW event as seen from Earth
# psi: polarization angle
# iota, phiSH: angles in the BBH system of reference, used to define spherical harmonics
M, theta, phi, psi, phiSH, iota, dl, f = symbols('M, theta, phi, psi, phiSH, iota, dl, f', real=True)

paramList_modes = [] # used to create hplus, hcross
paramList_all = [] #used to transform sympy symbolic expression into actual functions of these parameters
paramList_derivatives = [] # Used to take derivatives over these params

# Define all parameters by looping over modes
for mode in linearModes:
    if mode == '220':
        A220, phi220, rew220, imw220 = symbols('A220, phi220, rew220, imw220', real=True)
        paramList_modes += [(2, 2, 0, False, A220, phi220, rew220, imw220)] # (l, m, n, mirror, ampl, phase, real(w), imag(w))
        paramList_all += [A220, phi220, rew220, imw220]
        paramList_derivatives += [A220, phi220, rew220, imw220]
    elif mode == '221':
        A221, phi221, rew221, imw221 = symbols('A221, phi221, rew221, imw221', real=True)
        paramList_modes += [(2, 2, 1, False, A221, phi221, rew221, imw221)]
        paramList_all += [A221, phi221, rew221, imw221]
        paramList_derivatives += [A221, phi221, rew221, imw221]
    elif mode == '210':
        A210, phi210, rew210, imw210 = symbols('A210, phi210, rew210, imw210', real=True)
        paramList_modes += [(2, 1, 0, False, A210, phi210, rew210, imw210)]
        paramList_all += [A210, phi210, rew210, imw210]
        paramList_derivatives += [A210, phi210, rew210, imw210]
    elif mode == '330':
        A330, phi330, rew330, imw330 = symbols('A330, phi330, rew330, imw330', real=True)
        paramList_modes += [(3, 3, 0, False, A330, phi330, rew330, imw330)]
        paramList_all += [A330, phi330, rew330, imw330]
        paramList_derivatives += [A330, phi330, rew330, imw330]
    elif mode == '440':
        A440, phi440, rew440, imw440 = symbols('A440, phi440, rew440, imw440', real=True)
        paramList_modes += [(4, 4, 0, False, A440, phi440, rew440, imw440)]
        paramList_all += [A440, phi440, rew440, imw440]
        paramList_derivatives += [A440, phi440, rew440, imw440]
    elif mode == '211':
        A211, phi211, rew211, imw211 = symbols('A211, phi211, rew211, imw211', real=True)
        paramList_modes += [(2, 1, 1, False, A211, phi211, rew211, imw211)]
        paramList_all += [A211, phi211, rew211, imw211]
        paramList_derivatives += [A211, phi211, rew211, imw211]
    elif mode == '331':
        A331, phi331, rew331, imw331 = symbols('A331, phi331, rew331, imw331', real=True)
        paramList_modes += [(3, 3, 1, False, A331, phi331, rew331, imw331)]
        paramList_all += [A331, phi331, rew331, imw331]
        paramList_derivatives += [A331, phi331, rew331, imw331]
    elif mode == '320':
        A320, phi320, rew320, imw320 = symbols('A320, phi320, rew320, imw320', real=True)
        paramList_modes += [(3, 2, 0, False, A320, phi320, rew320, imw320)]
        paramList_all += [A320, phi320, rew320, imw320]
        paramList_derivatives += [A320, phi320, rew320, imw320]
    elif mode == 'r220':
        Ar220, phir220, rewr220, imwr220 = symbols('Ar220, phir220, rewr220, imwr220', real=True)
        paramList_modes += [(2, 2, 0, True, Ar220, phir220, rewr220, imwr220)]
        paramList_all += [Ar220, phir220, rewr220, imwr220]
        paramList_derivatives += [Ar220, phir220, rewr220, imwr220]
    elif mode == 'r210':
        Ar210, phir210, rewr210, imwr210 = symbols('Ar210, phir210, rewr210, imwr210', real=True)
        paramList_modes += [(2, 1, 0, True, Ar210, phir210, rewr210, imwr210)]
        paramList_all += [Ar210, phir210, rewr210, imwr210]
        paramList_derivatives += [Ar210, phir210, rewr210, imwr210]
    else:
        raise Exception('Mode not implemented yet')

if (includeNL==1):
    ANL, phiNL, rewNL, imwNL = symbols('ANL, phiNL, rewNL, imwNL', real=True)
    paramList_modes += [(4, 4, 0, False, ANL, phiNL, rewNL, imwNL)]
    paramList_all += [ANL, phiNL, rewNL, imwNL]
    paramList_derivatives += [ANL, phiNL, rewNL, imwNL]
    
    ANL2, phiNL2, rewNL2, imwNL2 = symbols('ANL2, phiNL2, rewNL2, imwNL2', real=True)
    paramList_modes += [(5, 5, 0, False, ANL2, phiNL2, rewNL2, imwNL2)]
    paramList_all += [ANL2, phiNL2, rewNL2, imwNL2]
    paramList_derivatives += [ANL2, phiNL2, rewNL2, imwNL2]
    
elif (includeNL==2):
    ANL, phiNL, rewNL, imwNL = symbols('ANL, phiNL, rewNL, imwNL', real=True)
    paramList_modes += [(4, 4, 0, False, ANL, phiNL, rewNL, imwNL)]
    #paramList_all += [ANL, phiNL, rewNL, imwNL]

paramList_all += [M, theta, phi, psi, phiSH, iota, dl]
nbparams_all = len(paramList_all)
#fisher_dim = len(paramList_derivatives)
sig = nb.complex128(nb.float64[:], nb.float64) #Signature for numba functions


# In[2]:


###################### DEFINING WAVEFORM TEMPLATE ################

# Spherical harmonics
def SWSH(s, l, m, phi, theta):
    # Normalization coefficient
    coeff = (-1)**(l + m - s) * sqrt((factorial(l + m) * factorial(l - m) * (2*l + 1)) / (4 * pi * factorial(l + s) * factorial(l - s)))   
    # trigonometric part
    trig_part = sin(theta / 2)**(2*l) * exp(I * m * phi)    
    # sum
    sum_part = Add(*[(-1)**r * binomial(l - s, r) * binomial(l + s, r + s - m) * 
                         cot(theta / 2)**(2 * r + s - m) for r in range(l - s + 1)])
    Y_lm = coeff * trig_part * sum_part
    return Y_lm

def Yplus(l,m,iota):
    Yp = SWSH(-2, l, m, 0, iota) + (-1)**l * SWSH(-2, l, -m, 0, iota)
    return Yp

def Ycross(l,m,iota):
    Yc = SWSH(-2, l, m, 0, iota) - (-1)**l * SWSH(-2, l, -m, 0, iota)
    return Yc


# In[3]:


Fplus=np.sqrt(3)/2*(0.5*cos(2*psi)*(1+cos(theta)**2)*cos(2*phi) - sin(2*psi)*cos(theta)*sin(2*phi))
Fcross=np.sqrt(3)/2*(0.5*sin(2*psi)*(1+cos(theta)**2)*cos(2*phi) + cos(2*psi)*cos(theta)*sin(2*phi))

hplus_dict = {}
hcross_dict = {}
h_dict = {}

for mode in paramList_modes:
    (l, m, n, mirror, Am_value, phim_value, rew_value, imw_value) = mode
    
    # Calcola hplus e hcross per questo particolare modo simbolico
    hplus_value = (M * TSUN / (2 * dl * Mpc / clight) * Am_value * Yplus(l, m, iota) * (
        exp(I * phim_value + I * m * phiSH) / (imw_value - I * (2 * np.pi * f - rew_value)) 
        + exp(-I * phim_value - I * m * phiSH) / (imw_value - I * (2 * np.pi * f + rew_value))
    ))
    
    hcross_value = (M * TSUN / (2 * dl * Mpc / clight) * I * Am_value * Ycross(l, m, iota) * (
        exp(I * phim_value + I * m * phiSH) / (imw_value - I * (2 * np.pi * f - rew_value)) 
        - exp(-I * phim_value - I * m * phiSH) / (imw_value - I * (2 * np.pi * f + rew_value))
    ))
    
    # Usa solo Am_value come chiave
    hplus_dict[Am_value] = hplus_value
    hcross_dict[Am_value] = hcross_value
    
    h_value = Fplus * hplus_value + Fcross * hcross_value
    
    # Salva h nei dizionari con la chiave Am_value
    h_dict[Am_value] = h_value


# In[4]:


h220 = njit(sig)(lambdify([paramList_all, f], h_dict[A220]))
h221 = njit(sig)(lambdify([paramList_all, f], h_dict[A221]))
h210 = njit(sig)(lambdify([paramList_all, f], h_dict[A210]))
h211 = njit(sig)(lambdify([paramList_all, f], h_dict[A211]))
h330 = njit(sig)(lambdify([paramList_all, f], h_dict[A330]))
h331 = njit(sig)(lambdify([paramList_all, f], h_dict[A331]))
h320 = njit(sig)(lambdify([paramList_all, f], h_dict[A320]))
h440 = njit(sig)(lambdify([paramList_all, f], h_dict[A440]))
hr220 = njit(sig)(lambdify([paramList_all, f], h_dict[Ar220]))
hr210 = njit(sig)(lambdify([paramList_all, f], h_dict[Ar210]))
hNL = njit(sig)(lambdify([paramList_all, f], h_dict[ANL]))
hNL2 = njit(sig)(lambdify([paramList_all, f], h_dict[ANL2]))


# In[5]:


# This function build a list of parameters from the modes amplitudes and phases to feed integrands
def get_params(A220, phi220, omega220, A221, phi221, omega221, A210, phi210, omega210, A211, phi211, omega211, A330, phi330, omega330, A331, phi331, omega331, A320, phi320, omega320, A440, phi440, omega440, Ar220, phir220, omegar220, Ar210, phir210, omegar210, ANL, phiNL, ANL2, phiNL2, M, theta, phi, psi, phiSH, iota, dl):
    params = []
    for mode in linearModes:
        if mode == '220':
            params += [A220, phi220, np.real(omega220), np.imag(omega220)]
        elif mode == '221':
            params += [A221, phi221, np.real(omega221), np.imag(omega221)]
        elif mode == '210':
            params += [A210, phi210, np.real(omega210), np.imag(omega210)]
        elif mode == '330':
            params += [A330, phi330, np.real(omega330), np.imag(omega330)]
        elif mode == '440':
            params += [A440, phi440, np.real(omega440), np.imag(omega440)]
        elif mode == '211':
            params += [A211, phi211, np.real(omega211), np.imag(omega211)]
        elif mode == '331':
            params += [A331, phi331, np.real(omega331), np.imag(omega331)]
        elif mode == '320':
            params += [A320, phi320, np.real(omega320), np.imag(omega320)]
        elif mode == 'r220':
            params += [Ar220, phir220, np.real(omegar220), np.imag(omegar220)]
        elif mode == 'r210':
            params += [Ar210, phir210, np.real(omegar210), np.imag(omegar210)]
        else:
            raise Exception('Mode not implemented yet')
    if (includeNL==1 or includeNL==2):
        params += [ANL, phiNL, 2*np.real(omega220), 2*np.imag(omega220)]
        params += [ANL2, phiNL2, np.real(omega220+omega330), np.imag(omega220+omega330)]
    params += [M, theta, phi, psi, phiSH, iota, dl]
    return params


# In[6]:


def snr220(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h220(data, f))**2 + np.abs(h220(argsRotated, f))**2)

def snr221(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h221(data, f))**2 + np.abs(h221(argsRotated, f))**2)

def snr210(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h210(data, f))**2 + np.abs(h210(argsRotated, f))**2)

def snr211(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h211(data, f))**2 + np.abs(h211(argsRotated, f))**2)

def snr330(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h330(data, f))**2 + np.abs(h330(argsRotated, f))**2)

def snr331(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h331(data, f))**2 + np.abs(h331(argsRotated, f))**2)

def snr320(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h320(data, f))**2 + np.abs(h320(argsRotated, f))**2)

def snr440(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(h440(data, f))**2 + np.abs(h440(argsRotated, f))**2)

def snrr220(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(hr220(data, f))**2 + np.abs(hr220(argsRotated, f))**2)

def snrr210(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(hr210(data, f))**2 + np.abs(hr210(argsRotated, f))**2)

def snrNL(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(hNL(data, f))**2 + np.abs(hNL(argsRotated, f))**2)

def snrNL2(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(hNL2(data, f))**2 + np.abs(hNL2(argsRotated, f))**2)


# In[7]:


def APmodes(N,m1, m2, a1, a2, alpha, beta, gamma):
    (A220, phi220, A221, phi221, A210, phi210, A211, phi211, A330, phi330, A331, phi331, A320, phi320, A440, phi440, Ar220, phir220, Ar210, phir210, ANL, phiNL, ANL2, phiNL2) = QNMAmpl(m1, m2, a1, a2, alpha, beta, gamma)
    
    ampl = [
    (Symbol('A220'), A220),
    (Symbol('A221'), A221),
    (Symbol('A210'), A210),
    (Symbol('A211'), A211),
    (Symbol('A330'), A330),
    (Symbol('A331'), A331),
    (Symbol('A320'), A320),
    (Symbol('A440'), A440),
    (Symbol('Ar220'), Ar220),
    (Symbol('Ar210'), Ar210),
    (Symbol('ANL'), ANL),
    (Symbol('ANL2'), ANL2)
    ]

    sorted_ampl = sorted(ampl, key=lambda x: abs(x[1]), reverse=True)
    selected_terms = sorted_ampl[:N]
    ampl_new = [item[0] for item in selected_terms]
    ap_modes = [item for item in paramList_modes if item[4].name in [sym.name for sym in ampl_new]]
    
    return ap_modes


# In[8]:


def APmodes_2(N, m1, m2, a1, a2, alpha, beta, gamma, theta, phi, psi, phiSH, iota, dl):
    (A220, phi220, A221, phi221, A210, phi210, A211, phi211, A330, phi330, A331, phi331, A320, phi320, A440, phi440, Ar220, phir220, Ar210, phir210, ANL, phiNL, ANL2, phiNL2) = QNMAmpl(m1, m2, a1, a2, alpha, beta, gamma)
    
    M, afin = remnantMassSpin(m1, m2, a1, a2, alpha, beta, gamma)
    
    omega220 = QNM_freq_highAccuracy(2, 2, 0, afin)/M/TSUN
    omega221 = QNM_freq_highAccuracy(2, 2, 1, afin)/M/TSUN
    omega210 = QNM_freq_highAccuracy(2, 1, 0, afin)/M/TSUN
    omega211 = QNM_freq_highAccuracy(2, 1, 1, afin)/M/TSUN
    omega330 = QNM_freq_highAccuracy(3, 3, 0, afin)/M/TSUN
    omega331 = QNM_freq_highAccuracy(3, 3, 1, afin)/M/TSUN
    omega320 = QNM_freq_highAccuracy(3, 2, 0, afin)/M/TSUN
    omega440 = QNM_freq_highAccuracy(4, 4, 0, afin)/M/TSUN
    omegar220 = -np.conjugate(QNM_freq_highAccuracy(2, -2, 0, afin))/M/TSUN
    omegar210 = -np.conjugate(QNM_freq_highAccuracy(2, -1, 0, afin))/M/TSUN
    
    
    pp = get_params(A220, phi220, omega220, A221, phi221, omega221, A210, phi210, omega210, A211, phi211, omega211, A330, phi330, omega330, A331, phi331, omega331, A320, phi320, omega320, A440, phi440, omega440, Ar220, phir220, omegar220, Ar210, phir210, omegar210, ANL, phiNL, ANL2, phiNL2, M, theta, phi, psi, phiSH, iota, dl)
    
    #print(pp)
    
    sol220, err220 = integrate.quad(snr220, fmin, fmax, args=(np.array(pp),))
    sol221, err221 = integrate.quad(snr221, fmin, fmax, args=(np.array(pp),))
    sol210, err210 = integrate.quad(snr210, fmin, fmax, args=(np.array(pp),))
    sol211, err211 = integrate.quad(snr211, fmin, fmax, args=(np.array(pp),))
    sol330, err330 = integrate.quad(snr330, fmin, fmax, args=(np.array(pp),))
    sol331, err331 = integrate.quad(snr331, fmin, fmax, args=(np.array(pp),))
    sol320, err320 = integrate.quad(snr320, fmin, fmax, args=(np.array(pp),))
    sol440, err440 = integrate.quad(snr440, fmin, fmax, args=(np.array(pp),))
    solr220, errr220 = integrate.quad(snrr220, fmin, fmax, args=(np.array(pp),))
    solr210, errr210 = integrate.quad(snrr210, fmin, fmax, args=(np.array(pp),))
    solNL, errNL = integrate.quad(snrNL, fmin, fmax, args=(np.array(pp),))
    solNL2, errNL2 = integrate.quad(snrNL2, fmin, fmax, args=(np.array(pp),))
    
    #compute SNR for single modes
     
    
    ampl = [
    (Symbol('A220'), np.sqrt(sol220)),
    (Symbol('A221'), np.sqrt(sol221)),
    (Symbol('A210'), np.sqrt(sol210)),
    (Symbol('A211'), np.sqrt(sol211)),
    (Symbol('A330'), np.sqrt(sol330)),
    (Symbol('A331'), np.sqrt(sol331)),
    (Symbol('A320'), np.sqrt(sol320)),
    (Symbol('A440'), np.sqrt(sol440)),
    (Symbol('Ar220'), np.sqrt(solr220)),
    (Symbol('Ar210'), np.sqrt(solr210)),
    (Symbol('ANL'), np.sqrt(solNL)),
    (Symbol('ANL2'), np.sqrt(solNL2))
    ]

    sorted_ampl = sorted(ampl, key=lambda x: abs(x[1]), reverse=True)
    selected_terms = sorted_ampl[:N]
    ampl_new = [item[0] for item in selected_terms]
    ap_modes = [item for item in paramList_modes if item[4].name in [sym.name for sym in ampl_new]]
    
    return ap_modes


# In[9]:


#APmodes_2(4, 0.712903E+05 ,0.551872E+05, 0.145365E+00, 0.964189E+00, 0.549852E-01, 0.103755E+00, 0.499749E-01, 1, 1, 1, 1, 1, 100)


# In[11]:


#Define the full GR ringdown template

#Define hplus and hcross by summing over modes
hplus = 0
hcross = 0
for mode in paramList_modes:
    (l, m, n, mirror, Am, phim, rew, imw) = mode
    hplus += M*TSUN/(2*dl*Mpc/clight)*Am*Yplus(l, m, iota)*(
        exp(I*phim+I*m*phiSH)/(imw-I*(2*np.pi*f-rew)) 
       +exp(-I*phim-I*m*phiSH)/(imw-I*(2*np.pi*f+rew)))
    hcross += M*TSUN/(2*dl*Mpc/clight)*I*Am*Ycross(l, m, iota)*(
        exp(I*phim+I*m*phiSH)/(imw-I*(2*np.pi*f-rew)) 
       -exp(-I*phim-I*m*phiSH)/(imw-I*(2*np.pi*f+rew)))

# include all QQNMs if needed
if (includeNL==3):
    for mode1 in paramList_modes:
        (l1, m1, n1, mirror1, Am1, phim1, rew1, imw1) = mode1
        for mode2 in paramList_modes:
            (l2, m2, n2, mirror2, Am2, phim2, rew2, imw2) = mode2
            m = m1 + m2
            for l in range(max(abs(l1-l2), m), l1+l2):
                try:
                    ratio = QuadraticQNM_equatorialSym(l, l1, l2, m1, m2, n1, n2, mirror1, mirror2).NLRatio()
                    #print(ratio)
                    #assert (not math.isnan(ratio))
                    Am = abs(ratio)*Am1*Am2
                    phim = np.angle(ratio) + phim1 + phim2
                    rew = rew1 + rew2
                    imw = imw1 + imw2
                    hplus += M*TSUN/(2*dl*Mpc/clight)*Am*Yplus(l, m, iota)*(
                        exp(I*phim+I*m*phiSH)/(imw-I*(2*np.pi*f-rew)) 
                       +exp(-I*phim-I*m*phiSH)/(imw-I*(2*np.pi*f+rew)))
                    hcross += M*TSUN/(2*dl*Mpc/clight)*I*Am*Ycross(l, m, iota)*(
                        exp(I*phim+I*m*phiSH)/(imw-I*(2*np.pi*f-rew)) 
                       -exp(-I*phim-I*m*phiSH)/(imw-I*(2*np.pi*f+rew)))
                except Exception as e:
                    print(e)


# Project hplus and hcross on detector antenna pattern functions

h=Fplus*hplus+Fcross*hcross
hfun = njit(sig)(lambdify([paramList_all, f], h)) #Function generated from scipy, optimized by numba. frequency is a separate argument for the function because it will be useful later on to define an integrand.


# In[12]:


derivatives=[]
for param in paramList_derivatives:
    derivatives += [(param,njit(sig)(lambdify([paramList_all, f], diff(h, param))))]


# In[13]:


def ordered_derivatives(N, m1, m2, a1, a2, alpha, beta, gamma):
    # Crea un dizionario che mappa l'ampiezza (come A220, A221, ...) ai loro indici
    # per rispettare l'ordine di `order_criteria`
    order_criteria = APmodes(N,m1, m2, a1, a2, alpha, beta, gamma)
    #ordered_dict = {item[4]: item for item in order_criteria}

    # Filtra e ordina gli elementi da `derivatives` in base agli indici definiti in `order_criteria`
    selected_derivatives = []
    
    #print(order_criteria)
    # Per ogni elemento in `order_criteria`, verifica se l'ampiezza è presente in `derivatives`
    for criteria in order_criteria:
        amplitude = criteria[4]  
        for derivative in derivatives:
            if derivative[0] == amplitude:
                selected_derivatives.append(derivative[1])  
                
                for phi in derivatives:
                    if phi[0] == criteria[5]:  
                        selected_derivatives.append(phi[1])  
                        break  
                
                for reomega in derivatives:
                    if reomega[0] == criteria[6]:  
                        selected_derivatives.append(reomega[1])  
                        break  
                for imomega in derivatives:
                    if imomega[0] == criteria[7]:  
                        selected_derivatives.append(imomega[1])  
                        break  
                break  

    return selected_derivatives


# In[14]:


def integrandSNR(f, data): #data is an array containing all parameters

    # Detector rotated by pi/4, the -5th argument corresponds to phi
    argsRotated = data.copy()
    argsRotated[-5] = argsRotated[-5] - np.pi/4 
    
    return 4/Sn(f,4)*(np.abs(hfun(data, f))**2 + np.abs(hfun(argsRotated, f))**2)


# In[15]:


################## COMPUTING FISHER AND SNR ####################



# Compute Fisher and SNR from initial parameters of the BBH (masses, spins, angles, distance)
# alpha, beta, gamma refer to projections of the spins of the initial BHs, cf e.g. 1206.3803 and 1605.01938
# !!! CAREFUL here m1, m2 are the detector-frame masses (=source frame mass*(1+z))

def compute_fisher_SNR(N, m1, m2, a1, a2, alpha, beta, gamma, theta, phi, psi, phiSH, iota, dl):
    # Get remnant mass and spin from initial conditions
    M, afin = remnantMassSpin(m1, m2, a1, a2, alpha, beta, gamma)
    # Get QNM amplitudes and phases from initial conditions
    (A220, phi220, A221, phi221, A210, phi210, A211, phi211, A330, phi330, A331, phi331, A320, phi320, A440, phi440, Ar220, phir220, Ar210, phir210, ANL, phiNL, ANL2, phiNL2) = QNMAmpl(m1, m2, a1, a2, alpha, beta, gamma)
    # Get QNM freqs
    omega220 = QNM_freq_highAccuracy(2, 2, 0, afin)/M/TSUN
    omega221 = QNM_freq_highAccuracy(2, 2, 1, afin)/M/TSUN
    omega210 = QNM_freq_highAccuracy(2, 1, 0, afin)/M/TSUN
    omega211 = QNM_freq_highAccuracy(2, 1, 1, afin)/M/TSUN
    omega330 = QNM_freq_highAccuracy(3, 3, 0, afin)/M/TSUN
    omega331 = QNM_freq_highAccuracy(3, 3, 1, afin)/M/TSUN
    omega320 = QNM_freq_highAccuracy(3, 2, 0, afin)/M/TSUN
    omega440 = QNM_freq_highAccuracy(4, 4, 0, afin)/M/TSUN
    omegar220 = -np.conjugate(QNM_freq_highAccuracy(2, -2, 0, afin))/M/TSUN
    omegar210 = -np.conjugate(QNM_freq_highAccuracy(2, -1, 0, afin))/M/TSUN
    
    amplitude_values = {
    'A220': A220,
    'A221': A221,
    'A210': A210,
    'A211': A211,
    'A330': A330,
    'A331': A331,   
    'A320': A320,
    'A440': A440,
    'Ar220': Ar220,
    'Ar210': Ar210,
    'ANL': ANL,
    'ANL2': ANL2
    }
    
    #define a reduced set of modes:
    
    ap_modes = APmodes_2(N, m1, m2, a1, a2, alpha, beta, gamma, theta, phi, psi, phiSH, iota, dl)
    ap_modes_names = [mode[4].name for mode in ap_modes]
    unwanted_modes = [mode for mode in paramList_modes if mode[4].name not in ap_modes_names]
    
    numerical_modes = [
        (mode[0], mode[1], mode[2], mode[3], amplitude_values.get(mode[4].name, mode[4]), mode[5], mode[6], mode[7]) 
        for mode in unwanted_modes]
    
    #define derivative list:
    dd = ordered_derivatives(N, m1, m2, a1, a2, alpha, beta, gamma)
    
    
    #define Fisher size:
    fisher_dim = 4*N
    
    
    def integrandFisher(f, data): #data is an array containing all parameters
        i = int(data[0])
        j = int(data[1])
        args = data[2:]

        # Detector rotated by pi/4, the -5th argument corresponds to phi
        argsRotated = args.copy()
        argsRotated[-5] = argsRotated[-5] - np.pi/4 
        
        return 4/Sn(f,4)*np.real(dd[i](args, f)*np.conjugate(dd[j](args, f))
          +dd[i](argsRotated, f)*np.conjugate(dd[j](argsRotated, f)))
    
    def integrandCV(f, data):
        i = int(data[0])
        
        ln = int((len(data)-1)/2)
        args = data[1:ln+1]
        args_full = data[ln+1:]
        
        # Detector rotated by pi/4, the -5th argument corresponds to phi
        argsRotated = args.copy()
        argsRotated[-5] = argsRotated[-5] - np.pi/4 
        
        argsRotated_full = args_full.copy()
        argsRotated_full[-5] = argsRotated_full[-5] - np.pi/4 
        
        return 4/Sn(f,4)*np.real(dd[i](args, f)*np.conjugate(hfun(args_full, f)-hfun(args, f))
          +(hfun(argsRotated_full, f)-hfun(argsRotated, f))*np.conjugate(dd[i](argsRotated, f)))
    
    # Put all the param in a list to feed to the Fisher functions
    #params = [A220, phi220, np.real(omega220), np.imag(omega220), M, theta, phi, psi, phiSH, iota, dl]
    params = get_params(A220, phi220, omega220, A221, phi221, omega221, A210, phi210, omega210, A211, phi211, omega211, A330, phi330, omega330, A331, phi331, omega331, A320, phi320, omega320, A440, phi440, omega440, Ar220, phir220, omegar220, Ar210, phir210, omegar210, ANL, phiNL, ANL2, phiNL2, M, theta, phi, psi, phiSH, iota, dl)
    
    
    zero_ampl = [mode[4] for mode in numerical_modes]  # Extract amplitudes (ex: A320, Ar220, Ar210)
    #print('zero_ampl:',zero_ampl)
    paramList_red = params.copy()
    for k in range(len(paramList_red)):
        if paramList_red[k] in zero_ampl:
            paramList_red[k] = 0.0  # set amplitude to zero
    
    #print('paramList_red:',paramList_red)
    
    params_red = paramList_red
    params_fisher = np.array([0,0]+params_red)
    params_cv = np.array([0]+params_red+params)

    #print('intagrand_cv:',integrandCV(1e-3,params_cv))
    #print('params_red',params_red)
    #print('params',params)
    
    # Initialize fisher and cov as zero matrices
    fisher = np.zeros((fisher_dim, fisher_dim))
    cov = np.zeros((fisher_dim, fisher_dim))
    
    #Initialize the vector of Cutler-Vallisneri and theoretical errors
    cv = np.zeros(fisher_dim)
    dtheta = np.zeros(fisher_dim)
    
    
    # First compute the SNR with an integral
    sol, err = integrate.quad(integrandSNR, fmin, fmax, args=(np.array(params_red),))
    SNR = np.sqrt(sol)

    #print('first integral done')
    
    #If SNR is too small or integration unsuccessful it's not even worth computing Fisher
    if (SNR < 1.) or (abs(err/(sol+epsiloncond))>0.1):
        fisher = np.nan * np.ones((fisher_dim, fisher_dim))
        cov = np.nan * np.ones((fisher_dim, fisher_dim))
        return (SNR, fisher, cov)
    
    #print('Fisher:',integrandFisher(1e-3, params_fisher))
    
    # Now we loop over all params to compute Fisher
    totSuccess=True # Useful to break the loop in case integration fails
    for i in range(fisher_dim):
        #print(i)
        for j in range(i, fisher_dim):
            params_fisher[0] = i
            params_fisher[1] = j
            sol, err = integrate.quad(integrandFisher, fmin, fmax, args=(params_fisher,))
            if (abs(err/(sol+epsiloncond))>0.1):
                print('Integration unsuccessful')
                totSuccess = False
                break
            fisher[i,j] = sol
            fisher[j,i] = sol
            
    for i in range(fisher_dim):
        params_cv[0] = i
        sol, err = integrate.quad(integrandCV, fmin, fmax, args=(params_cv,))
        if (abs(err/(sol+epsiloncond))>0.1):
            print('Integration unsuccessful')
            totSuccess = False
            break
        cv[i] = sol


    #Compute cov matrix; eliminate cases where there has been numerical integration errors
    if not totSuccess:
        fisher = np.nan * np.ones((fisher_dim, fisher_dim))
        cov = np.nan * np.ones((fisher_dim, fisher_dim))
        cv = np.nan * np.ones(fisher_dim)
        dtheta = np.nan * np.ones(fisher_dim)
        
    else:
        fishercond = fisher + epsiloncond*np.identity(fisher_dim)
        cov = np.linalg.inv(fishercond)
        dtheta = np.dot(cov,cv)

    return (SNR, fisher, cov, dtheta, ap_modes)


# In[52]:


def FindTemplate(m1, m2, a1, a2, alpha, beta, gamma, theta, phi, psi, phiSH, iota, dl):
    nn = 1
    while nn < 13:
        print(nn)
        a,b,c,d,e = compute_fisher_SNR(nn, m1, m2, a1, a2, alpha, beta, gamma, theta, phi, psi, phiSH, iota, dl)
        if np.abs(d[0]) < np.sqrt(c[0,0]):
            break
        else:
            nn = nn+1
    modes = [(l, m, n) for (l, m, n, mirror, Am, phim, rew, imw) in e]
    print('Modes=', modes)


# In[53]:


FindTemplate(0.712903E+06 ,0.551872E+06, 0.145365E+00, 0.964189E+00, 0.549852E-01, 0.103755E+00, 0.499749E-01, 1, 1, 1, 1, 1, 0.127082E+05)


# In[ ]:





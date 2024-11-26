import numpy as np
from QNM_utilities import *
from sympy import *
from sensitivity import Sn
import scipy.integrate as integrate
import pandas as pd
from multiprocessing import Pool
import numba as nb
from numba import cfunc, jit, njit, carray
from numba.types import intc, CPointer, complex128
from numba.types import float64 as f64
from NumbaQuadpack import quadpack_sig, dqags

#####CONSTANTS
TSUN = 4.9169e-6 #Mass of the sun converted in seconds GM/c**3
clight=2.99792458e8
Mpc=3.0857e22 #m
A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, f, dl = symbols('A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, f, dl', real=True)
epsiloncond=1E-9 #epsilon parameter for conditioning fisher matrix
fmin = 1E-5
fmax = 1. #Frequency bounds for LISA
sig = complex128(f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64,f64) #Signature for numba functions
totListParams = [A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, f, dl]


#Define the QNM frequencies
omega220 = QNM_freq(2, 2, 0, chi)/M/TSUN
omega221 = QNM_freq(2, 2, 1, chi)/M/TSUN
omega210 = QNM_freq(2, 1, 0, chi)/M/TSUN
omega330 = QNM_freq(3, 3, 0, chi)/M/TSUN
omega440 = QNM_freq(4, 4, 0, chi)/M/TSUN

freq220=lambdify([M, chi], re(omega220)/2/np.pi)


#Define + and - spherical harmonics
Y22 = 1/2*sqrt(5/np.pi)*sin(iota/2)**4
Y2m2 = 1/2*sqrt(5/np.pi)*cos(iota/2)**4

Y21 = 1/4*sqrt(5/np.pi)*(1 + cos(iota))*sin(iota)
Y2m1 = 1/2*sqrt(5/np.pi)*sin(iota/2)**2*sin(iota)

Y33 = -sqrt(21/(2*np.pi))*cos(iota/2)**5*sin(iota/2)
Y3m3 = 1/2*sqrt(21/(2*np.pi))*sin(iota/2)**4*sin(iota)

Y44 = 3/64*sqrt(7/np.pi)*sin(iota)**6/sin(iota/2)**4
Y4m4 = 3/4*sqrt(7/np.pi)*sin(iota)**2*sin(iota/2)**4


#Define hplus and hcross
hplus=M*TSUN/(2*dl*Mpc/clight)*(
    A220*(Y22+Y2m2)*(exp(I*phi220+2*I*phiSH)/(im(omega220)-I*(2*np.pi*f-re(omega220))) + exp(-I*phi220-2*I*phiSH)/(im(omega220)-I*(2*np.pi*f+re(omega220))) )
    + A221*(Y22+Y2m2)*(exp(I*phi221+2*I*phiSH)/(im(omega221)-I*(2*np.pi*f-re(omega221))) + exp(-I*phi221-2*I*phiSH)/(im(omega221)-I*(2*np.pi*f+re(omega221))) )
    + A210*(Y21+Y2m1)*(exp(I*phi210+I*phiSH)/(im(omega210)-I*(2*np.pi*f-re(omega210))) + exp(-I*phi210-I*phiSH)/(im(omega210)-I*(2*np.pi*f+re(omega210))) )
    + A330*(Y33-Y3m3)*(exp(I*phi330+3*I*phiSH)/(im(omega330)-I*(2*np.pi*f-re(omega330))) + exp(-I*phi330-3*I*phiSH)/(im(omega330)-I*(2*np.pi*f+re(omega330))) )
    + ANL*(Y44+Y4m4)*(exp(I*phiNL+4*I*phiSH)/(2*im(omega220)-I*(2*np.pi*f-2*re(omega220))) + exp(-I*phiNL-4*I*phiSH)/(2*im(omega220)-I*(2*np.pi*f+2*re(omega220))) )
    + A440*(Y44+Y4m4)*(exp(I*phi440+4*I*phiSH)/(im(omega440)-I*(2*np.pi*f-re(omega440))) + exp(-I*phi440-4*I*phiSH)/(im(omega440)-I*(2*np.pi*f+re(omega440))) )
)
hcross=M*TSUN/(2*dl*Mpc/clight)*I*(
    A220*(Y22-Y2m2)*(exp(I*phi220+2*I*phiSH)/(im(omega220)-I*(2*np.pi*f-re(omega220))) - exp(-I*phi220-2*I*phiSH)/(im(omega220)-I*(2*np.pi*f+re(omega220))) )
    + A221*(Y22-Y2m2)*(exp(I*phi221+2*I*phiSH)/(im(omega221)-I*(2*np.pi*f-re(omega221))) - exp(-I*phi221-2*I*phiSH)/(im(omega221)-I*(2*np.pi*f+re(omega221))) )
    + A210*(Y21-Y2m1)*(exp(I*phi210+I*phiSH)/(im(omega210)-I*(2*np.pi*f-re(omega210))) - exp(-I*phi210-I*phiSH)/(im(omega210)-I*(2*np.pi*f+re(omega210))) )
    + A330*(Y33+Y3m3)*(exp(I*phi330+3*I*phiSH)/(im(omega330)-I*(2*np.pi*f-re(omega330))) - exp(-I*phi330-3*I*phiSH)/(im(omega330)-I*(2*np.pi*f+re(omega330))) )
    + ANL*(Y44-Y4m4)*(exp(I*phiNL+4*I*phiSH)/(2*im(omega220)-I*(2*np.pi*f-2*re(omega220))) - exp(-I*phiNL-4*I*phiSH)/(2*im(omega220)-I*(2*np.pi*f+2*re(omega220))) )
    + A440*(Y44-Y4m4)*(exp(I*phi440+4*I*phiSH)/(im(omega440)-I*(2*np.pi*f-re(omega440))) - exp(-I*phi440-4*I*phiSH)/(im(omega440)-I*(2*np.pi*f+re(omega440))) )
)

# Project hplus and hcross on detector antenna pattern functions
Fplus=np.sqrt(3)/2*0.5*(cos(2*psi)*(1+cos(theta)**2)*cos(2*phi) - sin(2*psi)*cos(theta)*sin(2*phi))
Fcross=np.sqrt(3)/2*0.5*(sin(2*psi)*(1+cos(theta)**2)*cos(2*phi) + cos(2*psi)*cos(theta)*sin(2*phi))
h=Fplus*hplus+Fcross*hcross
hfun = njit(sig)(lambdify(totListParams, h)) #Function optimized for numba


#Define derivatives of wavefunction wrt parameters
derivatives=[]
listparams=[A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL]
nbparams=len(listparams)

derA220 = njit(sig)(lambdify(totListParams, diff(h, A220)))
derA221 = njit(sig)(lambdify(totListParams, diff(h, A221)))
derA210 = njit(sig)(lambdify(totListParams, diff(h, A210)))
derA330 = njit(sig)(lambdify(totListParams, diff(h, A330)))
derA440 = njit(sig)(lambdify(totListParams, diff(h, A440)))
derANL = njit(sig)(lambdify(totListParams, diff(h, ANL)))
derphi220 = njit(sig)(lambdify(totListParams, diff(h, phi220)))
derphi221 = njit(sig)(lambdify(totListParams, diff(h, phi221)))
derphi210 = njit(sig)(lambdify(totListParams, diff(h, phi210)))
derphi330 = njit(sig)(lambdify(totListParams, diff(h, phi330)))
derphi440 = njit(sig)(lambdify(totListParams, diff(h, phi440)))
derphiNL = njit(sig)(lambdify(totListParams, diff(h, phiNL)))

@njit
def derivativeFun(i):
    if i==0:
        return derA220
    elif i==1:
        return derA221
    elif i==2:
        return derA210
    elif i==3:
        return derA330
    elif i==4:
        return derA440
    elif i==5:
        return derANL
    elif i==6:
        return derphi220
    elif i==7:
        return derphi221
    elif i==8:
        return derphi210
    elif i==9:
        return derphi330
    elif i==10:
        return derphi440
    elif i==11:
        return derphiNL
    else:
        raise Exception("Problem with derivative number in Fisher matrix")
        

### Define integrand for Fisher. 2 detectors with phi rotated by Pi/4, cf https://arxiv.org/abs/gr-qc/9703068
### Integrands are optimized for use in Numba functions, so they use c pointers

@nb.cfunc(quadpack_sig)
def integrandFisher(f, data_):
    args = carray(data_, 22)
    ifl, jfl, A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl = args
    i = int(ifl)
    j = int(jfl)
    
    return 4/Sn(f,4)*np.real(derivativeFun(i)(A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, f, dl)*np.conjugate(derivativeFun(j)(A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, f, dl))
           +derivativeFun(i)(A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi-np.pi/4, psi, phiSH, iota, f, dl)*np.conjugate(derivativeFun(j)(A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi-np.pi/4, psi, phiSH, iota, f, dl)))

ptrFisher = integrandFisher.address

#Computes one element of Fisher matrix
@njit
def compute_fisher_element(i, j, A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl):
    data = np.array([i, j, A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl], dtype=np.float64)
    sol, abserr, success = dqags(ptrFisher, fmin, fmax, data = data)
    if not success:
        #print('Integration unsuccessful for params A220={}, M={}, chi= {}, dl= {}'.format(A220, M, chi, dl))
        print('Integration unsuccessful')
    return (success, sol)


    

###Define integrand for SNR. 2 detectors with phi rotated by Pi/4  

@nb.cfunc(quadpack_sig)
def integrandSNR(f, data_):
    args = carray(data_, 20)
    A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl = args
    
    return 4/Sn(f,4)*(np.abs(hfun(A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, f, dl))**2
                     + np.abs(hfun(A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi-np.pi/4, psi, phiSH, iota, f, dl))**2)

ptrSNR = integrandSNR.address


@njit
def compute_SNR(A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl):
    data = np.array([A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl], dtype=np.float64)
    sol, abserr, success = dqags(ptrSNR, fmin, fmax, data = data)
    if not success:
        #print('Integration unsuccessful for params A220={}, M={}, chi= {}, dl= {}'.format(A220, M, chi, dl))
        print('Integration unsuccessful')
    return (success, np.sqrt(sol))
    
    
    
#Computes SNR, Fisher and its inverse for full catalogue
@njit
def compute_fisher_SNR_cat(lencat, A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl):
    fisher=np.zeros((lencat, nbparams, nbparams))
    cov = np.zeros((lencat, nbparams, nbparams))
    SNR = np.zeros(lencat)
    for k in range(lencat):
        (success, snr) = compute_SNR(A220[k], A221[k], A210[k], A330[k], A440[k], ANL[k], phi220[k], phi221[k], phi210[k], phi330[k], phi440[k], phiNL[k], M[k], chi[k], theta[k], phi[k], psi[k], phiSH[k], iota[k], dl[k])
        if success:
            SNR[k] = snr
        else:
            SNR[k] = np.nan
            
        #If SNR is too small or undefined it's not even worth computing Fisher
        if snr < 1. or not success:
            fisher[k] = np.nan * np.ones(nbparams)
            cov[k] = np.nan * np.ones(nbparams)
            continue
            
            
        totSuccess=True
        for i in range(nbparams):
            for j in range(i, nbparams):
                (success, res)=compute_fisher_element(i,j, A220[k], A221[k], A210[k], A330[k], A440[k], ANL[k], phi220[k], phi221[k], phi210[k], phi330[k], phi440[k], phiNL[k], M[k], chi[k], theta[k], phi[k], psi[k], phiSH[k], iota[k], dl[k])
                if not success:
                    totSuccess = False
                    break
                fisher[k,i,j]=res
                fisher[k,j,i]=res

        #Compute cov matrix; eliminate cases where there has been numerical integration errors
        if not totSuccess:
            fisher[k] = np.nan * np.ones(nbparams)
            cov[k] = np.nan * np.ones(nbparams)
        else:
            fishercond = fisher[k] + epsiloncond*np.identity(nbparams)
            cov[k] = np.linalg.inv(fishercond)
        
    return (SNR, fisher, cov)


#Computes SNR for full catalogue
# @njit
# def compute_SNR_cat(lencat, A220, A221, A210, A330, A440, ANL, phi220, phi221, phi210, phi330, phi440, phiNL, M, chi, theta, phi, psi, phiSH, iota, dl):
#     SNR = np.zeros(lencat)
#     for k in range(lencat):
#         (success, snr) = compute_SNR(A220[k], A221[k], A210[k], A330[k], A440[k], ANL[k], phi220[k], phi221[k], phi210[k], phi330[k], phi440[k], phiNL[k], M[k], chi[k], theta[k], phi[k], psi[k], phiSH[k], iota[k], dl[k])
#         if success:
#             SNR[k] = snr
#         else:
#             SNR[k] = np.nan
        
#     return SNR




######Loop over catalogues
#catnames = ['Q3d_K16', 'popIII_K16', 'Q3nod_K16', 'LSnodB20SN', 'LSnodB20noSN', 'HSnodB20SN', 'HSnodB20noSN', 'HS-nod-SN-high-accr', 'HS-nod_B12', 'LS-nod_B12']
#catnames = ['HS-nod-SN-high-accr', 'HS-nod_B12', 'LS-nod_B12']
catnames = ['Q3nod_K16']

def process_cat(num_cat):
    #Load catalogue
    cat = np.genfromtxt("catalogs/{}/raw_catalogs/catalog_1_yrs.txt.{}".format(name, num_cat),
                names=True, usecols=(0,1,2,3,4,5,6,7,8,9,10))
    lencat = len(cat)

     #compute params
    (A220, phi220, A221, phi221, A210, phi210, A330, phi330, A440, phi440, ANL, phiNL) = BertiAmpl(cat)
    remMass=remnantMass(cat)
    (theta, phi, psi, phiSH, iota) = drawAngles(cat)

    #Compute Fisher and SNR
    SNR, fisher, cov = compute_fisher_SNR_cat(lencat, A220=A220, A221=A221, A210=A210, A330=A330, A440=A440, ANL=ANL, phi220=phi220, phi221=phi221, phi210=phi210, phi330=phi330, phi440=phi440, phiNL=phiNL, M=remMass*(1+cat['z']), chi=cat['a_fin'], theta=theta, phi=phi, psi=psi, phiSH=phiSH, iota=iota, dl=cat['dLMpc'])
    

    #Write all of this in a file
    table = pd.DataFrame(
        {
            "A220": A220,
            "A221": A221,
            "A210": A210,
            "A330": A330,
            "A440": A440,
            "ANL": ANL,
            "theta": theta,
            "phi": phi,
            "psi": psi,
            "phiSH": phiSH,
            "iota": iota,
            "deltaA220": np.sqrt(cov[:,0,0]),
            "deltaA221": np.sqrt(cov[:,1,1]),
            "deltaA210": np.sqrt(cov[:,2,2]),
            "deltaA330": np.sqrt(cov[:,3,3]),
            "deltaA440": np.sqrt(cov[:,4,4]),
            "deltaANL": np.sqrt(cov[:,5,5]),
            "SNR": SNR
        }
    )

    table.to_csv("catalogs/{}/NL/{}.csv".format(name, num_cat), index=False)

    

#Do a multithread loop
for name in catnames:
    with Pool() as pool:
        pool.map(process_cat, range(1,101))
    

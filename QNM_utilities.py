#Import
import numpy as np
import pandas as pd
from numba import njit

start_time=20 #Starting time for the fit, produces a suppression factor for the amplitudes

#Get file with fits of QNM freqs from Berti's website
df = pd.read_csv("fits_QNM.dat", sep=' ', header=0)


# A quick estimate of QNM frequency, but not very accurate. Advantage: one can e.g. take symbolic derivatives with respect to the spin.

def QNM_freq_lowAccuracy(l, m, n, chi):
    #Get fitting parameters
    params=df[(df['l']==l) & (df['m']==m) & (df['n']==n)]
    omegaR = params['f1'].iloc[0] + params['f2'].iloc[0]*(1-chi)**(params['f3'].iloc[0])
    Q = params['q1'].iloc[0] + params['q2'].iloc[0]*(1-chi)**(params['q3'].iloc[0])
    return omegaR - 1j*omegaR/2/Q



#A better fit a QNM frequencies, from Berti's website

folder="QNMs/"

data220=np.genfromtxt(folder+"l2/n1l2m2.dat", usecols=(0,1,2))
data221=np.genfromtxt(folder+"l2/n2l2m2.dat", usecols=(0,1,2))
data210=np.genfromtxt(folder+"l2/n1l2m1.dat", usecols=(0,1,2))
data211=np.genfromtxt(folder+"l2/n2l2m1.dat", usecols=(0,1,2))
data330=np.genfromtxt(folder+"l3/n1l3m3.dat", usecols=(0,1,2))
data331=np.genfromtxt(folder+"l3/n2l3m3.dat", usecols=(0,1,2))
data320=np.genfromtxt(folder+"l3/n1l3m2.dat", usecols=(0,1,2))
data440=np.genfromtxt(folder+"l4/n1l4m4.dat", usecols=(0,1,2))
data220=np.genfromtxt(folder+"l2/n1l2m2.dat", usecols=(0,1,2))
data2m20=np.genfromtxt(folder+"l2/n1l2mm2.dat", usecols=(0,1,2))
data2m10=np.genfromtxt(folder+"l2/n1l2mm1.dat", usecols=(0,1,2))

@njit
def QNM_freq_highAccuracy(l,m,n,chi):
    if l==2 and m==2 and n==0:
        return np.interp(chi, data220[:,0], data220[:,1]) + 1j*np.interp(chi, data220[:,0], data220[:,2])
    elif l==2 and m==1 and n==0:
        return np.interp(chi, data210[:,0], data210[:,1]) + 1j*np.interp(chi, data210[:,0], data210[:,2])
    elif l==2 and m==2 and n==1:
        return np.interp(chi, data221[:,0], data221[:,1]) + 1j*np.interp(chi, data221[:,0], data221[:,2])
    elif l==2 and m==1 and n==1:
        return np.interp(chi, data211[:,0], data211[:,1]) + 1j*np.interp(chi, data211[:,0], data211[:,2])
    elif l==3 and m==3 and n==0:
        return np.interp(chi, data330[:,0], data330[:,1]) + 1j*np.interp(chi, data330[:,0], data330[:,2])
    elif l==3 and m==3 and n==1:
        return np.interp(chi, data331[:,0], data331[:,1]) + 1j*np.interp(chi, data331[:,0], data331[:,2])
    elif l==3 and m==2 and n==0:
        return np.interp(chi, data320[:,0], data320[:,1]) + 1j*np.interp(chi, data320[:,0], data320[:,2])
    elif l==4 and m==4 and n==0:
        return np.interp(chi, data440[:,0], data440[:,1]) + 1j*np.interp(chi, data440[:,0], data440[:,2])
    elif l==2 and m==-2 and n==0:
        return np.interp(chi, data2m20[:,0], data2m20[:,1]) + 1j*np.interp(chi, data2m20[:,0], data2m20[:,2])
    elif l==2 and m==-1 and n==0:
        return np.interp(chi, data2m10[:,0], data2m10[:,1]) + 1j*np.interp(chi, data2m10[:,0], data2m10[:,2])
    else:
        raise Exception("problem with QNM freq")


#Get the remnant BH mass and spin from the fits in 1206.3803 and 1605.01938, as a function of the initial masses and spins of the binary

@njit
def E_L_ISCO(a): #intermediate quantity defined in 1605.01938
    Z1 = 1 + (1-a**2)**(1/3.)*((1+a)**(1/3.)+(1-a)**(1/3.))
    Z2 = (3*a**2 + Z1**2)**(1/2.)
    risco = 3 + Z2 - a/abs(a)*((3-Z1)*(3+Z1+2*Z2))**(1/2.)
    Eisco = (1-2/3/risco)**(1/2.)
    Lisco = 2/3**(3/2.)*(1+2*(3*risco-2)**(1/2.))
    return (Eisco, Lisco)

@njit
def remnantMassSpin(m1, m2, a1, a2, alpha, beta, gamma):
    # Mfin=(m1+m2)*(1-0.04826-0.01559*(a1*np.cos(beta)+a2*np.cos(gamma))
    #             -0.00485*(a1*np.cos(beta)+a2*np.cos(gamma))**2) #cf 1206.3803
    if m1>m2:
        msup = m1
        minf = m2
        asup = a1
        ainf = a2
        angsup = beta
        anginf = gamma
    else:
        msup = m2
        minf = m1
        asup = a2
        ainf = a1
        angsup = gamma
        anginf = beta

    q = minf/msup
    nu = m1*m2/(m1+m2)**2
    atot = (asup*np.cos(angsup)+ainf*np.cos(anginf)*q**2)/(1+q)**2
    xi = 0.41616
    aeff = atot + nu*xi*(asup*np.cos(angsup)+ainf*np.cos(anginf))
    Eisco_atot, Lisco_atot = E_L_ISCO(atot)
    Eisco_aeff, Lisco_aeff = E_L_ISCO(aeff)

    # Mass radiated
    p0 = 0.04827
    p1 = 0.01707
    Erad = (m1+m2)*(nu*(1-Eisco_atot) + 4*nu**2*(4*p0 + 16*p1*atot*(atot+1) + Eisco_atot - 1))
    Mfin = m1 + m2 - Erad

    # Final spin
    l = abs(Lisco_aeff - 2*atot*(Eisco_aeff-1) + nu*(-3.82-1.2019*aeff-1.20764*aeff**2) + nu**2*(3.79245+1.18385*aeff+4.90494*aeff**2))
    afin = 1/(1+q)**2*(asup**2 + ainf**2*q**4 + 2*asup*ainf*q**2*np.cos(alpha) 
        + 2*l*q*(asup*np.cos(angsup)+ainf*np.cos(anginf)*q**2) + l**2*q**2)**(1/2.)
    return Mfin, afin
    

#Compute QNM amplitudes using the fits in Berti's paper ArXiv:2310.04489
#For quadratic modes, use 2410.14529
@njit
def QNMAmpl(m1, m2, a1, a2, alpha, beta, gamma):
    eta = m1*m2/(m1+m2)**2
    
    if m1>m2:
        msup = m1
        minf = m2
        asup = a1
        ainf = a2
        angsup = beta
        anginf = gamma
    else:
        msup = m2
        minf = m1
        asup = a2
        ainf = a1
        angsup = gamma
        anginf = beta
   
    massratio=msup/minf
    chip=(massratio*asup*np.cos(angsup)+ainf*np.cos(anginf))/(1+massratio)
    chim=(massratio*asup*np.cos(angsup)-ainf*np.cos(anginf))/(1+massratio)

    Mfin, afin = remnantMassSpin(m1, m2, a1, a2, alpha, beta, gamma)
    
    #Compute the factor relating total mass to remnant mass, which we have to divide Berti's fit with
    massFactor=Mfin/(m1+m2)
    
    #220 mode
    omega = QNM_freq_highAccuracy(2,2,0,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A220=eta*(4.004+1.349*chip+0.333*chim-1.325*eta**2-1.369*eta*chim+2.622*chip*chim-32.74*eta**2*chip+4.313*eta*chip**2
             -25.18*eta*chip*chim+83.37*eta**3*chip-13.39*eta**2*chip**2+58.01*eta**2*chip*chim-0.3837*eta*chip**3-0.2075*chip**4)/massFactor*np.abs(supprFactor)
    phi220 = np.angle(supprFactor)
    
    #221 mode
    omega = QNM_freq_highAccuracy(2,2,1,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A221=eta*(15.46 - 407*eta**2 + 55.43*eta*chip - 413.5*eta*chim + 14.82*chip**2 - 65.08*chip*chim + 17.99*chim**2 + 1731*eta**3 + 4245*eta**2*chim + 876.8*eta*chip*chim - 72.06*eta*chim**2 + 11.46*chip**3 + 101.2*chip*chim**2 - 2.499*chim**3 - 10310*eta**3*chim - 2485*eta**2*chip*chim - 400*eta*chip*chim**2)/massFactor*np.abs(supprFactor)
    phi221 = -(3.918 + 30.68*eta + 1.65*chip + 2.251*chim - 196.8*eta**2 - 15.94*eta*chip - 35.86*eta*chim - 0.2809*chip**2 - 2.797*chip*chim + 324.6*eta**3 + 32.04*eta**2*chip + 107*eta**2*chim + 11.19*eta*chip*chim - 0.2427*chip**3)/2 + np.angle(supprFactor)
    
    #210 mode
    omega = QNM_freq_highAccuracy(2,1,0,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A210=eta*(0.9376 * np.abs(chim) + np.sqrt(1-4*eta)*(6.697 - 148.3 * eta - 1.035 * chim + 1603 * eta**2 - 0.960 * eta * chip + 3.022 * chip * chim - 4.270 * chim**2 - 7388 * eta**3 - 37.87 * eta**2 * chim - 15.85 * eta * chip * chim + 12060 * eta**4 - 13.17 * eta * chip * chim**2 + 11.61 * eta * chim**3 - 2.666 * chip**2 * chim**2 + 4.661 * chim**4))/massFactor*np.abs(supprFactor)
    phi210 = -(4.282 + 2.075 * eta - 0.8584 * chip - 5.040 * eta * chim - 1.626 * chip * chim - 4.319 * eta**2 * chip + 21.01 * eta**2 * chim - 2.270 * eta * chip**2 + 5.414 * eta * chip * chim)/2 + np.angle(supprFactor)
    
    #211 mode
    omega = QNM_freq_highAccuracy(2,1,1,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A211=eta*(13.85 - 48.23 * eta - 6.001 * chim**2 - 671.1 * eta**2 * chim + 45.03 * eta * chim**2 + 9.536 * chip*chim**2 + 2648 * eta**3 * chim)/massFactor*np.abs(supprFactor)
    phi211= -(3.363 - 6.907 * eta - 5.204 * chip + 26.98 * eta**2 + 41.15 * eta * chip + 2.266 * chip**2 - 88.85 * eta**2 * chip - 13.29 * eta * chip**2 - 0.8613 * eta * chim**2 - 1.767 * chip**3 - 0.2526 * chim**3)/2+ np.angle(supprFactor)
    
    #330 mode
    omega = QNM_freq_highAccuracy(3,3,0,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A330=eta*(0.2115*np.abs(chim)+np.sqrt(1-4*eta)*(1.820 + 0.6007 * chip + 0.4653 * chim + 16.49 * eta**2 + 0.9369 * chip * chim - 0.2701 * chim**2 - 53.16 * eta**3 - 4.201 * eta**2 * chim  + 2.180 * eta * chip**2 - 6.289 * eta * chip * chim))/massFactor*np.abs(supprFactor)
    phi330 = -(0.08988 + 1.049 * eta * chip + 40.79 * eta**3)/2 + np.angle(supprFactor)
    
    #331 mode
    omega = QNM_freq_highAccuracy(3,3,1,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A331=eta*(9.466 - 29.78 * eta - 35.38 * chip + 404.6 * eta * chip + 62.30 * eta * chim + 35.06 * chip**2 + 36.65 * chim**2 - 1021 * eta**2 * chip - 264.3 * eta**2 * chim - 122.0 * eta * chip**2 - 155.2 * eta * chim**2 + 18.10 * chip**2 * chim)/massFactor*np.abs(supprFactor)
    phi331= -(4.984 - 1.686 * chim + 22.71 * eta * chim + 8.942 * eta**3 - 84.57 * eta**2 * chim - 6.581 * eta * chip * chim)/2+np.angle(supprFactor)
    
    #320 mode
    omega = QNM_freq_highAccuracy(3,2,0,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A320=eta*(0.7695 - 3.308 * eta - 1.446 * eta * chip - 61.87 * eta**3 + 72.14 * eta**2 * chip - 127.1 * eta**2 * chim - 2.769 * eta * chip * chim + 0.3681 * eta * chim**2 - 0.5065 * chip * chim**2 + 0.5483 * chim**3 + 293.4 * eta**4 - 527.6 * eta**3 * chip + 1110 * eta**3 * chim + 11.14 * eta**2 * chip * chim + 2.180 * eta * chip * chim**2 - 2.023 * eta * chim**3 + 1014 * eta**4 * chip - 2407 * eta**4 * chim)/massFactor*np.abs(supprFactor)
    phi320= -(-32.08 + 889.7 * eta - 81.88 * chip + 93.05 * chim - 9292 * eta**2 + 1584 * eta * chip - 1817 * eta * chim - 0.3888 * chip**2 + 40350 * eta**3 - 9588 * eta**2 * chip + 10930 * eta**2 * chim - 6.121 * eta * chim**2 - 60250 * eta**4 + 18190 * eta**3 * chip - 20600 * eta**3 * chim)/2+np.angle(supprFactor)
    
    #440 mode
    omega = QNM_freq_highAccuracy(4,4,0,afin)
    supprFactor = np.exp(-start_time*1j*omega)
    A440=eta*(0.6505 + 2.978*eta*chim + 0.4262*chip*chim + 106.1*eta**3 + 67.45*eta**2*chip - 12.08*eta**2*chim - 1.738*eta*chip*chim - 2041*eta**4 - 614.2*eta**3*chip + 5974*eta**5 + 1387*eta**4*chip)/massFactor*np.abs(supprFactor)
    phi440=-(153.6 - 6463*eta + 114700*eta**2 - 1053000*eta**3 + 5278000*eta**4 + 478.4*eta**3*chip - 13680000*eta**5 - 1960*eta**4*chip + 65.4*eta**4*chim + 14320000*eta**6)/2 + np.angle(supprFactor)
    
    #r220 mode
    omega = -np.conj(QNM_freq_highAccuracy(2,-2,0,afin))
    supprFactor = np.exp(-start_time*1j*omega)
    Ar220=eta*(0.001657 - 0.07586 * chim + 0.1762 * eta * chip + 1.358 * eta * chim + 0.1103 * chip**2 + 0.1361 * chim**2 - 0.03407 * eta**3 - 2.147 * eta**2 * chip - 7.814 * eta**2 * chim - 1.334 * eta * chip**2 - 1.295 * eta * chim**2 - 0.09387 * chip**3 - 0.01674 * chip * chim**2 + 5.870 * eta**3 * chip + 14.41 * eta**3 * chim + 3.323 * eta**2 * chip**2 + 2.948 * eta**2 * chim**2+ 0.1427 * eta * chip**3 - 0.03698 * chip**4)/massFactor*np.abs(supprFactor)
    phir220 = -(13.14 - 31.89 * eta + 5.247 * chip - 3.888 * chim
    + 12.24 * eta * chim + 2.571 * chip**2)/2+np.angle(supprFactor)
    
    #r210 mode
    omega = -np.conj(QNM_freq_highAccuracy(2,-1,0,afin))
    supprFactor = np.exp(-start_time*1j*omega)
    Ar210=eta*(0.08673 - 0.2838 * chip - 0.08817 * chim - 10.79 * eta**2 + 2.238 * eta * chip + 0.3544 * eta * chim + 0.1870 * chip * chim + 0.2696 * chim**2 + 71.95 * eta**3 - 4.639 * eta**2 * chip - 2.673 * eta * chim**2 - 0.04592 * chip**2 * chim - 138.5 * eta**4 - 3.162 * eta**2 * chip * chim + 6.734 * eta**2 * chim**2)/massFactor*np.abs(supprFactor)
    phir210 = -(9.273 - 21.85 * eta + 3.373 * chip + 14.03 * eta**2 + 7.836 * eta * chip - 3.304 * eta * chim + 3.543 * chip**2 + 3.424 * chip * chim - 22.07 * eta**2 * chip + 15.32 * eta**2 * chim - 11.25 * eta * chip * chim + 4.089 * eta * chim**2 + 2.102 * chip**3 + 1.508 * chip * chim**2)/2+np.angle(supprFactor)
    
    #NL mode 220*220, from the fits of 2410.14529
    Rpp220220 = (0.1371 - 0.005585*afin + 0.01943*afin**2 - 0.2619*afin**3 + 0.8867*afin**4
           -1.592*afin**5 + 1.412*afin**6 - 0.4997*afin**7
          )*np.exp(1j*(-0.08353 + 0.09268*afin + 0.1207*afin**2 - 0.7802*afin**3 + 2.712*afin**4
                       - 4.846*afin**5 + 4.292*afin**6 - 1.509*afin**7
                  ))

    Rpm220220 = (0.0165 - 0.0001457*afin + 0.006129*afin**2 - 0.04495*afin**3 + 0.1308*afin**4
           - 0.1975*afin**5 + 0.1517*afin**6 - 0.04564*afin**7
          )*np.exp(1j*(0.0627 - 0.1758*afin - 0.1173*afin**2 + 1.938*afin**3 - 8.759*afin**4
                       + 16.69*afin**5 - 15.12*afin**6 + 5.295*afin**7
                  ))

    ANL = np.abs(Rpp220220 + 2*Rpm220220) * A220**2
    phiNL = np.angle(Rpp220220 + 2*Rpm220220) + 2*phi220

    
    #NL mode 220*330
    Rpp330220 = ( 0.3608 + 0.02932*afin + 0.07302*afin**2 - 0.8313*afin**3
           + 2.784*afin**4 - 4.999*afin**5 + 4.432*afin**6 - 1.568*afin**7
          )*np.exp(1j*(-0.1163 + 0.09638*afin + 0.123*afin**2 - 0.709*afin**3 + 2.481*afin**4
                       - 4.433*afin**5 + 3.927*afin**6 - 1.383*afin**7
                  ))

    Rpm330220 = (0.05032 + 0.003027*afin + 0.01122*afin**2 - 0.1226*afin**3
           + 0.4119*afin**4 - 0.7302*afin**5 + 0.6395*afin**6 - 0.2213*afin**7
          )*np.exp(1j*(0.1351 - 0.04489*afin - 0.137*afin**2 + 0.8002*afin**3 - 2.83*afin**4
                       + 4.876*afin**5 - 4.211*afin**6 + 1.396*afin**7
                  ))

    Rmp330220 = (0.009198  + 0.001532*afin - 0.0002162*afin**2 + 0.003541*afin**3
           - 0.0189*afin**4 + 0.04243*afin**5 - 0.04322*afin**6 + 0.01752*afin**7
          )*np.exp(1j*(-3.005 - 0.1198*afin - 0.101*afin**2 + 0.4773*afin**3 - 2.07*afin**4
                       + 3.604*afin**5 - 3.137*afin**6 + 1.037*afin**7
                  ))

    ANL2 = np.abs(Rpp330220 + Rpm330220 - Rmp330220) * A330*A220
    phiNL2 = np.angle(Rpp330220 + Rpm330220 - Rmp330220) + phi330 + phi220
        

    return (A220, phi220, A221, phi221, A210, phi210, A211, phi211, A330, phi330, A331, phi331, A320, phi320, A440, phi440, Ar220, phir220, Ar210, phir210, ANL, phiNL, ANL2, phiNL2)





####### Utility functions for a catalog. TODO: move this in another file.

# def drawAngles(cat):
#     #Draw random sky localization, polarization and inclination angle.
#     theta = np.arccos(2*np.random.random(len(cat))-1)
#     phi = 2*np.pi*np.random.random(len(cat))
#     phiSH = 2*np.pi*np.random.random(len(cat))
#     psi = 2*np.pi*np.random.random(len(cat))
#     iota = np.arccos(2*np.random.random(len(cat))-1)
    
#     return (theta, phi, psi, phiSH, iota)

# # Compute Berti's fits for the whole catalog
# def BertiAmpl(cat):
#     A220 = np.zeros(len(cat))
#     A221 = np.zeros(len(cat))
#     A210 = np.zeros(len(cat))
#     A211 = np.zeros(len(cat))
#     A330 = np.zeros(len(cat))
#     A331 = np.zeros(len(cat))
#     A320 = np.zeros(len(cat))
#     A440 = np.zeros(len(cat))
#     Ar220 = np.zeros(len(cat))
#     Ar210 = np.zeros(len(cat))
#     ANL = np.zeros(len(cat))
#     ANL2 = np.zeros(len(cat))
#     phi220 = np.zeros(len(cat))
#     phi221 = np.zeros(len(cat))
#     phi210 = np.zeros(len(cat))
#     phi211 = np.zeros(len(cat))
#     phi330 = np.zeros(len(cat))
#     phi331 = np.zeros(len(cat))
#     phi320 = np.zeros(len(cat))
#     phi440 = np.zeros(len(cat))
#     phir220 = np.zeros(len(cat))
#     phir210 = np.zeros(len(cat))
#     phiNL = np.zeros(len(cat))
#     phiNL2 = np.zeros(len(cat))
    
#     for i in range(len(cat)):
#         res = QNMAmpl(cat['m1'][i], cat['m2'][i], cat['a1'][i], cat['a2'][i], cat['a_fin'][i], cat['beta'][i], cat['gamma'][i])
        
#         A220[i] = res[0]
#         phi220[i] = res[1]
        
#         A221[i] = res[2]
#         phi221[i] = res[3]
        
#         A210[i] = res[4]
#         phi210[i] = res[5]
        
#         A211[i] = res[6]
#         phi211[i] = res[7]
        
#         A330[i] = res[8]
#         phi330[i] = res[9]
        
#         A331[i] = res[10]
#         phi331[i] = res[11]
        
#         A320[i] = res[12]
#         phi320[i] = res[13]
        
#         A440[i] = res[14]
#         phi440[i] = res[15]
        
#         Ar220[i] = res[16]
#         phir220[i] = res[17]
        
#         Ar210[i] = res[18]
#         phir210[i] = res[19]
        
#         ANL[i] = res[20]
#         phiNL[i] = res[21]
        
#         ANL2[i] = res[22]
#         phiNL2[i] = res[23]
        
#     return (A220, phi220, A221, phi221, A210, phi210, A211, phi211, A330, phi330, A331, phi331, A320, phi320, A440, phi440, Ar220, phir220, Ar210, phir210, ANL, phiNL, ANL2, phiNL2)




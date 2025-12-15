import numpy as np
import torch
import matplotlib.pyplot as plt

import pandas as pd

import csv
from spyder_kernels.utils.iofuncs import load_dictionary

import pickle
import random
from torch import nn
from torch.autograd import Variable
import matplotlib.collections as mcoll
import seaborn as sns

path = 'clean_data3.spydata'
datas = load_dictionary(path)

# print(data)
randseed =  2025

plt.rcParams.update({
    "text.usetex": False,
    "text.latex.preamble": r"\usepackage{upgreek}"
})

np.random.seed(randseed)
random.seed(randseed)
torch.manual_seed(randseed)

class MDN(nn.Module):
    def __init__(self, n_hidden, n_gaussians):
        super(MDN, self).__init__()
        self.z_h = nn.Sequential(
            nn.Linear(7, n_hidden),# input features
            nn.Tanh(),
        )
        self.z_pi = nn.Linear(n_hidden, n_gaussians)
        self.z_sigma = nn.Linear(n_hidden, n_gaussians)
        self.z_mu = nn.Linear(n_hidden, n_gaussians)  # pi value, sigma,  mu 

    def forward(self, x):
        z_h = self.z_h(x)
        pi = nn.functional.softmax(self.z_pi(z_h), -1)
        sigma = torch.exp(self.z_sigma(z_h))
        mu = self.z_mu(z_h)
        return pi, sigma, mu


# physical law 
def initial_dislocation_density(tau0,alp,mu,b,gs,bet):
    
    rho0 = []
    for kk in range(0,len(tau0)):
        A = bet[kk]/(gs[kk])
        B = alp[kk]*(b)
        tau_bar = tau0[kk]/mu
        if (tau_bar/B)**2 - 4*A/B > 0:
            rho0.append(0.25*(tau_bar/B + np.sqrt((tau_bar/B)**2 - 4*A/B))**2)
        else:
            rho0.append(0.25*(tau_bar/B)**2)   
    return np.array(rho0)

def sigma_plastic(material_type, eps, schimd_factor_grain, gs, alp, bet, strainrate, materials, rho0, trained_model, \
                  transformer_strain, transformer_gs, transformer_strainrate,  scaler_density,scaler_YP,\
                  scaler_ShearModulus):
   #sigma_plastic(Schimd_factor, gs, alp, bet, strainrate, materials, rho0, trained_model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_LC, scaler_PR, scaler_SF, scaler_SM, scaler_V, scaler_YP, scaler_density)[0]
    # rho0 = initial_dislocation_density(Yieldpoints,alp,mu,b,gs,bet)
    mu = materials["ShearModulus"]*1e9
    b = np.array(materials['LatticeConst'])/np.sqrt(2)*1e-10
   
    SFactor = np.max(schimd_factor_grain, axis=1)
    yieldpoints =density_to_stress(rho0, alp, mu, b, gs, bet) # Yield shear stress
    
    ShearModulus  = mu * np.ones_like(gs)
    LatticeConst  = np.array(materials['LatticeConst'])*1e-10 * np.ones_like(gs)
    PoissonRatio = materials["PoissonRatio"]*  np.ones_like(gs)

    strains = eps*np.ones_like(gs)
    
    strainrates = strainrate*np.ones_like(gs)


    df_test = construct_input(gs,strains,strainrates,ShearModulus,LatticeConst,PoissonRatio,yieldpoints)
#(GS,strains,strainrates,ShearModulus,LatticeConstant,PossionRatio,Yieldpoint):
    df_test = normalizeInput(df=df_test,transformer_strain=transformer_strain, transformer_gs=transformer_gs,\
                             transformer_strainrate=transformer_strainrate, scaler_YP=scaler_YP,\
                             scaler_ShearModulus = scaler_ShearModulus)



    df_test = df_test.astype('float32')

    X = torch.from_numpy(df_test.values)
    x_test_variable = Variable(X)
    pi_den, sigma_den, mean_den = model(x_test_variable)
    
    mean_stress, dev_stress, mean_den, dev_den = distribution_stress(pi_den,sigma_den,mean_den,gs,b,alp,bet,mu, scaler_density)
    
    

    # sigma_ep = mu * bet.reshape(len(gs),1) /( gs.reshape(len(gs),1) * np.sqrt(density).reshape(len(gs),1)) + alp.reshape(len(gs),1)*mu*b * np.sqrt(density).reshape(len(gs),1)
    sigma_ep = np.array(mean_stress).reshape(len(gs),1) /SFactor.reshape(len(gs),1)
    sigma_ep_upper = np.array(np.array(mean_stress) +  np.array( dev_stress)).reshape(len(gs),1) /SFactor.reshape(len(gs),1)
    sigma_ep_lower = np.array(np.array(mean_stress) -   np.array( dev_stress)).reshape(len(gs),1) /SFactor.reshape(len(gs),1)
    upper_density = np.array(mean_den )+ np.array(dev_den)
    lower_density = np.array(mean_den )-  np.array(dev_den)
    # 

    # sigma_ep = np.where(sigma_ep > E_modulus * eps_cr.reshape(sigma_ep.shape), sigma_ep, E_modulus * eps_cr.reshape(sigma_ep.shape))
    return sigma_ep ,  np.array(mean_den), sigma_ep_upper,upper_density, sigma_ep_lower,lower_density

def sample_from_mdn(means, std_devs, mix_coeffs, num_samples=1):
    # Choose components for each sample
    components = np.random.choice(len(mix_coeffs), size=num_samples, p=mix_coeffs)

    # Generate samples for each component
    samples = np.random.normal(means[components], std_devs[components])

    return samples

def distribution_stress(pi_variable,sigma_variable,mu_variable,gs_list,b_v,alp_list,bet_list,shear_modulus, scaler_density):# unit is shear modulus
    pi_data = pi_variable.data.numpy()
    sigma_data = sigma_variable.data.numpy()
    mu_data = mu_variable.data.numpy()
    
    # upper_bar =  scaler_density.inverse_transform((np.sum(pi_data * mu_data,axis=1) + np.sqrt(np.sum(pi_data**2 * sigma_data**2,axis=1))).reshape(-1,1))
    # mu_list =  scaler_density.inverse_transform((np.sum(pi_data * mu_data,axis=1).reshape(-1,1)))
    # sigma_list = upper_bar - mu_list
    mean_stress = []
    dev_stress = []
    mean_den = []
    dev_den = []
    for n in range(len(gs_list)):
        
        alp = alp_list[n]
        bet = bet_list[n]
        gs = gs_list[n]
        n_samples = 1000  # Number of samples
        
        # for k in range(len(pi_data[0])): # how  many different distribution
        mu = mu_data[n]
        sigma = sigma_data[n]
        pi = pi_data[n]
        
        normalized_logrho = sample_from_mdn(mu, sigma, pi, n_samples)

        # gs = transformer_gs.inverse_transform(np.array(X_test['grainsize']).reshape(-1, 1))[5][0]  
        # C1, C2 = 0.57*b_v, 1.76e-3/gs   # Constants
        
        # Generate samples from the distribution of A
        logden_samples = scaler_density.inverse_transform(normalized_logrho.reshape(-1,1))
        den_samples = np.exp(logden_samples)
        
        
        mean_den.append(np.mean(den_samples))
        dev_den.append(np.std(den_samples))
        
        stress_samples =density_to_stress(den_samples,alp*np.ones_like(den_samples),shear_modulus*np.ones_like(den_samples),b_v*np.ones_like(den_samples),gs*np.ones_like(den_samples),bet*np.ones_like(den_samples))
        
        mean_stress.append(np.mean(stress_samples))
        dev_stress.append(np.std(stress_samples))
        
    return mean_stress, dev_stress, mean_den, dev_den

def sigma_elastic(eps, rho_grain,E_modulus):
    sigma_ee = E_modulus * eps
    density = rho_grain
    return sigma_ee, density


def strain_to_stress(material_type, Schimd_factor, gs, alp, bet, strainrate, materials, rho0, trained_model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, eps):
    mu = materials["ShearModulus"]*1e9
    E_modulus = 2*mu*(1+materials["PoissonRatio"])
    [s_grain_p, density, s_grain_p_upper,upper_density, s_grain_p_lower,lower_density]=\
        sigma_plastic(material_type, eps, Schimd_factor, gs, alp, bet, strainrate, materials, rho0, \
                      trained_model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_density, \
                          scaler_YP,scaler_ShearModulus)
  
    s_grain_e = sigma_elastic(eps * np.ones_like(rho0), rho0,E_modulus)[0]
   
    s_grain = np.where(s_grain_p.reshape(np.shape(s_grain_e)) < s_grain_e,
                       s_grain_p.reshape(np.shape(s_grain_e)), s_grain_e)   
    mu = materials["ShearModulus"]*1e9
    E_modulus = 2*mu*(1+materials["PoissonRatio"])   
    return s_grain.reshape(np.shape(s_grain_e)),s_grain_p_upper.reshape(np.shape(s_grain_e)), s_grain_p_lower.reshape(np.shape(s_grain_e)),\
        density.reshape(np.shape(s_grain_e)), upper_density.reshape(np.shape(s_grain_e)), lower_density.reshape(np.shape(s_grain_e))




def density_to_stress(dislocation_den,alp,mu,b,gs,bet):
    tau = mu *(alp.reshape(alp.shape)*b*np.sqrt(dislocation_den).reshape(alp.shape) + bet.reshape(alp.shape)/gs.reshape(alp.shape)/np.sqrt(dislocation_den).reshape(alp.shape))
    return tau

def construct_input(GS,strains,strainrates,ShearModulus,LatticeConstant,PossionRatio,Yieldpoint):
    if isinstance(GS, (float, int)):
        GS = [GS] # incase we only have one gs, we need to construct it 
        
    index = index = range(len(GS)) # get length of it
    df = pd.DataFrame({
        'grainsize': GS, # unit: m
        'strains': strains,
        'strainrates':strainrates,
        "Yieldpoint":Yieldpoint, # unit: MPa // noticed the yield point is resolved shear yield point
        "ShearModuluses": ShearModulus,
        
    },index = index)# construct the input 
    return df

def normalizeInput(df,transformer_strain, transformer_gs, transformer_strainrate,scaler_YP,\
                   scaler_ShearModulus):   
    df_after = df.copy()
    df_after['strains'] = transformer_strain.transform(np.array(df_after['strains']).reshape(-1, 1))
    df_after['strainrates']  = transformer_strainrate.transform(np.array(df_after['strainrates']).reshape(-1, 1))   
    df_after['grainsize'] = transformer_gs.transform(np.array(df_after['grainsize']).reshape(-1, 1)) 
    df_after['Yieldpoint'] = scaler_YP.transform(df_after[['Yieldpoint']])   
    df_after['ShearModuluses'] = scaler_ShearModulus.transform(df_after[['ShearModuluses']])   
    # df_after['LatticeConsts'] = scaler_LatticeConstant.transform(df_after[['LatticeConsts']])   
    # df_after['PoissonRatios'] = scaler_PossionRatio.transform(df_after[['PoissonRatios']])   
    return df_after


def plot_stress_distribution_single(ax1,material_type, eps, schimd_factor_grain, gs, alp, bet, strainrate, materials, rho0, trained_model, \
                             transformer_strain, transformer_gs, transformer_strainrate,  scaler_density,scaler_YP,scaler_ShearModulus):
   #sigma_plastic(Schimd_factor, gs, alp, bet, strainrate, materials, rho0, trained_model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_LC, scaler_PR, scaler_SF, scaler_SM, scaler_V, scaler_YP, scaler_density)[0]
    # rho0 = initial_dislocation_density(Yieldpoints,alp,mu,b,gs,bet)
    shear_modulus = materials["ShearModulus"]*1e9
    b_v = np.array(materials['LatticeConst'])/np.sqrt(2)*1e-10
    
    yieldpoints =density_to_stress(np.array(rho0), np.array(alp),  np.array(shear_modulus) , np.array(b_v), np.array(gs),np.array( bet))
    # Ks = 4.6 + (5.224*gs * b*100)*1E12; 

    
    ShearModulus  = shear_modulus * np.ones_like(gs)
    LatticeConst  = np.array(materials['LatticeConst'])*1e-10 * np.ones_like(gs)
    PoissonRatio = materials["PoissonRatio"]*  np.ones_like(gs)

    strains = eps*np.ones_like(gs)
    
    strainrates = strainrate*np.ones_like(gs)


    df_test = construct_input(gs,strains,strainrates,ShearModulus,LatticeConst,PoissonRatio,yieldpoints)

    df_test = normalizeInput(df=df_test,transformer_strain=transformer_strain, transformer_gs=transformer_gs,\
                             transformer_strainrate=transformer_strainrate, scaler_YP=scaler_YP,\
                             scaler_ShearModulus = scaler_ShearModulus)


    df_test = df_test.astype('float32')

    X = torch.from_numpy(df_test.values)
    x_test_variable = Variable(X)
    pi_den, sigma_den, mean_den = model(x_test_variable)

    pi_data = pi_den.data.numpy()
    sigma_data = sigma_den.data.numpy()
    mu_data = mean_den.data.numpy()
    alp = [alp]
    bet = [bet]
    gs = [gs]
    for n in range(len([gs])):      
        mu = mu_data[n]
        sigma = sigma_data[n]
        pi = pi_data[n]
        n_samples = 10000  # Number of samples
        normalized_logrho = sample_from_mdn(mu, sigma, pi, n_samples)

        
        # Generate samples from the distribution of A
        logden_samples = scaler_density.inverse_transform(normalized_logrho.reshape(-1,1))
        den_samples = np.exp(logden_samples)
        
              
        stress_samples =density_to_stress(den_samples,alp*np.ones_like(den_samples),shear_modulus*np.ones_like(den_samples),b_v*np.ones_like(den_samples),gs*np.ones_like(den_samples),bet*np.ones_like(den_samples))
        


        den_samples = np.log10(den_samples)
        # hist_ax2, bins_ax2, _ = ax2.hist(stress_samples/1e6, bins=50,alpha=0.4,density = True,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0:.2e}"+r"$m^{-2}$")

        # hist_ax1, bins_ax1, _  = ax1.hist(den_samples, bins=50,alpha=0.4,density = True,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0/1e12:.2f}"+r"$\times 10^{12}"+"m"+"^{-2}$" )



        
        
        sns.histplot((stress_samples/(shear_modulus)/0.002).flatten(), linewidth=5,stat="density",\
                     line_kws={"linewidth":6,"color":"red"},
                     kde=True, bins=60,alpha=0.4,ax =ax) 
        
        # sns.histplot(den_samples.flatten(),color=clc2, kde=True, bins=30,alpha=0.4,ax =ax1,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0:.2e}"+r"$m^{-2}$" ) 

    
        # ax1.text(0.95, 0.95,r"$\epsilon$" +f"= {eps:.3f} ", transform=ax1.transAxes,
        # fontsize=12, color='black', ha='right', va='top')
        props = dict(boxstyle='square', alpha=0.1,ec = 'black')
        ax.text(0.95, 0.95,f"grain size:{gs[n]/1e-6:.2f}"+r"$\mu$m"\
            + "\n"+r"$\rho_0$ ="+f"{rho0:.2e}"+r"m$^{-2}$" 
            +"\n" + r"$\epsilon$ = " + f'{eps:.2f}', transform=ax.transAxes,
        fontsize=32, color='black', ha='right', va='top',bbox = props)
        
        ax.text(0.95, 0.15,"c",
        fontsize=30, color='black', ha='right', va='top',bbox=dict(facecolor='none', edgecolor='black',boxstyle="square,pad=0.8"))

        # ax2.text(0.95, 0.15,"c",
        # fontsize=30, color='black', ha='right', va='top',bbox=dict(facecolor='none', edgecolor='black',boxstyle="square,pad=0.8"))


        ax1.set_xlim([0,2])
        # ax2.set_xlim([10,280])

import matplotlib.collections as mcoll

def plot_den_distribution_single(ax1,material_type, eps, schimd_factor_grain, gs, alp, bet, strainrate, materials, rho0, trained_model, \
                             transformer_strain, transformer_gs, transformer_strainrate,  scaler_density,scaler_YP,scaler_ShearModulus, scaler_LatticeConst ,scaler_PoissonRatio ):
   #sigma_plastic(Schimd_factor, gs, alp, bet, strainrate, materials, rho0, trained_model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_LC, scaler_PR, scaler_SF, scaler_SM, scaler_V, scaler_YP, scaler_density)[0]
    # rho0 = initial_dislocation_density(Yieldpoints,alp,mu,b,gs,bet)
    shear_modulus = materials["ShearModulus"]*1e9
    b_v = np.array(materials['LatticeConst'])/np.sqrt(2)*1e-10
    
    yieldpoints =density_to_stress(np.array(rho0), np.array(alp),  np.array(shear_modulus) , np.array(b_v), np.array(gs),np.array( bet))
    # Ks = 4.6 + (5.224*gs * b*100)*1E12; 

    
    ShearModulus  = shear_modulus * np.ones_like(gs)
    LatticeConst  = np.array(materials['LatticeConst'])*1e-10 * np.ones_like(gs)
    PoissonRatio = materials["PoissonRatio"]*  np.ones_like(gs)

    strains = eps*np.ones_like(gs)
    
    strainrates = strainrate*np.ones_like(gs)


    df_test = construct_input(gs,strains,strainrates,ShearModulus,LatticeConst,PoissonRatio,yieldpoints)

    df_test = normalizeInput(df=df_test,transformer_strain=transformer_strain, transformer_gs=transformer_gs,\
                             transformer_strainrate=transformer_strainrate, scaler_YP=scaler_YP,\
                             scaler_ShearModulus = scaler_ShearModulus)


    df_test = df_test.astype('float32')

    X = torch.from_numpy(df_test.values)
    x_test_variable = Variable(X)
    pi_den, sigma_den, mean_den = model(x_test_variable)

    pi_data = pi_den.data.numpy()
    sigma_data = sigma_den.data.numpy()
    mu_data = mean_den.data.numpy()

    alp = [alp]
    bet = [bet]
    gs = [gs]
    for n in range(len([gs])):      
        mu = mu_data[n]
        sigma = sigma_data[n]
        pi = pi_data[n]
        n_samples = 10000  # Number of samples
        normalized_logrho = sample_from_mdn(mu, sigma, pi, n_samples)

        
        # Generate samples from the distribution of A
        logden_samples = scaler_density.inverse_transform(normalized_logrho.reshape(-1,1))
        den_samples = np.exp(logden_samples)
        
              
        # stress_samples =density_to_stress(den_samples,alp*np.ones_like(den_samples),shear_modulus*np.ones_like(den_samples),b_v*np.ones_like(den_samples),gs*np.ones_like(den_samples),bet*np.ones_like(den_samples))
        


        den_samples = np.log10(den_samples)
        # hist_ax2, bins_ax2, _ = ax2.hist(stress_samples/1e6, bins=50,alpha=0.4,density = True,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0:.2e}"+r"$m^{-2}$")

        # hist_ax1, bins_ax1, _  = ax1.hist(den_samples, bins=50,alpha=0.4,density = True,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0/1e12:.2f}"+r"$\times 10^{12}"+"m"+"^{-2}$" )



        
        
        sns.histplot(den_samples, linewidth=5,stat="probability",\
                     line_kws={"linewidth":6,"color":"red"},
                     kde=True, bins=120,alpha=0.4,ax =ax) 
        
        # sns.histplot(den_samples.flatten(),color=clc2, kde=True, bins=30,alpha=0.4,ax =ax1,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0:.2e}"+r"$m^{-2}$" ) 

    
        # ax1.text(0.95, 0.95,r"$\epsilon$" +f"= {eps:.3f} ", transform=ax1.transAxes,
        # fontsize=12, color='black', ha='right', va='top')
        props = dict(boxstyle='square', alpha=0.1,ec = 'black')
        ax.text(0.36, 0.95,f"grain size:{gs[n]/1e-6:.2f}"+"μm"\
            + "\n"+r"$\rho_0$ ="+f"{rho0:.2e}"+r"m$^{-2}$" 
            +"\n" + r"$\epsilon$ = " + f'{eps:.2f}', transform=ax.transAxes,
        fontsize=32, color='black', ha='right', va='top',bbox = props)
        # ax1.set_xlim([0,60])
        # ax2.set_xlim([10,280])

#%% postprocessing 
def plot_mean_with_strain(rho0, strain,ax1,ax2):
    # ax1.set_prop_cycle(color = ['red', 'green', 'blue'])
    # ax2.set_prop_cycle(color =['red', 'green', 'blue'])
    from scipy.optimize import curve_fit
    cmap = plt.get_cmap('twilight')
    colors = [cmap(i+20) for i in np.linspace(0, 1, 300)]
    space_n = 1
    strain = [strain]
    def model(x, A, B):
        return A / np.sqrt(x) + B

# Perform the curve fitting
    # params, covariance = curve_fit(model, d, A)
    gs_aves = np.concatenate((np.linspace(1,10,50), np.linspace(10,80,50)))
    As = []
    Bs = []
    errors = []
    for strain1 in strain: 
        tt = rho0
        initial_den= 10**tt
        stress = []
        density = []   
        for gs_ave in gs_aves:
            stress1,s_upper1, s_lower1, density1, upper_density1 , lower_density1= strain_to_stress(material_type, 0.49*np.ones((space_n,12)), gs_ave*1e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain1)
        
            stress.append(stress1)
            density.append(density1)
        params, covariance  = curve_fit(model, gs_aves, np.array(stress).reshape(gs_aves.shape)/1e6)
        A_fit, B_fit = params
        x = np.linspace(1,80,50)
        y_fit = model(x, A_fit, B_fit)
        As.append(A_fit)
        Bs.append(B_fit)
        errors.append(covariance)
        
        ax1.plot(np.array(gs_aves),np.log10(np.array(density)),label = 'strain = '+f'{strain1:.2f}',linestyle =  '--',marker='o',linewidth = 4,markersize=10)
        ax2.plot(np.array(gs_aves),np.array(stress)/1e6,label = f'K = {A_fit:.2f},'+r'$\sigma_0=$'+f'{B_fit:.2f}',linestyle =  '--',marker='o',linewidth = 4,markersize=10)
        ax2.plot(x,y_fit,lw=4, linestyle = '--', color = 'black') 
        ax1.legend(loc='lower center', bbox_to_anchor=(1.2, -0.8),ncol = 3,fontsize = 40)
        ax2.legend(loc='upper right',fontsize = 24)
        # ax1.set_xscale('log')
        # ax2.set_xscale('log')
        # ax2.set_yscale('log')
        # ax1.set_yscale('log')
    ax1.set_xlabel(r'grain size[$\mu$m]',fontsize = 40)
    ax2.set_xlabel(r'grain size[$\mu$m]',fontsize = 40)
    ax1.set_ylabel(r'log$_{10}(\rho)$',fontsize = 40)
    ax2.set_ylabel('stress(MPa)',fontsize = 40)
    ax1.tick_params(axis='both',labelsize = 36)
    ax2.tick_params(axis='both',labelsize = 36)
    ax1.set_title(r'$\rho_0$'+f'= {initial_den/1e13:.2f}'+r'$\times 10^{13}$ m$^{-2}$',fontsize = 40)
    ax2.set_title(r'$\rho_0$'+f'= {initial_den/1e13:.2f}'+r'$\times 10^{13}$ m$^{-2}$',fontsize = 40)
   # ax2.set_title(f'initial dislocation density = {initial_den/1e13:.2f}'+r'$\times 10^{13}$ m$^{-2}$',fontsize = 24)
    return As, Bs, errors

def plot_mean_with_rho0( gs_ave, rho0 = None, y_exp = [0], ax1 = None):
    cmap = plt.get_cmap('PuBu')
    colors = [cmap(i*2) for i in np.linspace(0, 0.5, 5)]
    # plot_color_gradients('Cyclic', ['twilight', 'twilight_shifted', 'hsv'])
    space_n = 1
    # fig1, ax1 = plt.subplots(figsize=(8,6.5))

    strain = np.linspace(3e-3,2.2e-1,100)
    # gs_ave = 25# np.concatenate((np.linspace(1,5,50), np.linspace(5,100,50)))
    initial_dens= np.array([1e12,1e13,10**13.5,1e14])
    markers = ["o","s",">","^"]
    k = 0
    # initial_dens= 5*10**tt
    if rho0 is not None:
        print(rho0)
        initial_den = rho0[0]
        stress = []
        density = []
        upper_den = []
        lower_den = []
        x = [0.05,0.1,0.15,0.2]

    
        for strain1 in strain: 
            stress1,s_upper1, s_lower1, density1, upper_density1 , lower_density1= strain_to_stress(material_type, 0.49*np.ones((space_n,12)), gs_ave*1e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain1)
        
            stress.append(stress1)
            density.append(density1)
            upper_den.append(upper_density1[0])
            lower_den.append(lower_density1[0])
        print(upper_den)
        ax1.plot(np.array(strain),np.log10(np.array(density)),lw = 4,markevery =12, label = 'Predicted mean value',linestyle =  '-', color = 'blue', markersize =10, markeredgewidth = 2)
        ax1.fill_between(np.array(strain),np.log10(np.array(upper_den)), np.log10(np.array(lower_den)), color = 'blue', alpha = 0.2, label = 'Predicted uncertainty')
        ax1.legend(fontsize =18,loc='lower right', frameon=True, facecolor="white",  edgecolor="black"  )
        ax1.scatter(x, np.log10(np.array(y_exp)*1e14), 100, marker = 's', label = 'Experiment in [1]', edgecolor = 'black', facecolor = 'None', lw = 4)
        k = k+1
        ax1.text(
            0.35, 0.96,
            r"$d$" + f" = {gs_ave:.0f} μm",
            transform=ax1.transAxes,
            fontsize=24,
            color='black',
            ha='right',
            va='top',
            bbox=dict(boxstyle='square,pad=0.1', ec='black', facecolor='white')
        )

    # ax1.set_yscale('log')
    # ax1.set_xscale('log')
    # ax2.set_xscale('log')
    # ax1.set_yscale('log')
        ax1.set_ylim([12.2,14.5])
       
       
        ax1.set_xlim([5e-3,0.22])
        ax1.set_xlabel('Strain',fontsize = 22)
       
        ax1.set_ylabel(r'log$_{10}(\rho$)',fontsize =22)
        ax1.set_xticks([0.05,0.10,0.15])
        ax1.set_yticks(np.arange(12.2,14.5,0.4))
        ax1.tick_params(axis='both', labelsize=18)
        
        
        ax1.legend(fontsize = 22)
        # ax1.text(-0.18, 1.,"(f)",transform=ax1.transAxes,
        # fontsize=24, color='black', ha='right', va='top',bbox=dict(edgecolor='white',facecolor="white",boxstyle="square,pad=0.8"))
        # # ax1.text(0.8, 0.12,f"Ni,Grain size:{gs_ave:.0f}"+r'$\mu$m',transform=ax1.transAxes,
        # fontsize=22, color='black', ha='right', va='top',bbox=dict(edgecolor='black',facecolor="white",boxstyle="square,pad=0.8"))

        # fig1.tight_layout()
        # fig1.savefig(f'density_with_strain_{gs_ave}.png', dpi=300, bbox_inches='tight')
        return 
    
    for initial_den in initial_dens:
        
        stress = []
        density = []   
        for strain1 in strain: 
            stress1,s_upper1, s_lower1, density1, upper_density1 , lower_density1= strain_to_stress(material_type, 0.49*np.ones((space_n,12)), gs_ave*1e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain1)
        
            stress.append(stress1)
            density.append(density1)
            
        ax1.plot(np.array(strain),np.array(density),lw = 6,markevery =12, label = r'$\rho_0$ = '+f'{initial_den:.2e}'+r'm$^{-2}$',linestyle =  '-',marker=markers[k],markerfacecolor="none", markeredgecolor=colors[int(np.log10(initial_den)-10)], color = colors[int(np.log10(initial_den)-10)], markersize =10, markeredgewidth = 2)
        ax1.legend(fontsize =18,loc='lower right', frameon=True, facecolor="white",  edgecolor="black"  )
        
        k = k+1
    # ax1.set_yscale('log')
    # ax1.set_xscale('log')
    # ax2.set_xscale('log')
    # ax1.set_yscale('log')
    # ax1.set_ylim([12.5,14.5])
   
   
    ax1.set_xlim([1e-3,0.2])
    ax1.set_xlabel(r'$\epsilon$',fontsize = 22)
   
    ax1.set_ylabel(r'log$_{10}(\rho$)',fontsize =22)
  
    ax1.tick_params(axis='both', labelsize=18)
    

    ax1.text(-0.18, 1.,"(f)",transform=ax1.transAxes,
    fontsize=24, color='black', ha='right', va='top',bbox=dict(edgecolor='white',facecolor="white",boxstyle="square,pad=0.8"))
    

    # ax1.text(0.8, 0.12,f"Ni,Grain size:{gs_ave:.0f}"+r'$\mu$m',transform=ax1.transAxes,
    # fontsize=22, color='black', ha='right', va='top',bbox=dict(edgecolor='black',facecolor="white",boxstyle="square,pad=0.8"))
    fig1.tight_layout()
    fig1




def plot_stress_distribution(clc1, clc2, ax1, ax2, material_type, eps, schimd_factor_grain, gs, alp, bet, strainrate, materials, rho0, trained_model, \
                             transformer_strain, transformer_gs, transformer_strainrate,  scaler_density,scaler_YP,scaler_ShearModulus,marker = 'None'):
   #sigma_plastic(Schimd_factor, gs, alp, bet, strainrate, materials, rho0, trained_model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_LC, scaler_PR, scaler_SF, scaler_SM, scaler_V, scaler_YP, scaler_density)[0]
    # rho0 = initial_dislocation_density(Yieldpoints,alp,mu,b,gs,bet)
    materials = material_list[material_type]   
    shear_modulus = materials["ShearModulus"]*1e9
    b_v = np.array(materials['LatticeConst'])/np.sqrt(2)*1e-10
    
    yieldpoints =density_to_stress(np.array(rho0), np.array(alp),  np.array(shear_modulus) , np.array(b_v), np.array(gs),np.array( bet))
    # Ks = 4.6 + (5.224*gs * b*100)*1E12; 

    
    ShearModulus  = shear_modulus * np.ones_like(gs)
    LatticeConst  = np.array(materials['LatticeConst'])*1e-10 * np.ones_like(gs)
    PoissonRatio = materials["PoissonRatio"]*  np.ones_like(gs)

    strains = eps*np.ones_like(gs)
    
    strainrates = strainrate*np.ones_like(gs)


    df_test = construct_input(gs,strains,strainrates,ShearModulus,LatticeConst,PoissonRatio,yieldpoints)

    df_test = normalizeInput(df=df_test,transformer_strain=transformer_strain, transformer_gs=transformer_gs,\
                             transformer_strainrate=transformer_strainrate, scaler_YP=scaler_YP,\
                             scaler_ShearModulus = scaler_ShearModulus)

    df_test = df_test.astype('float32')

    X = torch.from_numpy(df_test.values)
    x_test_variable = Variable(X)
    pi_den, sigma_den, mean_den = model(x_test_variable)

    pi_data = pi_den.data.numpy()
    sigma_data = sigma_den.data.numpy()
    mu_data = mean_den.data.numpy()

    alp = [alp]
    bet = [bet]
    gs = [gs]
    for n in range(len([gs])): 
        print(n)
        mu = mu_data[n]
        sigma = sigma_data[n]
        pi = pi_data[n]
        n_samples = 10000  # Number of samples
        print(mu)
        print(sigma)
        print(pi)
        normalized_logrho = sample_from_mdn(mu, sigma, pi, n_samples)

        
        # Generate samples from the distribution of A
        logden_samples = scaler_density.inverse_transform(normalized_logrho.reshape(-1,1))
        den_samples = np.exp(logden_samples)
        
              
        stress_samples =density_to_stress(den_samples,alp*np.ones_like(den_samples),shear_modulus*np.ones_like(den_samples),b_v*np.ones_like(den_samples),gs*np.ones_like(den_samples),bet*np.ones_like(den_samples))
        


        # den_samples = np.log10(den_samples)
        # hist_ax2, bins_ax2, _ = ax2.hist(stress_samples/1e6, bins=50,alpha=0.4,density = True,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0:.2e}"+r"$m^{-2}$")

        # hist_ax1, bins_ax1, _  = ax1.hist(den_samples, bins=50,alpha=0.4,density = True,label = f"grain size:{gs[n]/1e-6:.2f}um," + r"$\rho_0$ ="+f"{rho0/1e12:.2f}"+r"$\times 10^{12}"+"m"+"^{-2}$" )

        
        
        
        # sns.histplot((stress_samples/(shear_modulus)).flatten(),stat="probability", color=clc1, kde=True, bins=50,alpha=0.4,ax =ax2,label = f"grain size:{gs[n]/1e-6:.2f}"+r"$\mu$m," + r"$\rho_0$ ="+f"{rho0:.2e}"+r"$m^{-2}$" ) 
        
        sns.histplot((stress_samples/(shear_modulus)).flatten(),stat="probability", color=clc1, kde=True, bins=50,alpha=0.2,ax =ax2,label = r'$\epsilon$='+f"{eps}") 
        
        sns.histplot(np.array(den_samples).flatten()/1e13,color=clc2, stat="density",kde=True,bins=200,alpha=0.2,ax =ax1) 

        label =  f"d={gs[n]/1e-6:.2f}"+"μm"
        sns.kdeplot(np.array(den_samples).flatten()/1e13, ax=ax1,color=clc2, linewidth=4, label = label,  marker = marker, markersize = 12, markevery = 10, markerfacecolor="none", markeredgecolor=clc2,markeredgewidth = 4)
        # x_kde, y_kde = kde_data.get_lines()[0].get_data()  # Get KDE curve data
        # print(x_kde)
        # print(x_kde)
        # print(y_kde)
        # Add markers at every 10th point
        # marker_indices = np.arange(0, len(x_kde), 2)  # Every 10th point
        
        # if marker != "None":                
        # ax1.scatter(x_kde[marker_indices], y_kde[marker_indices], 100, color=clc2, marker=marker, label=label)
        
        # ax1.text(0.95, 0.95,material_type +r",$\epsilon$" +f"= {eps:.3f} ", transform=ax1.transAxes,
        # fontsize=18, color='black', ha='right', va='top',bbox=dict(facecolor='none', edgecolor='black') )
        # ax2.text(0.95, 0.95,material_type +r"$\epsilon$" +f"= {eps:.3f} ", transform=ax2.transAxes,
        # fontsize=60, color='black', ha='right', va='top',bbox=dict(facecolor='none', edgecolor='black'))

        ax1.tick_params(axis='x', labelsize=20)
        ax1.tick_params(axis='y', labelsize=20)
        ax2.tick_params(axis='x', labelsize=20)
        ax2.tick_params(axis='y', labelsize=20)

        ax1.set_xlim([0,20])
        ax2.set_xlim([0.0,0.0025])
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda val, pos: f'{val * 100:.2f}%'))
        
    
 #%%   
def plot_ave(ax, gs_ave):
    space_n = 1000
    fig, ax = plt.subplots(figsize=(6,4))
    colors = '#6F69AC'
    for tt in [13]:
        initial_den= 10**tt
        strain1 = np.linspace(1e-3,5e-3,space_n)
        stress1,s_upper1, s_lower1, density1, upper_density1 , lower_density1= strain_to_stress(material_type, 0.49*np.ones((space_n,12)), gs_ave*1e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain1)
        
        # plt.plot(strain1,density1,color='r') 
        # plt.plot(strain1,upper_density1,color='b') 
        # plt.plot(strain1,lower_density1,color='g') 
        
        strain2 = np.linspace(5e-3,1e-2,space_n)
        stress2,s_upper2,s_lower2, density2, upper_density2,lower_density2 = strain_to_stress(material_type, 0.49*np.ones((space_n,12)), gs_ave*1e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain2)
        
        # plt.plot(strain2,density2,color='r') 
        # plt.plot(strain2,upper_density2,color='b') 
        # plt.plot(strain2,lower_density2,color='g') 
        
        strain3 = np.linspace(1e-2,2e-1,space_n)
        stress3,s_upper3,s_lower3, density3, upper_density3,lower_density3 = strain_to_stress(material_type, 0.49*np.ones((space_n,12)), gs_ave*1e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain3)
        # plt.plot(strain3,density3,color='r') 
        # plt.plot(strain3,upper_density3,color='b') 
        # plt.plot(strain3,lower_density3,color='g') 
        # plt.xlabel('strain')
        # plt.ylabel('density(1/m^2)')
        # # plt.ylim([0,3e8])
        # plt.xlim([0,2e-1])
        # plt.title('Ni, initial density: 1e11, grain size: 168um')
        # plt.yscale('log')
        # plt.show()
         
        stress = np.concatenate((stress1, stress2,stress3))   
        strain = np.concatenate((strain1, strain2,strain3))  
        stress_upper = np.concatenate((s_upper1, s_upper2,s_upper3))   
        stress_lower = np.concatenate((s_lower1, s_lower2,s_lower3))  
        # plt.plot(strain1, stress1,color='r') 
        # plt.plot(strain2, stress2,color='r')
        # plt.plot(strain3, stress3,color='r')
        # plt.plot(strain1, s_upper1,color='b') 
        # plt.plot(strain2, s_upper2,color='b')
        # plt.plot(strain3, s_upper3,color='b')
        # plt.plot(strain1, s_lower1,color='g') 
        # plt.plot(strain2, s_lower2,color='g')
        # plt.plot(strain3, s_lower3,color='g')
        # initial_den = 1e13
        # strain = np.linspace(1e-6,1e-3,space_n)
        # stress1 = strain_to_stress(material_type, 0.49*np.ones((space_n,12)), 168e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain)
        # plt.scatter(strain, stress1) 
        # strain = np.linspace(1e-3,1e-2,space_n)
        # # stress2 = strain_to_stress(material_type, 0.49*np.ones((space_n,12)), 168e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain)
        # # plt.scatter(strain, stress2)
        # # strain = np.linspace(1e-2,2e-1,space_n)
        # # stress3 = strain_to_stress(material_type, 0.49*np.ones((space_n,12)), 168e-6*np.ones((space_n,)), alpha_rho*np.ones((space_n,)), bet_rho*np.ones((space_n,)), 1e-3*np.ones((space_n,)), materials, initial_den *np.ones((space_n,)), model,  transformer_strain, transformer_gs, transformer_strainrate, scaler_YP, scaler_density, strain)
        # # plt.scatter(strain, stress3)
        ax.fill_between(strain, stress_upper/1e6, stress_lower/1e6,alpha=0.2, label=f"initial density:{initial_den:.2e}"+r'm$^{-2}$',color=colors)
        ax.plot(strain,stress/1e6,lw =4,color=colors)
    ax.set_xlabel('strain',fontsize = 22)
    ax.set_ylabel('stress[MPa]',fontsize = 22)
    # plt.ylim([0,4e2])
    # plt.xlim([0,0.14])
    ax.tick_params(axis='both',labelsize = 20)
    ax.text(0.46,0.94,'Ni, grain size: ' + f'{gs_ave}'+r'$\mu$m'+'\n'+r'$\rho_0$'+f":{initial_den:.2e}"+r'm$^{-2}$',transform=ax.transAxes,fontsize=14,color='black', ha='right', va='top',bbox=dict(facecolor='white', edgecolor='black',boxstyle="square,pad=0.8"))
    ax.text(0.95,0.12,'b',transform=ax.transAxes,fontsize=12,color='black', ha='right', va='top',bbox=dict(facecolor='white', edgecolor='black',boxstyle="square,pad=0.8"))

    # ax.legend(loc = 'upper left',fontsize = 18)
    # plt.show()


#----------------main ————————————# 
# Main code starts here
# Loop over the random seed
#%% 
'''
model learning
'''

list_save = ['network', 'transformer_strain', 'transformer_gs', 'transformer_strainrate', 'scaler_YP, scaler_density']
filename = 'finalized_MDN_propSS_NPR.sav'
with open(filename,'rb') as f:  # Python 3: open(..., 'rb')
   model, transformer_strain, transformer_gs, transformer_strainrate,  scaler_density,scaler_YP,scaler_ShearModulus = pickle.load(f)
bet_rho =1.76e-3
alpha_rho = 0.57

'''
generate strain stress curve 

'''
#%% 
'''
generate strain stress curve 

'''
size_n = 2


filename = "material_properties.csv"
with open(filename, 'r') as csv_file:
    # Create a reader object
    reader = csv.DictReader(csv_file)   
    # Convert the reader object to a list of dictionaries
    data_materials = list(reader)
# Convert the list of dictionaries back to a dictionary of dictionaries
material_list = {row.pop('Material'): {k: float(v) for k, v in row.items()} for row in data_materials}








data_index = 0    
strain_rate = 1e-3
material_type = 'Ni'
materials = material_list[material_type]    
clc1 = ['None','blue', 'green', 'red', 'purple', 'orange', 'brown']
clc2 = ['None','blue', 'green', 'red', 'purple', 'orange', 'brown']
clc3 = ["None", 's','o','>','<','^','h']


#%%
print(datas)
# data_exps = [[d['size'],d['sscurve']] for d in datas if (d['material'] == material_type)]
# print(data_exps)
import matplotlib.gridspec as gridspec
fig = plt.figure(figsize=(12,6), facecolor='white')
gs = gridspec.GridSpec(1,2)




        
#%% Figure 1- f  
gs_32 = 32
gs_90 = 90
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])

y_90 = [0.191747573,
    0.623786408,
    1.07038835,
    1.47815534,
    ]

y_32 = [0.3060240963855425,
  0.8819277108433734,
  1.4650602409638553,
  1.9686746987951804,]
ys_90 = 13e6
ys_32 = 34e6

rho0 = initial_dislocation_density([ys_32/3.06],[0.57], materials["ShearModulus"]*1e9,2.5e-10,[gs_32*1e-6],[1.76e-3])
# plt.set_cmap('twilight')
plot_mean_with_rho0(gs_32,rho0, y_32, ax1)

rho0 = initial_dislocation_density([ys_90/3.06],[0.57], materials["ShearModulus"]*1e9,2.5e-10,[gs_90*1e-6],[1.76e-3])
# print(rho0)!
plot_mean_with_rho0(gs_90,rho0, y_90, ax2)

labels = ['(a)', '(b)']
axes = [ax1, ax2]

#%%
for ax, label in zip(axes, labels):
    # Make each subplot tight within its own space
    ax.set_anchor('C')  # Center content in subplot box
    ax.tick_params(direction='in', length=6, width=1.2, labelsize=18)
    ax.set_xlabel(ax.get_xlabel(), fontsize=24, labelpad=2)
    ax.set_ylabel(ax.get_ylabel(), fontsize=24, labelpad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    # ax.set_xticks([0, 2, 4, 6, 8])
    # ax.set_yticks([0, 200, 400, 600])
    ax.tick_params(axis='both', labelsize=22)
    # ax.legend(prop={"size":24})

    # key = label.strip('()')
    # x, y = label_coords.get(key, (-0.1, 1.1))
    # ax.text(x, y, f'({key})',
    #     transform=ax.transAxes,
    #     fontsize=24, va='top', ha='right',
    #     bbox=dict(facecolor='white', edgecolor='white', boxstyle="square,pad=0.3"))
#%%
fig_labels = {
    '(a)': (0.05, 1),
    '(b)': (0.55, 1),
}

for label, (x, y) in fig_labels.items():
    fig.text(x, y, label, fontsize=26, fontweight='normal', ha='right', va='top')


# fig.subplots_adjust(wspace=2, hspace=0.09)
fig.tight_layout()


fig.savefig('density_compared.png')




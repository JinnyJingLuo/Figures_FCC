# -*- coding: utf-8 -*-
"""
Created on Mon Jul  1 10:57:10 2024

@author: luoji
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
import scipy.io
import matplotlib.gridspec as gridspec
figs = plt.figure(figsize=(18,6), facecolor='white')
gs = gridspec.GridSpec(1,3,width_ratios = [1,1,1])
ax_a = figs.add_subplot(gs[0, 0])
ax_b = figs.add_subplot(gs[0, 1])
ax_c = figs.add_subplot(gs[0, 2])    
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rc('axes', labelsize=18) #fontsize of the x and y labels
plt.rc('xtick', labelsize=18) #fontsize of the x tick labels
plt.rc('ytick', labelsize=18) #fontsize of the y tick labels

# k = 0
dict_list = []

# keys = ['GS', 'SSCurve', 'Samplesize','Material','ProcessingMethod']
# # default_value = [100,[0,0],[2,2,10],'Ni','Annealing']
# my_dict = dict.fromkeys(keys)

# my_dict['GS'] = 168
# my_dict['SS_curve'] = []


# data.append(my_dict) 
mat = scipy.io.loadmat('dataset_Al_Cu_Ni.mat')
data = mat['expdatas']

# Define the colormap function similar to MATLAB's summer colormap
def summer_cmap(N=512):
    return np.array([np.linspace(0, 1, N), np.linspace(0.5, 1, N), np.linspace(0.4, 0.4, N)]).T

cMap = summer_cmap()
dataMax = 1000E-6
dataMin = 1E-6
centerPoint = 10E-6
scalingIntensity = 5
x = np.arange(len(cMap))
x = x - (centerPoint - dataMin) * len(x) / (dataMax - dataMin)
x = scalingIntensity * x / np.max(np.abs(x))
x = np.sign(x) * np.exp(x)
x = x - np.min(x)
x = x * 511 / np.max(x) + 1
newMap = interp1d(x, cMap, axis=0, bounds_error=False, fill_value="extrapolate")(np.arange(512))

# Placeholder for dataset_exp; assuming expdatas is provided
# expdatas = [ # Example data, replace with actual expdatas
#     (np.linspace(1, 10, 10), np.random.random((10, 2)))
# ]

def fitfn(xdata, K1, K2, K0):
    sigma_f, d_by_d0 = xdata
    return m / 2 * (K2 * sigma_f - K0 * sigma_f**2 + K1 / d_by_d0)


b = 0.25e-9
d0 = 200e-6
mu = 76e9
bet = 1.76e-3
alp = 0.57
eps0 = 0.3
fitx = []
fity = []
p = []
exp_number = []
popts = []
K0s = []
K1s = []
K2s = []
# plt.colormaps(newMap)
colors = ['blue', '#D95319', 'green', 'red', 'magenta', '#7E2F8E']
markers = ['o', '+', 'x', '^', 's', '*', '>']
# plt.figure(figsize=(6,6))
for kk in  list(range(5, 28)) + list(range(29, 40)): 
# for kk in  [25]: # Replace this with the actual range
    print(kk)
    color = colors[int(np.ceil(kk/7))-1]
    marker = markers[kk % 7-1]
    
    d = data[kk][0] * 1e-6  # Example, replace with actual data
    exp_number.append(kk)
    oneoverlambda = bet / (d * np.sqrt(1e12)) # strengthening due to grain size
    tau0 = 2.5e6 + mu*oneoverlambda;# solute strenghtening
    sigma0 = mu * b / d + mu * b * np.sqrt(1e14)
    expdata = data[kk][1] # Example, replace with actual data
    sigma_f = (expdata[:, 1] * 1e6 - tau0*3.06) / sigma0
    eps = expdata[:, 0] / eps0
    sigma_f =  np.reshape(sigma_f,eps.shape)
    hardening_rate = np.gradient(sigma_f, eps)
    
    fitx =np.column_stack((sigma_f, np.reshape(d/d0*np.ones(sigma_f.size),sigma_f.shape)))
    fity =sigma_f * hardening_rate
    
    # plt.scatter(sigma_f * sigma0 / 1e6, sigma_f /1e4* sigma0 * hardening_rate * sigma0 / eps0 / 1e12,
                # color = color, marker = marker, s= 32, label ='['+ str(kk)+']')
    sigma_f_range = np.linspace(np.min(fitx[:, 0]), np.max(fitx[:, 0]), 100)
    
    m = 3.06
    paras0 = [1, 1, 1]
    fitx = np.vstack(fitx)
    fity = np.hstack(fity)
    popt, _ = curve_fit(fitfn, (fitx[:, 0], fitx[:, 1]), fity, p0=paras0, bounds=(0, np.inf))
    # y = fitfn((sigma_f_range, d / d0), *popt)
    # plt.plot(sigma_f_range * tau0[0][0] / 1e6, y.reshape(sigma_f_range.shape) * tau0[0][0]**2  / 1e12, 'b--', linewidth=3, label='Fitting result through KME model')

    K0s.append((sigma0[0][0]/(alp*mu*b))**2*d0/eps0*2/3.06*popt[0])
    K1s.append((sigma0[0][0]/(alp*mu*b)/eps0)*2/3.06*popt[1])
    K2s.append(1/eps0*2/3.06*popt[2])


# popt, _ = curve_fit(fitfn, (fitx[:, 0], fitx[:, 1]), fity, p0=paras0, bounds=(0, np.inf))



# %%

style = {'facecolor':'#B9B4C7','edgecolor':'#352F44', 'linewidth': 3}
ax_a.hist(np.array(K1s)/1e8,bins=20,**style)
ax_a.set_xlabel(r'K$_1$ ($\times 10^{8}$)')
ax_a.set_ylabel('Frequency',fontsize = 25)
ax_a.set_xticks([0,0.5,1.0,1.5,2.0])
# ax_a.yticks(fontsize = 20)
# plt.show()
# plt.figure(figsize=(6,6))
style = {'facecolor':'#A5C9CA', 'edgecolor':'#395B64', 'linewidth': 3}
ax_b.hist(K2s,bins=20,**style)
ax_b.set_xlabel(r'K$_2$',fontsize = 25)
ax_b.set_ylabel('Frequency',fontsize = 25)
# ax_a.set_xticks(fontsize = 20)
ax_b.set_yticks([0,1,2,3,4])
ax_b.set_xlim([0,6])
# plt.ylim()

# plt.figure(figsize=(6,6))
style = {'facecolor':'#F2A07B', 'edgecolor':'#7D0633', 'linewidth': 3}
ax_c.hist(np.array(K0s)/1e10,bins=20,**style)
# plt.tick_params(axis='both', labelsize=28)
# plt.xlim([12,16])
ax_c.set_xlabel(r'K$_0$ ($\times 10^{10}$)',fontsize = 25)
ax_c.set_ylabel('Frequency',fontsize = 25)
# plt.xticks(fontsize = 20)
# plt.yticks(fontsize = 20)
# plt.show()
#%%
labels = ['(a)', '(b)', '(c)']
axes = [ax_a, ax_b, ax_c]
# label_coords = {
#     'a': ( -0.1, 1.05),
#     'b': ( -0.1235, 1.12),
#     'c': ( -0.1235, 1.12),
#     'd': ( -0.2, 0.9),
#     'e': ( -0.2, 0.9),
#     'f': ( -0.2, 0.9),
#     'g': ( -0.2, 0.9),
# }
#%%
for ax, label in zip(axes, labels):
    # Make each subplot tight within its own space
    ax.set_anchor('C')  # Center content in subplot box
    ax.tick_params(direction='in', length=6, width=1.2, labelsize=24)
    ax.set_xlabel(ax.get_xlabel(), fontsize=24, labelpad=2)
    ax.set_ylabel(ax.get_ylabel(), fontsize=24, labelpad=2)
    ax.legend(fontsize= 18)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    # ax.set_xticks([0, 2, 4, 6, 8])
    # ax.set_yticks([0, 200, 400, 600])
    ax.tick_params(axis='both', labelsize=22)
    # ax.legend(prop={"size":24})

        # ax.set_xlim([0,1.2])
    # key = label.strip('()')
    # x, y = label_coords.get(key, (-0.1, 1.1))
    # ax.text(x, y, f'({key})',
    #     transform=ax.transAxes,
    #     fontsize=24, va='top', ha='right',
#%%
fig_labels = {
    '(a)': (0.02, 0.97),
    '(b)': (0.355, 0.97),
    '(c)': (0.685, 0.97)
}

for label, (x, y) in fig_labels.items():
    figs.text(x, y, label, fontsize=26, fontweight='normal', ha='right', va='top')
 
    #%%
# figs.subplots_adjust(wspace=0.2)#)@！
figs.tight_layout()
figs.savefig("figS1_3.png")
# paras1, paras2, paras3 = popt

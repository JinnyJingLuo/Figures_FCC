import pandas as pd
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from spyder_kernels.utils.iofuncs import load_dictionary
import matplotlib.gridspec as gridspec

figs = plt.figure(figsize=(12,16), facecolor='white')
gs = gridspec.GridSpec(3, 2)

# Assign axes
# ax_a = fig.add_subplot(gs[0:1, 0:1])


#%%


plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
ax_a = figs.add_subplot(gs[0:1, 0:1])
ax_b = figs.add_subplot(gs[0:1, 1:2])
ax_c = figs.add_subplot(gs[1:2, 0:1])    
ax_d = figs.add_subplot(gs[1:2, 1:2])
ax_e = figs.add_subplot(gs[2:3, 0:1])
ax_f = figs.add_subplot(gs[2:3, 1:2])

gses = []
sses = []

k = 2
delay = 5
    # print(k)
df_Ni = pd.read_pickle('MDN_SS_NiCoCr'+ str(k) +'.txt')
# + str(k)
print(len(df_Ni))
gses.extend([key for key in df_Ni.keys()])
sses.extend([key for key in df_Ni.values()])

path = 'NiCoCr_data.spydata'
# fig2, ax2 = plt.subplots(figsize=(6,6))


data = load_dictionary(path)
datas = data[0]["data"]
print(len(datas))

keys = [key for key in df_Ni.keys()]
print(keys)
x_data = x_data = np.arange(0,0.18,0.001)
print(datas)
for index_exp in range(delay,len(datas)):
    if index_exp != 6:
        continue
    data_exp = datas[index_exp]['sscurve']
    print('exp_data_gs:', datas[index_exp]['size'])
    index = index_exp - delay
    # print(data_exp['sscurve'])
    print(datas[index_exp]['size'], keys[index])
    x_average = df_Ni[keys[index]][0][0]['sscurve_ave'][0,:]
    y_average = df_Ni[keys[index]][0][0]['sscurve_ave'][1,:]
    # print(x_average)
    x_upper = df_Ni[keys[index]][0][0]['sscurve_upper'][0,:]
    y_upper_ave = df_Ni[keys[index]][0][0]['sscurve_upper'][1,:]
    x_lower = df_Ni[keys[index]][0][0]['sscurve_lower'][0,:]
    y_lower_ave = df_Ni[keys[index]][0][0]['sscurve_lower'][1,:]
    log_disrho = df_Ni[keys[index]][0][0]['logrho']
    gs_ave = keys[index]

    y_average = np.interp(x_data, x_average, y_average)
    y_upper_ave = np.interp(x_data, x_upper, y_upper_ave)
    y_lower_ave = np.interp(x_data, x_lower, y_lower_ave)

    # Set up figure and axis with larger size and tighter layout
    

    # Fill between upper and lower uncertainty bounds
    ax_c.fill_between(
        x_data, y_upper_ave, y_lower_ave, 
        alpha=0.1, color='gray', 
        label="Uncertainty range"
    )

    # Plot MDN average prediction
    ax_c.plot(
        x_data, y_average, 
        label='Average stress strain curve', color='black', linewidth=2.5
    )

    # Plot experimental data
    ax_c.scatter(
        data_exp[::50, 0], data_exp[::50, 1],
        label='Current Experiments', color='blue', 
        alpha=0.7, s=50, edgecolor='blue',marker='s'
    )

    # Axes labels and title
    ax_c.set_xlabel('Normal Strain', fontsize=18)
    ax_c.set_ylabel('Normal Stress (MPa)', fontsize=18)
    # ax2.set_title(, fontsize=18)

    # Set axis limits
    ax_c.set_xlim([0, 0.15])
    ax_c.set_ylim([0, 1000])

    # Add grid for better readability
    # ax_c.grid(True, linestyle='--', alpha=0.3)

    # Customize ticks
    ax_c.set_xticks([0.03,0.06,0.09,0.12,0.15])
    ax_c.tick_params(axis='both', labelsize=14)

    # Add legend
    ax_c.legend(
        loc="lower right", fontsize=12, 
        frameon=True, framealpha=0.9
    )
    ax_c.text(
        0.05, 0.95, 'NiCoCr', #+r'$d_\text{ave}$'+f' = {gs_ave/1e-6:.2f} μm' + '\n'+r"$\rho_0$"+f" = {10**log_disrho:.2e} " +"m$^{-2}$", 
        transform=ax_c.transAxes, fontsize=18, 
        verticalalignment='top', color='black',
        bbox=dict(facecolor='white', alpha=0.5, edgecolor='black')
    )
    break



gses = []
sses = []

k = 2
delay = 0
    # print(k)
df_Ni = pd.read_pickle('MDN_SS_CA_test'+ str(k) +'.txt')
# + str(k)
print(len(df_Ni))
gses.extend([key for key in df_Ni.keys()])
sses.extend([key for key in df_Ni.values()])

path = './cantoralloy_data.spydata'
# fig2, ax2 = plt.subplots(figsize=(6,6))


data = load_dictionary(path)
datas = data[0]["data"]
print(len(datas))

keys = [key for key in df_Ni.keys()]
print(keys)
x_data = x_data = np.arange(0,0.18,0.001)
print(datas)
for index_exp in range(delay,len(datas)):
    if index_exp !=9:
        continue
    data_exp = datas[index_exp]['sscurve']
    index = index_exp - delay
    # print(data_exp['sscurve'])
    print(datas[index_exp]['size'], keys[index])
    x_average = df_Ni[keys[index]][0][0]['sscurve_ave'][0,:]
    y_average = df_Ni[keys[index]][0][0]['sscurve_ave'][1,:]
    # print(x_average)
    x_upper = df_Ni[keys[index]][0][0]['sscurve_upper'][0,:]
    y_upper_ave = df_Ni[keys[index]][0][0]['sscurve_upper'][1,:]
    x_lower = df_Ni[keys[index]][0][0]['sscurve_lower'][0,:]
    y_lower_ave = df_Ni[keys[index]][0][0]['sscurve_lower'][1,:]
    log_disrho = df_Ni[keys[index]][0][0]['logrho']
    gs_ave = keys[index]

    y_average = np.interp(x_data, x_average, y_average)
    y_upper_ave = np.interp(x_data, x_upper, y_upper_ave)
    y_lower_ave = np.interp(x_data, x_lower, y_lower_ave)

    # Set up figure and axis with larger size and tighter layout
    

    # Fill between upper and lower uncertainty bounds
    ax_d.fill_between(
        x_data, y_upper_ave, y_lower_ave, 
        alpha=0.1, color='gray', 
        label="Uncertainty range"
    )

    # Plot MDN average prediction
    ax_d.plot(
        x_data, y_average, 
        label='Average stress strain curve', color='black', linewidth=2.5
    )

    # Plot experimental data
    ax_d.scatter(
        data_exp[:, 0], data_exp[:, 1],
        label='Current Experiments', color='blue', 
        alpha=0.7, s=50, edgecolor='blue',marker='s'
    )

    # Axes labels and title
    ax_d.set_xlabel('Normal Strain', fontsize=18)
    ax_d.set_ylabel('Normal Stress (MPa)', fontsize=18)
    # ax_d.set_title(, fontsize=18)

    # Set axis limits
    ax_d.set_xlim([0, 0.15])
    ax_d.set_ylim([0, 700])
    ax_d.set_xticks([0.03,0.06,0.09,0.12,0.15])
    # Add grid for better readability
    # ax_d.grid(True, linestyle='--', alpha=0.3)

    # Customize ticks
    ax_d.tick_params(axis='both', labelsize=14)

    # Add legend
    ax_d.legend(
        loc="lower right", fontsize=12, 
        frameon=True, framealpha=0.9
    )
    ax_d.text(
        0.05, 0.95, 'NiCoCrFeMn',#+r'$d_\text{ave}$'+f' = {gs_ave/1e-6:.2f} μm' + '\n'+r"$\rho_0$"+f" = {10**log_disrho:.2e} " +"m$^{-2}$", 
        transform=ax_d.transAxes, fontsize=18, 
        verticalalignment='top', color='black',
        bbox=dict(facecolor='white', alpha=0.5, edgecolor='black')
    )
    



from spyder_kernels.utils.iofuncs import load_dictionary
data_number_Ni = np.arange(0,29)
gses = []
sses = []
dis = []
dis_stdv= []
# df_Al = pd.read_pickle('MDN_SS_Al_test'+ str(2) +'.txt')
path = 'clean_data3.spydata'
# fig2, ax2 = plt.subplots(figsize=(6, 4))


data = load_dictionary(path)
datas = data[0]["data"]
material_type = 'Ni'


# print(datas[0,:])
# print(datas[0])
# keys = [key for key in df_Ni.keys()]
# print([d['size'] for d in datas if ('size' in d and d['material'] == material_type)])
datas = [[d['size'],d["YS_observe"]] for d in datas if ('size' in d and d['material'] == material_type)]
print(len(datas))
# YS_total = []
datas = datas[1:]
YS_Ni = [float(d[1]) for d in datas]
Inrho_Ni = []
for k in range(1,8):
    # print(k)
    df_Ni = pd.read_pickle('MDN_SS_Ni_test'+ str(k) +'.txt')
    # + str(k)
    gses.extend([key for key in df_Ni.keys()])
    sses.extend([key for key in df_Ni.values()])
    
   
gs_Ni = [gses[num]  for num in data_number_Ni]
print(datas)
print(gs_Ni)
for ss in [sses[num]  for num in data_number_Ni]:
    d_ind = []
    
    for rand_ss in ss[0]: 
        d_ind.append(rand_ss['distance'])
    Inrho_Ni.append(rand_ss['logrho'])
    dis.append(np.mean(np.array(d_ind)))
    dis_stdv.append(np.std(np.array(d_ind)))
    
dis_Ni = dis
disStdv_Ni = dis_stdv
print('len_rho:',len(Inrho_Ni))

data_number_Cu = np.arange(0,28)
gses = []
sses = []
dis = []
Inrho_Cu = []
dis_stdv= []
for k in range(1,8):
    # print(k)
    df_Cu= pd.read_pickle('MDN2_SS_Cu_test'+ str(k) +'.txt')
    # + str(k)
    print(len(df_Cu))
    gses.extend([key for key in df_Cu.keys()])
    sses.extend([key for key in df_Cu.values()])

print(len(sses))
for ss in [sses[num] for num in data_number_Cu]:
    d_ind = []
    for rand_ss in ss[0]: 
        d_ind.append(rand_ss['distance'])
    Inrho_Cu.append(rand_ss['logrho'])
    dis.append(np.mean(np.array(d_ind)))
    dis_stdv.append(np.std(np.array(d_ind)))
    
gs_Cu = [gses[num]  for num in data_number_Cu]  
print(len(gs_Cu))
datas = data[0]["data"]
datas = [[d['size'],d["YS_observe"]] for d in datas if ('size' in d and d['material'] == 'Cu')]
datas = datas[:4] + datas[5:]
print(len(Inrho_Cu))
YS_Cu = [float(d[1]) for d in datas]

dis_Cu = dis
disStdv_Cu = dis_stdv


data_number_Al = np.arange(0,12)
gses = []
sses = []
dis = []
dis_stdv= []
Inrho_Al = []
Inrho_Al = []
for k in range(1,4):
    print(k)
    df_Al = pd.read_pickle('MDN_SS_Al_test'+ str(k) +'.txt')
    # + str(k)
    gses.extend([key for key in df_Al.keys()])
    sses.extend([key for key in df_Al.values()])
    
for ss in [sses[num] for num in data_number_Al]:
    d_ind = []
    for rand_ss in ss[0]: 
        d_ind.append(rand_ss['distance'])
    Inrho_Al.append(rand_ss['logrho'])
    dis.append(np.mean(np.array(d_ind)))
    dis_stdv.append(np.std(np.array(d_ind)))
 
gs_Al = [gses[num]  for num in data_number_Al]  
print(len(gs_Al))
datas = data[0]["data"]
datas = [[d['size'],d["YS_observe"]] for d in datas if ('size' in d and d['material'] == 'Al')]
print(len(Inrho_Al  ))
YS_Al = [float(d[1]) for d in datas]

dis_Al = dis
disStdv_Al = dis_stdv

#%%


dis_1 = [[d for d in dis_Ni if d < 0.4],[d for d in dis_Cu if d < 0.4],[d for d in dis_Al if d < 0.4]]
dis_0 = [dis_Ni, dis_Al, dis_Cu]
dis_2 = [[d for d in dis_Ni if d < 0.7 and d > 0.4],[d for d in dis_Cu if d < 0.7 and d > 0.4],[d for d in dis_Al if d < 0.7 and d > 0.4]]
dis_3 = [[d for d in dis_Ni if d >0.7 ],[d for d in dis_Cu if d >0.7 ],[d for d in dis_Al if d >0.7]]

# fig,ax = plt.subplots(figsize=(8, 6.5))
# plt.subplot(1,2,1)
ax_a.hist(dis_1,color=['#49beb7','#facf5a','#ff5959'],edgecolor="black",label = ['Ni','Cu','Al'], bins = [0.1,0.2,0.3,0.4])
ax_a.hist(dis_2,color=['#49beb7','#facf5a','#ff5959'],edgecolor="black",bins = [0.4,0.5,0.6,0.7])
ax_a.hist(dis_3,color=['#49beb7','#facf5a','#ff5959'],edgecolor="black",bins = [0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5])
ax_a.legend()
# ax_a.set_xticks(fontsize=18)
# plt.set_yticks(fontsize=18)
ax_a.set_ylabel('Count',fontsize = 22)
ax_a.set_xlabel(r'$\mathscr{D}$',fontsize = 22)
# ax_a.text(-0.08, 1.0,'(a)',transform=ax_a.transAxes,fontsize=24,color='black', ha='right', va='top',bbox=dict(facecolor='white', edgecolor='white',boxstyle="square,pad=0.8"))
# ax_a.tight_layout()
# plt.show()

#%%

# fig,ax = plt.subplots(figsize=(8, 6.5))
# plt.subplot(1,2,2)
ax_b.scatter(np.array(gs_Ni)/1e-6,dis_Ni,marker='o',s= 100, color = 'none', edgecolors ='#49beb7', linewidths=2, label = 'Ni')
ax_b.scatter(np.array(gs_Cu)/1e-6,dis_Cu,marker='s',s= 100, color = 'none', edgecolors = '#facf5a',label = 'Cu',linewidths=2)
ax_b.scatter(np.array(gs_Al)/1e-6,dis_Al,marker='D',s= 100, color = 'none', edgecolors ='#ff5959',label = 'Al',linewidths=2)
ax_b.set_xlabel(r'$d_{ave}$ (μm)',fontsize = 22)
# ax_b.set_xticks(fontsize=18)
# ax_b.set_yticks(fontsize=18)
ax_b.set_ylabel(r'$\mathscr{D}$',fontsize = 22)
ax_b.set_xticks([0,100,200,300,400,500,600])
ax_b.legend()
# ax_b.text(-0.12, 1.0,'(b)',transform=ax.transAxes,fontsize=24,color='black', ha='right', va='top',bbox=dict(facecolor='white', edgecolor='white',boxstyle="square,pad=0.8"))
# ax_b.tight_layout()
# ax_b.show()


# fig,ax = plt.subplots(figsize=(8, 6.5))
# plt.subplot(1,2,2)
# print(np.array(YS_Ni).ravel())
# print(np.array(dis_Ni).ravel())
# plt.scatter(np.array(Inrho_Ni).ravel(),np.array(dis_Ni).ravel(),marker='o',s= 100, color = 'none', edgecolors ='#49beb7', linewidths=2, label = 'Ni')
# plt.scatter(np.array(Inrho_Cu).ravel(),np.array(dis_Cu).ravel(),marker='s',s= 100, color = 'none', edgecolors = '#facf5a',label = 'Cu',linewidths=2)
# plt.scatter(np.array(Inrho_Al).ravel(),np.array(dis_Al).ravel(),marker='D',s= 100, color = 'none', edgecolors ='#ff5959',label = 'Al',linewidths=2)
# plt.xlabel(r'log($\rho_0$)',fontsize = 22)
# plt.xticks(fontsize=18)
# plt.yticks(fontsize=18)
# plt.ylabel(r'$\mathscr{D}$',fontsize = 22)
# plt.legend(fontsize =18)
# plt.text(-0.12, 1.0,'(b)',transform=ax.transAxes,fontsize=24,color='black', ha='right', va='top',bbox=dict(facecolor='white', edgecolor='white',boxstyle="square,pad=0.8"))
# plt.tight_layout()
# plt.savefig('NiCuAl_YS.png', dpi=300, bbox_inches='tight')  # Adjust filename and options
# plt.show()
#%%
gses = []
sses = []

# fig,ax = plt.subplots(figsize=(8, 6.5))
df_Ni = pd.read_pickle('MDN_SS_NiCoCr'+ str(1) +'.txt')
    # + str(k)
gses.extend([key for key in df_Ni.keys()])
sses.extend([key for key in df_Ni.values()])

df_Ni = pd.read_pickle('MDN_SS_NiCoCr'+ str(2) +'.txt')
    # + str(k)
gses.extend([key for key in df_Ni.keys()])
sses.extend([key for key in df_Ni.values()])

dis_NiCoCr = []
dis_NiCoCr_stdv = []   

Inrho_NiCoCr = []
gs_CA = [gses[num]  for num in range(0,8)]

for ss in [sses[num]  for num in range(0,8)]:
    d_ind = []
    
    for rand_ss in ss[0]: 
        d_ind.append(rand_ss['distance'])
    Inrho_NiCoCr.append(rand_ss['logrho'])
    # Inrho_CA.append(rand_ss['logrho'])
    dis_NiCoCr.append(np.mean(np.array(d_ind)))
    dis_NiCoCr_stdv.append(np.std(np.array(d_ind)))
    
ax_e.scatter(np.array(gses)/1e-6,dis_NiCoCr,marker='s',s= 200,color = 'none', edgecolors = 'blue',label = 'NiCoCr',lw = 4)
# plt.xlim([0,80])
# plt.scatter(np.array(Inrho_NiCoCr),dis_NiCoCr,marker='o',s= 100,color = '#49beb7',edgecolors='black',label = 'NiCoCr')
gses = []
sses = []


df_Ni = pd.read_pickle('MDN_SS_CA_test'+ str(2) +'.txt')
    # + str(k)
gses.extend([key for key in df_Ni.keys()])
sses.extend([key for key in df_Ni.values()])

dis_CA = []
dis_CA_stdv = []   
Inrho_CA = []
gs_CA = [gses[num]  for num in range(0,10)]

for ss in [sses[num]  for num in range(0,10)]:
    d_ind = []
    
    for rand_ss in ss[0]: 
        d_ind.append(rand_ss['distance'])
    Inrho_CA.append(rand_ss['logrho'])
    dis_CA.append(np.mean(np.array(d_ind)))
    dis_CA_stdv.append(np.std(np.array(d_ind)))
    

ax_e.scatter(np.array(gses)/1e-6,dis_CA,marker='d',s= 200,color = 'none', edgecolors ='black',label = 'Cantor Alloys',lw = 4)
# ax_e.show()
# ax_e.scatter(np.array(Inrho_CA),dis_CA,marker='s',s= 100,color = '#facf5a',edgecolors='black',label = 'Cantor Alloys')
# ax_e.scatter(np.array(gses)/1e-6,dis_CA_stdv,marker='o',s= 100,color = '#49beb7',edgecolors='black',label = 'Ni')
ax_e.legend(loc='upper right')
# ax_e.xlabel(r'$d_{ave}$[μm]',fontsize = 22)
ax_e.set_xlabel(r'log($\rho_0$)',fontsize = 22)
# ax_e.xticks(fontsize=18)
# ax_e.yticks(fontsize=18)
ax_e.set_ylabel(r'$\mathscr{D}$',fontsize = 22)
# ax_e.legend()
ax_e.set_xticks([10,20,30,40,50,60,70,80])
# fig = plt.figure(figsize=(20, 5))

# Yield_CA = [568,679,56,661,449,4.19,294,261,219,186]
# plt.scatter(np.array(Yield_CA),dis_CA,marker='d',s= 100,color = '#BDCDD6',edgecolors='black',label = 'Cantor Alloys')

# Yield_NiCoCr = [478,640,906,829,705,305,355,417]
# plt.scatter(np.array(Yield_NiCoCr),dis_NiCoCr,marker='s',s= 100,color = '#C88EA7',edgecolors='black',label = 'NiCoCr')
# plt.legend(fontsize =10)
# plt.xlabel(r'Yield stress[MPa]',fontsize = 20)
# plt.xticks(fontsize=18)
# plt.yticks(fontsize=18)
# plt.ylabel('Distance from experimental data',fontsize = 15)
# plt.show()
#%%
# fig,ax = plt.subplots(figsize=(8, 6.5))
# fig = plt.figure(figsize=(6, 6))

Yield_CA = [568,679,56,661,449,4.19,294,261,219,186]
ax_f.scatter(np.array(Yield_CA),dis_CA,marker='d',s= 200,color = 'none', edgecolors='black',label = 'Cantor Alloys', lw =4)


Yield_NiCoCr = [478,640,906,829,705,305,355,417]
ax_f.scatter(np.array(Yield_NiCoCr),dis_NiCoCr,marker='s',s= 200 ,color = 'none', edgecolors='blue',label = 'NiCoCr', lw = 4)
ax_f.legend(loc='upper right')
ax_f.set_xlabel(r'Yield Stress (MPa)',fontsize = 22)
# ax_f.set_xticks(fontsize=18)
# ax_f.set_yticks(fontsize=18)
ax_f.set_xticks([200,400,600,800,1000])
ax_f.set_ylabel(r'$\mathscr{D}$',fontsize = 22)
    # break
    #
labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
axes = [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f]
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
    ax.tick_params(direction='in', length=6, width=1.2, labelsize=18)
    ax.set_xlabel(ax.get_xlabel(), fontsize=24, labelpad=2)
    ax.set_ylabel(ax.get_ylabel(), fontsize=24, labelpad=2)
    ax.legend(fontsize= 18)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    # ax.set_xticks([0, 2, 4, 6, 8])
    # ax.set_yticks([0, 200, 400, 600])
    ax.tick_params(axis='both', labelsize=22)
    # ax.legend(prop={"size":24})
    if ax == ax_c or ax == ax_d:
        ax.legend(fontsize= 18,loc = 'lower right')
    if ax == ax_e or ax == ax_f:
        ax.legend(fontsize= 18,loc = 'upper right')
        ax.set_ylim([0,1.2])
        # ax.set_xlim([0,1.2])
    # key = label.strip('()')
    # x, y = label_coords.get(key, (-0.1, 1.1))
    # ax.text(x, y, f'({key})',
    #     transform=ax.transAxes,
    #     fontsize=24, va='top', ha='right',
    #     bbox=dict(facecolor='white', edgecolor='white', boxstyle="square,pad=0.3"))
#%%
fig_labels = {
    '(a)': (0.04, 1),
    '(b)': (0.54, 1),
    '(c)': (0.04, 0.68),
    '(d)': (0.54, 0.68),
    '(e)': (0.04, 0.35),
    '(f)': (0.54, 0.35),
}

for label, (x, y) in fig_labels.items():
    figs.text(x, y, label, fontsize=26, fontweight='normal', ha='right', va='top')
    
figs.subplots_adjust(wspace=0.16, hspace=0.09)
figs.tight_layout()
figs.savefig('Fig-3 distance.png')
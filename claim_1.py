# Figs. 9(a) and (b) show that most of the stress–strain curves predicted for pure metals have d < 1 

import pandas as pd
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from spyder_kernels.utils.iofuncs import load_dictionary
import matplotlib.gridspec as gridspec

figs = plt.figure(figsize=(8, 6.5), facecolor='white')
gs = gridspec.GridSpec(1, 1)

# Assign axes
# ax_a = fig.add_subplot(gs[0:1, 0:1])


#%%


plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
ax_a = figs.add_subplot(gs[0:1, 0:1])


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
    
data_number_Ni = np.arange(0,29) 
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
figs.tight_layout()
plt.savefig('Figure_claim_1.png',dpi=300)
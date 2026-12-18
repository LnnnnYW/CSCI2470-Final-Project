"""Small cross-dataset summary of source correlation experiments."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent/'outputs'
s=json.loads((root/'summary.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(7.2,5.1),layout='constrained',sharex=True)
for row,(label,data) in enumerate([('Simulation',s['correlation']),('PBMC',s['pbmc']['correlation'])]):
 for col,(metric,metric_label) in enumerate([('joint_mmd2','Joint MMD²'),('cross_cov_rmse','Cross-covariance RMSE')]):
  ax=axs[row,col]
  for m,l,color,marker in [('Concat independent','Concatenation','#2166ac','o'),('Attention independent','Cross-attention','#b35806','s')]:
   r=sorted([x for x in data if x['method']==m],key=lambda x:x['rho'])
   ax.errorbar([x['rho'] for x in r],[x[metric]['mean'] for x in r],yerr=[x[metric]['sd'] for x in r],label=l,color=color,marker=marker,ms=4,capsize=2,lw=1.2)
  ax.set_title(label+' – '+metric_label,fontsize=10)
  ax.set_xticks([0,.25,.5,.75,1])
  if row==1:ax.set_xlabel('Source correlation (ρ)')
axs[0,0].legend(frameon=False,fontsize=8,loc='upper left')
fig.savefig(root/'source_sensitivity.png',dpi=250,bbox_inches='tight')

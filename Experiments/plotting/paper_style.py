import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'A_lattice_sac':'#2878B5','B_mpr_mpc_lambda0p5_q':'#D62728','B_mpr_mpc_retained_hybrid':'#D62728'}
LABELS={'A_lattice_sac':'Lattice + SAC','B_mpr_mpc_lambda0p5_q':'MPR-MPC (Ours)','B_mpr_mpc_retained_hybrid':'Hybrid MPPI (1:0.25:0)'}

def style():
    import logging
    logging.getLogger('fontTools').setLevel(logging.WARNING)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.grid':False,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white','lines.linewidth':1.5})

def save(fig,path,*,technical=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if technical:fig.text(.5,.006,'Technical/pilot regression data — not independent validation',ha='center',fontsize=8,color='.4')
    for ext in ['pdf','svg','png']:fig.savefig(path.with_suffix('.'+ext),dpi=600,bbox_inches='tight')
    plt.close(fig)

#!/usr/bin/env python
import csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
rows=list(csv.DictReader(open(os.path.join(HERE,'results','prh_results.csv'),encoding='utf-8')))
OUT=os.path.join(HERE,'charts'); os.makedirs(OUT,exist_ok=True)

def get(section,metric,**kw):
    for r in rows:
        if r['section']==section and r['metric']==metric and all(r.get(k)==str(v) for k,v in kw.items()):
            return float(r['value'])
    return np.nan

# 1 geometry summary
fig,ax=plt.subplots(figsize=(7,4))
layers=['static','contextual']
x=np.arange(len(layers)); w=0.18
metrics=[('CKA','cka'),('RSA Spearman','rsa_spearman'),('NN@5 overlap','nn_overlap_at5'),('NN@10 overlap','nn_overlap_at10')]
for i,(label,metric) in enumerate(metrics):
    vals=[get('prh_geometry',metric,layer=l) for l in layers]
    ax.bar(x+i*w, vals, w, label=label)
# controls
for i,l in enumerate(layers):
    ax.plot([i+i*w for i in range(len(metrics))], [get('prh_control','cka_shuffled',layer=l), get('prh_control','rsa_shuffled',layer=l), get('prh_control','nn5_shuffled',layer=l), np.nan], 'kx', markersize=5)
ax.set_xticks(x+1.5*w); ax.set_xticklabels(layers)
ax.set_title('MiniCPM vs SmolLM geometry (x = shuffled control; CKA inflated by n<<d)')
ax.legend(fontsize=7); ax.grid(axis='y',alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT,'prh_geometry.png'),dpi=160); plt.close(fig)

# 2 alignment retrieval
fig,ax=plt.subplots(figsize=(7,4))
dims=[64,128,256,512]
for layer,marker in [('static','o'),('contextual','s')]:
    un=[get('exp_C_alignment','retrieval_top1_unaligned',dim=d) for d in dims]
    al=[get('exp_C_alignment','retrieval_top1_aligned',dim=d) for d in dims]
    ax.plot(dims, un, marker+'--', label=f'{layer} unaligned')
    ax.plot(dims, al, marker+'-', label=f'{layer} Procrustes aligned')
ax.set_xlabel('Common PCA dim'); ax.set_ylabel('Cross-model retrieval top1 (held-out)')
ax.set_title('Cross-model retrieval: Procrustes alignment effect')
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(-0.05,1.0)
fig.tight_layout(); fig.savefig(os.path.join(OUT,'prh_alignment_retrieval.png'),dpi=160); plt.close(fig)

# 3 cross-model HDC retrieval
fig,ax=plt.subplots(figsize=(7,4))
reps=['continuous','bipolar_rp10k','hybrid']
x=np.arange(len(reps)); w=0.35
al=[get('exp_E_cross_retrieval','top1_eval',rep=r,direction='minicpm_query_smollm_mem',aligned='True') for r in reps]
un=[get('exp_E_cross_retrieval','top1_eval',rep=r,direction='minicpm_query_smollm_mem',aligned='False') for r in reps]
ax.bar(x-w/2, al, w, label='Aligned (Procrustes)')
ax.bar(x+w/2, un, w, label='Unaligned control')
ax.set_xticks(x); ax.set_xticklabels(reps)
ax.set_ylabel('Top-1 cross-model retrieval (held-out)')
ax.set_title('Cross-model HDC retrieval (MiniCPM query -> SmolLM memory)')
ax.legend(fontsize=8); ax.grid(axis='y',alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT,'prh_cross_model_retrieval.png'),dpi=160); plt.close(fig)

# 4 PCA retention per model
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,model in zip(axes,['minicpm','smollm']):
    for layer in ['static','contextual']:
        vals=[get('pca_retention','nn_preservation_at5',layer=layer,model=model,dim=d) for d in dims]
        ax.plot(dims, vals,'o-',label=layer)
    ax.set_title(f'{model} PCA NN@5 preservation (eval)'); ax.set_xlabel('PCA dim'); ax.grid(alpha=0.3)
axes[0].set_ylabel('NN preservation @5'); axes[1].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT,'prh_pca_retention.png'),dpi=160); plt.close(fig)

print('charts written to',OUT)

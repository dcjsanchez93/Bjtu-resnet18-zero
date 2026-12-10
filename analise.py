# Bibliotecas
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

# Configuração
PENEIRAS = np.array([0.075, 0.25, 0.5, 1, 5, 10, 25])
DIAMETROS = PENEIRAS[1:-1]
REAIS = [f'real_{d:g}' for d in DIAMETROS]
ESTIMADAS = [f'pred_{d:g}' for d in DIAMETROS]
CLASSES = ['0,075–0,25', '0,25–0,5', '0,5–1', '1–5', '5–10', '10–25']
NOMES = {'cnn_propria':'CNN própria', 'resnet18_zero':'ResNet-18 do zero', 'resnet18_pre':'ResNet-18 pré-treinada', 'media_treino':'Média de treino'}
CORES = {'cnn_propria':'#0072B2', 'resnet18_zero':'#009E73', 'resnet18_pre':'#D55E00', 'media_treino':'#808080'}
TOL_EMPATE = 0.010001  # p.p.; rótulos exportados com precisão centesimal
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor':'white', 'axes.facecolor':'white'})

# Métricas de regressão e classificação complementar

def avaliar(d, tempo=np.nan):
    d = d.sort_values('image_path').reset_index(drop=True)
    y, p = d[REAIS].to_numpy(float), d[ESTIMADAS].to_numpy(float)
    if d.image_path.duplicated().any() or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Previsões inválidas.')
    if (np.diff(y, axis=1) < -1e-4).any() or (np.diff(p, axis=1) < -1e-4).any() or min(y.min(), p.min()) < -1e-4 or max(y.max(),p.max()) > 100.0001:
        raise ValueError('Curva fora dos limites granulométricos.')
    if d.groupby('group_id')[REAIS].nunique().max().max() != 1:
        raise ValueError('Referência inconsistente na composição.')
    e = p-y; a = np.abs(e)
    ss = ((y-y.mean(0))**2).sum(0)
    r2 = 1-np.divide((e**2).sum(0), ss, out=np.full(5,np.nan), where=ss>0)
    grupos = pd.DataFrame(e, columns=DIAMETROS).assign(group_id=d.group_id).groupby('group_id').mean()
    f = np.diff(np.column_stack([np.zeros(len(y)),y,np.full(len(y),100)]),axis=1)
    fp = np.diff(np.column_stack([np.zeros(len(p)),p,np.full(len(p),100)]),axis=1)
    ordem = np.sort(f,axis=1)
    validos = ordem[:,-1]-ordem[:,-2] > TOL_EMPATE
    # Argmax identifica apenas a fração de maior massa; não avalia a curva completa.
    yt, yp = f[validos].argmax(1), fp[validos].argmax(1)
    cm = confusion_matrix(yt,yp,labels=np.arange(6))
    pr,rc,f1,sup = precision_recall_fscore_support(yt,yp,labels=np.arange(6),zero_division=0)
    m = dict(modelo=d.modelo.iloc[0], n_imagens=len(y), n_composicoes=len(grupos), MAE_pp=a.mean(), MSE_pp2=(e**2).mean(), RMSE_pp=np.sqrt((e**2).mean()), R2_medio=np.nanmean(r2), MedAE_pp=np.median(a), bias_pp=e.mean(), P95_pp=np.quantile(a,.95), MAE_grupo_pp=np.abs(grupos.values).mean(), dentro_2_pp_pct=100*(a<=2).mean(), dentro_5_pp_pct=100*(a<=5).mean(), dentro_10_pp_pct=100*(a<=10).mean(), tempo_treino_s=tempo, n_dominante=int(validos.sum()), empates_reais=int((~validos).sum()), acuracia_dominante=accuracy_score(yt,yp), precision_macro=pr.mean(), recall_macro=rc.mean(), F1_macro=f1.mean())
    per = pd.DataFrame(dict(peneira_mm=DIAMETROS,MAE_pp=a.mean(0),RMSE_pp=np.sqrt((e**2).mean(0)),bias_pp=e.mean(0),R2=r2))
    classes = pd.DataFrame(dict(fracao_mm=CLASSES,precision=pr,recall=rc,F1=f1,suporte=sup))
    return m, per, cm, classes, grupos, y, p

# Figuras

def salvar(fig, pasta, nome):
    fig.tight_layout(); fig.savefig(pasta/f'{nome}.png',dpi=120,bbox_inches='tight'); plt.close(fig)


def curva(fig, ax, y, p, nome):
    ax.semilogx(PENEIRAS,np.r_[0,y,100],'o-',color='#333333',label='Real',ms=3)
    ax.semilogx(PENEIRAS,np.r_[0,p,100],'o--',color=CORES[nome],label=NOMES[nome],ms=3)
    ax.set(xlabel='Peneira (mm)',ylabel='Passante (%)',ylim=(-3,103)); ax.grid(alpha=.25); ax.legend(fontsize=8)


def matriz(ax, cm, titulo, vmax=None):
    im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=vmax if vmax else cm.max())
    ax.set(xticks=range(6),yticks=range(6),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Fração estimada (mm)',ylabel='Fração real (mm)',title=titulo)
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right',fontsize=8)
    for i in range(6):
        for j in range(6): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>(vmax or cm.max())*.6 else '#222',fontsize=9)
    return im


def analisar_individual(entrada, saida):
    entrada,saida=Path(entrada),Path(saida); tab=saida/'resultados'; figdir=saida/'figuras'; tab.mkdir(parents=True,exist_ok=True); figdir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(entrada/'previsoes_teste.csv'); h=pd.read_csv(entrada/'historico_treinamento.csv'); original=pd.read_csv(entrada/'metricas_originais.csv').iloc[0]
    nome=d.modelo.iloc[0]; m,per,cm,classes,grupos,y,p=avaliar(d,original.tempo_treino_s)
    for k in ['MAE_pp','RMSE_pp','R2_medio','MAE_grupo_pp']:
        if not np.isclose(m[k],original[k],atol=1e-5,rtol=0): raise ValueError(f'Divergência da métrica original: {k}')
    pd.DataFrame([m]).to_csv(tab/'metricas.csv',index=False); per.to_csv(tab/'metricas_por_peneira.csv',index=False); classes.to_csv(tab/'metricas_dominante.csv',index=False); pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(tab/'matriz_confusao.csv'); grupos.to_csv(tab/'erros_por_composicao.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,3.5)); ax[0].plot(h.epoca,h.mse_treino,label='Treino'); ax[0].plot(h.epoca,h.mse_val,label='Validação'); ax[0].set(ylabel='MSE (escala 0–1)',xlabel='Época'); ax[0].legend(); ax[1].plot(h.epoca,h.mae_val_pp,color=CORES[nome]); ax[1].set(xlabel='Época',ylabel='MAE de validação (p.p.)');
    for a in ax: a.axvline(h.loc[h.mse_val.idxmin(),'epoca'],color='#666',ls=':',label='Melhor MSE'); a.grid(alpha=.2)
    salvar(fig,figdir,'treinamento')
    fig,ax=plt.subplots(figsize=(6,4)); ax.bar([str(x) for x in DIAMETROS],per.MAE_pp,color=CORES[nome]); ax.set(xlabel='Peneira (mm)',ylabel='MAE (p.p.)',title='Erro por peneira'); salvar(fig,figdir,'erro_por_peneira')
    fig,ax=plt.subplots(figsize=(5.2,4.6)); hb=ax.hexbin(y.ravel(),p.ravel(),gridsize=32,mincnt=1,cmap='Blues',extent=(0,100,0,100)); ax.plot([0,100],[0,100],ls='--',color='#555'); ax.set(xlabel='Real (%)',ylabel='Estimado (%)',xlim=(0,100),ylim=(0,100),title='Passantes reais × estimados'); fig.colorbar(hb,ax=ax,label='Contagem'); salvar(fig,figdir,'real_vs_estimado')
    e=p-y; fig,ax=plt.subplots(1,2,figsize=(10,3.6)); ax[0].hist(e.ravel(),bins=32,color=CORES[nome]); ax[0].axvline(0,color='#333',ls='--'); ax[0].set(xlabel='Erro estimado − real (p.p.)',ylabel='Frequência'); ax[1].boxplot(e,tick_labels=[str(x) for x in DIAMETROS],showfliers=True); ax[1].axhline(0,color='#777',ls='--'); ax[1].set(xlabel='Peneira (mm)',ylabel='Erro (p.p.)'); salvar(fig,figdir,'distribuicao_erros')
    fig,ax=plt.subplots(figsize=(6,5.4)); limite=20; im=ax.imshow(grupos.values,aspect='auto',cmap='RdBu_r',vmin=-limite,vmax=limite); ax.set(xticks=range(5),xticklabels=DIAMETROS,xlabel='Peneira (mm)',ylabel='73 composições (ordenadas por ID)',title='Erro médio por composição e peneira'); fig.colorbar(im,ax=ax,label='Estimado − real (p.p.; escala ±20)'); salvar(fig,figdir,'mapa_erros')
    fig,ax=plt.subplots(figsize=(6,5)); matriz(ax,cm,'Fração predominante (análise complementar)'); salvar(fig,figdir,'matriz_confusao')
    order=np.argsort(np.abs(e).mean(1)); idx=[order[0],order[len(order)//2],order[-1]]; fig,ax=plt.subplots(1,3,figsize=(12,3.6)); ds=d.sort_values('image_path').reset_index(drop=True)
    for a,i,t in zip(ax,idx,['Menor MAE','MAE mediano','Maior MAE']): curva(fig,a,y[i],p[i],nome); a.set_title(f'{t}\n{ds.iloc[i].group_id} | {np.abs(e[i]).mean():.2f} p.p.')
    salvar(fig,figdir,'curvas_granulometricas')
    fig,ax=plt.subplots(figsize=(6,3.7)); vals=[m[f'dentro_{t}_pp_pct'] for t in [2,5,10]]; ax.bar(['≤ 2','≤ 5','≤ 10'],vals,color=CORES[nome]); ax.set(ylim=(0,105),xlabel='Tolerância (p.p.)',ylabel='Passantes dentro da tolerância (%)'); ax.bar_label(ax.containers[0],fmt='%.1f%%'); salvar(fig,figdir,'tolerancias')
    return pd.DataFrame([m])



if __name__ == '__main__':
    raiz = Path(__file__).resolve().parent
    print(analisar_individual(raiz/'dados', raiz).round(4).to_string(index=False))

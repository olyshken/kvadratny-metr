"""Воспроизводимый расчёт моделей аренды и покупки по данным проекта."""
from pathlib import Path
import json, csv
import numpy as np
from scipy import stats
from openpyxl import load_workbook
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
NAMES = ['Общая площадь', 'Жилая площадь', 'Число комнат', 'До метро', 'Ремонт', 'Оснащение', 'Центр']
SPECS = {'Базовая': [0,4,5,6], 'Базовая + комнаты': [0,2,4,5,6], 'Базовая + метро': [0,3,4,5,6], 'Базовая + комнаты и метро': [0,2,3,4,5,6], 'Жилая вместо общей': [1,4,5,6], 'Общая и жилая': [0,1,4,5,6]}

def read_data():
    wb = load_workbook(ROOT/'data.xlsx', read_only=True, data_only=True)
    rent = list(wb['Аренда'].iter_rows(min_row=2, values_only=True))
    sale = list(wb['Покупка'].iter_rows(min_row=2, values_only=True))
    wb.close()
    return rent, sale

def design(x, cols, log=False):
    z=x.copy()
    if log:
        for c in (0,1):
            if c in cols: z[:,c]=np.log(z[:,c])
    return np.column_stack((np.ones(len(z)), z[:,cols]))

def fit(X,y,log_response=True):
    b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b
    n,p=X.shape; df=n-p; rss=e@e; tss=np.sum((y-y.mean())**2); r2=1-rss/tss
    se=np.sqrt(np.diag(np.linalg.pinv(X.T@X))*rss/df); t=b/se
    f=(tss-rss)/(p-1)/(rss/df)
    vif=[]
    for i in range(1,p):
        a=X[:,i]; Z=np.delete(X,i,axis=1); err=a-Z@np.linalg.lstsq(Z,a,rcond=None)[0]
        vif.append(float(np.sum((a-a.mean())**2)/np.sum(err**2)))
    return dict(beta=b,se=se,t=t,p=2*stats.t.sf(abs(t),df),resid=e,fit=X@b,r2=r2,adj_r2=1-(1-r2)*(n-1)/df,F=f,F_p=stats.f.sf(f,p-1,df),vif=vif,smear=np.exp(e).mean() if log_response else None)

def r2(y,p): return float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2))
def mape(y,p): return float(100*np.mean(np.abs((y-p)/y)))

def cv(X,y,folds,log):
    target=np.log(y) if log else y; pred=np.empty(len(y))
    for test in folds:
        train=np.setdiff1d(np.arange(len(y)),test)
        b=np.linalg.lstsq(X[train],target[train],rcond=None)[0]
        p=X[test]@b
        pred[test]=np.exp(p)*np.exp(target[train]-X[train]@b).mean() if log else p
    return pred

def diagnostics(X,e):
    # White: константа, факторы, квадраты и попарные произведения; учитываем ранг.
    z=X[:,1:]; Z=np.column_stack([X]+[z[:,i]*z[:,j] for i in range(z.shape[1]) for j in range(i,z.shape[1])]); u=e**2
    v=u-Z@np.linalg.lstsq(Z,u,rcond=None)[0]; lm=len(e)*(1-(v@v)/np.sum((u-u.mean())**2)); df=np.linalg.matrix_rank(Z)-1
    jb=stats.jarque_bera(e); dw=np.sum(np.diff(e)**2)/np.sum(e**2)
    # Двусторонняя имитационная оценка p при фиксированной X. Начальное зерно исходного расчёта не сохранилось.
    rng=np.random.default_rng(42); Q=np.linalg.qr(X)[0]; extreme=0; total=100000
    for _ in range(total//1000):
        v=rng.normal(size=(1000,len(e))); v-=v@Q@Q.T
        sims=np.sum(np.diff(v,axis=1)**2,axis=1)/np.sum(v*v,axis=1)
        extreme+=np.sum(np.abs(sims-2)>=abs(dw-2))
    return {'white_LM':float(lm),'white_df':int(df),'white_p':float(stats.chi2.sf(lm,df)),'JB':float(jb.statistic),'JB_p':float(jb.pvalue),'DW':float(dw),'DW_p_simulation':float((extreme+1)/(total+1)), 'DW_simulations':total}

def main():
    OUT.mkdir(exist_ok=True)
    rent,sale=read_data(); a=np.array([r[2:] for r in rent],float); y=a[:,0]; x=a[:,1:]
    assert len(y)==323 and np.all(np.isfinite(a)) and np.all(y>0) and np.all(x[:,:2]>0)
    folds=np.array_split(np.random.default_rng(42).permutation(len(y)),5)
    # Таблица 3.1. Логарифмируем цену и включённые показатели площади.
    scores=[]; predictions={}
    for name,cols in SPECS.items():
        row={'спецификация':name}
        for log in (False,True):
            p=cv(design(x,cols,log),y,folds,log); label='log' if log else 'linear'; row[label]=mape(y,p); predictions[(name,log)]=p
        scores.append(row)
    # В полной модели по курсовой жилая площадь входит без логарифмирования.
    full_x=x.copy();full_x[:,0]=np.log(full_x[:,0]); full=fit(np.c_[np.ones(len(x)),full_x],np.log(y))
    cols=SPECS['Базовая + комнаты']; X=design(x,cols,True); m=fit(X,np.log(y)); p=np.exp(m['fit'])*m['smear']; cvp=predictions[('Базовая + комнаты',True)]
    diag=diagnostics(X,m['resid'])
    sale_x=np.array([[1,r[3],r[6],r[7],r[8]] for r in sale],float); sale_y=np.array([r[2] for r in sale],float); sm=fit(sale_x,sale_y,log_response=False)
    labels=['Константа','ln(общая площадь)','Число комнат','Ремонт','Оснащение','Центр']
    report={'n':len(y),'full_model':{'beta':full['beta'].tolist(),'p':full['p'].tolist(),'r2':full['r2'],'vif':full['vif']},'comparison':scores,'final_model':{'labels':labels,'beta':m['beta'].tolist(),'se':m['se'].tolist(),'t':m['t'].tolist(),'p':m['p'].tolist(),'vif':m['vif'],'r2_log':m['r2'],'adjusted_r2':m['adj_r2'],'F':m['F'],'F_p':m['F_p'],'smear':m['smear'],'r2_usd':r2(y,p),'r2_cv':r2(y,cvp),'mape_fit':mape(y,p),'mape_cv':mape(y,cvp)},'diagnostics':diag,'purchase_model':{'n':len(sale),'beta':sm['beta'].tolist(),'r2':sm['r2']}}
    original=json.JSONDecoder().raw_decode((ROOT/'index.html').read_text(encoding='utf-8').split('const data=',1)[1])[0]
    assert np.allclose(m['beta'],original['beta'],atol=1e-10,rtol=0) and np.isclose(m['smear'],original['smear']) and np.allclose(sm['beta'],original['saleBeta'])
    (OUT/'regression.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
    with (OUT/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['Номер','Фактическая аренда','Прогноз модели','Контрольный прогноз','Логарифмический остаток']);writer.writerows(zip([r[0] for r in rent],y,p,cvp,m['resid']))
    plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':150})
    def finish(name):
        plt.tight_layout();plt.savefig(OUT/name);plt.close()
    c=x.copy();c[:,0]=np.log(c[:,0]);corr=np.corrcoef(np.c_[np.log(y),c].T)
    plt.figure(figsize=(9,7));plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');plt.colorbar(); names=['ln(аренда)','ln(площадь)']+NAMES[1:];plt.xticks(range(8),names,rotation=40,ha='right');plt.yticks(range(8),names)
    for i in range(8):
        for j in range(8):plt.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',fontsize=8)
    finish('correlation.png')
    plt.figure(figsize=(7,5));plt.scatter(y,cvp,s=12,alpha=.7);plt.plot([y.min(),y.max()],[y.min(),y.max()]);plt.xlabel('Фактическая аренда, долл./мес.');plt.ylabel('Контрольный прогноз, долл./мес.');finish('prediction.png')
    plt.figure(figsize=(7,5));plt.scatter(m['fit'],m['resid'],s=12,alpha=.7);plt.axhline(0);plt.xlabel('Расчётный логарифм аренды');plt.ylabel('Остаток');finish('residuals.png')
    plt.figure(figsize=(7,5));stats.probplot(m['resid'],dist='norm',plot=plt);plt.title('Нормальный вероятностный график');plt.xlabel('Теоретические квантили');plt.ylabel('Эмпирические квантили');finish('qq.png')
    print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
    return report

if __name__=='__main__': main()

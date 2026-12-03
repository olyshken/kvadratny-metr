"""Финансовая оценка квартиры по формулам курсового проекта."""
import json, math
from scipy.optimize import brentq
from regression import ROOT, OUT, read_data, design, fit
import numpy as np

def simple(price,rent,initial,vacancy,cost,target=.06):
    if not (0<=vacancy<=12 and price+initial>0 and target>0): raise ValueError('Некорректные параметры')
    cf=rent*(12-vacancy)-cost
    return {'CF':cf,'yield_percent':100*cf/(price+initial),'payback_years':(price+initial)/cf if cf>0 else None,'max_price_simple':cf/target-initial}

def discounted(price,rent,initial,vacancy,cost,n,r,g):
    if not (isinstance(n,int) and n>0 and r>0 and -1<g<r and 0<=vacancy<=12 and price+initial>0): raise ValueError('Требуется n>0, r>0, -1<g<r и корректные затраты')
    C=rent*(12-vacancy)-cost; I0=price+initial
    if C<=0: raise ValueError('Для данной модели требуется положительный годовой поток')
    rent_pv=C*(1-(1+r)**(-n))/r
    V=C*(1+g)/(r-g); PV=rent_pv+V/(1+r)**n
    def npv(q): return -I0+sum(C/(1+q)**k for k in range(1,n+1))+V/(1+q)**n
    hi=1
    while npv(hi)>0: hi*=2
    irr=brentq(npv,-.999,hi)
    return {'C':C,'I0':I0,'PV_rent':rent_pv,'V_n':V,'PV':PV,'NPV':PV-I0,'IRR_percent':100*irr,'max_price_discounted':PV-initial}

def main():
    rent,sale=read_data();a=np.array([r[2:] for r in rent],float);m=fit(design(a[:,1:],[0,2,4,5,6],True),np.log(a[:,0]))
    def forecast(s,rooms,gear): return float(m['smear']*np.exp(m['beta']@np.array([1,np.log(s[3]),rooms,s[6],gear,s[8]])))
    # Условия базового примера (сценарные, не наблюдаемые рыночные параметры).
    s=sale[0]; a=forecast(s,2,6); params=dict(price=s[2],rent=a,initial=3000,vacancy=1,cost=900)
    report={'address':s[1],'monthly_rent':a,'scenario':dict(params,n=10,r=.06,g=.02),'simple':simple(**params),'discounted':discounted(**params,n=10,r=.06,g=.02),'sensitivity':[]}
    for v in range(7):
        report['sensitivity'].append({'vacancy':v,**discounted(**dict(params,vacancy=v),n=10,r=.06,g=.02)})
    report["scenarios"]=[{"name":name, **simple(**dict(params,vacancy=v,cost=c))} for name,v,c in [("Без простоя",0,600),("Базовый",1,900),("С повышенными расходами",2,1200)]]
    report["comparison"]=[]
    for sale_id in (2,3):
        obj=next(row for row in sale if row[0]==sale_id)
        q=dict(params,price=obj[2],rent=forecast(obj,2,6))
        report["comparison"].append({"address":obj[1],"monthly_rent":q["rent"],"simple":simple(**q),"discounted":discounted(**q,n=10,r=.06,g=.02)})
    OUT.mkdir(exist_ok=True);(OUT/'finance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()

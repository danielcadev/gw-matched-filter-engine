"""Regenerate the remaining aggregate table, then run the copied offline tests."""
import csv, numpy as np
import audit as a
from verify_original import tests

def wilson(k,n):
    q=1.959963984540054
    p=k/n
    mid=(p+q*q/(2*n))/(1+q*q/n)
    half=q*np.sqrt(p*(1-p)/n+q*q/(4*n*n))/(1+q*q/n)
    return [max(0,mid-half),min(1,mid+half)]

def efficiency():
    trials=list(csv.DictReader((a.OUT/'injections.csv').open()))
    eff=[]
    for k in a.INJECT:
        for target in a.SNRS:
            group=[r for r in trials if int(r["template"])==k and int(r["target"])==target]
            n=len(group)
            hit=sum(int(r["best"])>=0 for r in group)
            passed=sum(int(r["passed"]) for r in group)
            eff.append([k,a.chirp(k),target,n,hit,*wilson(hit,n),passed,*wilson(passed,n)])
    a.write("efficiency","template chirp_mass target trials recovered recovery_low recovery_high passed pass_low pass_high",eff)
if __name__=='__main__':
    efficiency()
    tests()

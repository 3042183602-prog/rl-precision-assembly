import json,csv
from pathlib import Path
from math import comb
def rd(t):
    p=Path("results/eval")/(t+"_episodes.csv")
    return list(csv.DictReader(open(p)))
def fisher(a,b,c,d):
    n=a+b+c+d; r1=a+b; c1=a+c
    def pr(x): return comb(r1,x)*comb(n-r1,c1-x)/comb(n,c1)
    p0=pr(a); tot=0.0
    lo=max(0,c1-(n-r1)); hi=min(r1,c1)
    for x in range(lo,hi+1):
        px=pr(x)
        if px<=p0+1e-12: tot+=px
    return tot
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    p=0.0
    for k in range(0,min(b,c)+1): p+=comb(n,k)*0.5**n
    return min(1.0,2*p)
A=rd("m43_A_L0ckpt_L2_lateralDR"); B=rd("m43_B_L1ckpt_L2_lateralDR")
C=rd("m43_C_L3_lateralDR"); K=rd("m43_CTRL_L2ckpt_L2_lateralDR")
def q(v,ps): 
    v=sorted(v); import math
    return [round(v[min(len(v)-1,max(0,int(round(p/100*(len(v)-1)))))],3) for p in ps]
out={}
for nm,g in (("A",A),("B",B),("CTRL",K),("C",C)):
    f=[float(r["max_force_n"]) for r in g]
    fi=[float(r["force_integral_ns"]) for r in g]
    st=[int(r["steps"]) for r in g]
    out[nm]={"force_p50_p90_p100":q(f,[50,90,100]),"n_force_gt10":sum(1 for x in f if x>10),
             "n_force_gt20":sum(1 for x in f if x>20),"n_force_gt30":sum(1 for x in f if x>30),
             "Fint_median":round(sorted(fi)[len(fi)//2],4),"steps_p50":sorted(st)[len(st)//2]}
print(json.dumps(out,indent=1))
# paired by seed
for v in ("chamfer","flat"):
    aa={int(r["seed"]):r["success"]=="True" for r in A if r["variant"]==v}
    bb={int(r["seed"]):r["success"]=="True" for r in B if r["variant"]==v}
    ks=sorted(set(aa)&set(bb))
    both=sum(1 for k in ks if aa[k] and bb[k]); ob=sum(1 for k in ks if bb[k] and not aa[k])
    oa=sum(1 for k in ks if aa[k] and not bb[k]); no=sum(1 for k in ks if not aa[k] and not bb[k])
    print(v,"paired n=%d both=%d onlyB=%d onlyA=%d none=%d mcnemar_p=%.5f"%(len(ks),both,ob,oa,no,mcnemar(ob,oa)))
sa=[r["success"]=="True" for r in A]; sb=[r["success"]=="True" for r in B]
x1=sum(sa); x2=sum(sb)
print("unpaired A %d/40 vs B %d/40 fisher_p=%.3g"%(x1,x2,fisher(x1,40-x1,x2,40-x2)))
print("CTRL %d/40 vs C %d/40"%(sum(r["success"]=="True" for r in K),sum(r["success"]=="True" for r in C)))
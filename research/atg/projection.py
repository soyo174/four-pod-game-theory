"""Complete effective first-thrust projection. Requires match_menu.py's
ordinary-contact bounds and the score certificate of free_projection.py.
"""
import io,csv,math
from collections import Counter
from itertools import product
from fractions import Fraction as F
from steering import HERE
from contact_bounds import I,UNIT,initial,step1
from free_projection import check_low,check_shield_first,last_shield
from match_menu import shield
from shield_policy import run_cases
from verify_rank import rank
from verify_tensor import det,matrix
C=range(3,129)
H=[0]+list(range(129,201))
U=[0,1,2]+list(range(129,201))
R=range(7,124)


def parts(a):
    z=[]
    for i in a:
        if z and z[-1][1]+1==i:z[-1][1]=i
        else:z.append([i,i])
    return z


def read():
    with (HERE/"data"/"free_pairs.csv").open() as f:
        s=[int(r["value"])for r in csv.DictReader(f)]
    return [s[i:i+201]for i in range(0,len(s),201)]


def run(write=False):
    rpt=Counter()
    states=[check_low(i,rpt)for i in range(7)]
    for i in range(122,201):check_shield_first(i,rpt)
    extra=run_cases()
    sh=[None]+[shield(i) for i in range(1,201)]
    assert all(sh[i][0]<sh[i][1] for i in C)
    assert all(sh[i][0]<=56999 for i in range(7,122))
    assert all(sh[i][0]<=73005 for i in C)
    assert all(sh[i][1]>=61157 for i in range(129,201))
    assert all(sh[i][1]<=86436 for i in range(129,201))
    # Worst case own costs on the safe indices, given any B strategy.
    # The 199 final thrust improves index 6 against the last shield.
    amax={i:max(sh[i][0],{3:209999,4:194999,5:139999,6:79137}.get(i,56999)) for i in C}
    # Whenever B stops its paired A from winning, these are lower
    # bounds on that B score. The only possible bad indices are in U.
    risk={0:81000,1:210000,2:210000}
    risk.update({i:sh[i][1] for i in range(129,201)})
    # A lower bound on A's own score imposed by the counterstrategy,
    # only needed when the other lane can beat this lane's A too.
    blocked={3:119426,4:119426,5:119426,6:79137}
    blocked.update({i:sh[i][0]for i in range(122,129)})
    threat={0:119425}
    threat.update({i:sh[i][1]for i in range(129,201)})
    def guaranteed(i,j):
        if i in C and j in C:return True
        if j in C:i,j=j,i
        return i in C and risk[j]>amax[i]
    def refuted(i,j):
        if i in U and j in U:return True
        if j in C:i,j=j,i
        return i in blocked and j in threat and blocked[i]>threat[j]
    def w(i):
        return ("right_"+str([0,4,7,10,13,17,20][i]) if i<7 else "shield")+"_then_shield"
    s=io.StringIO(newline="")
    wr=csv.writer(s,lineterminator="\n")
    wr.writerow(["A0_effective","A1_effective","value","rescue","B0_if_value_zero","B1_if_value_zero"])
    fixed=matrix()
    G=[]
    rescue=[]
    for i in range(201):
        row=[]
        for j in range(201):
            g=int(guaranteed(i,j))
            assert g+int(refuted(i,j))==1,(i,j)
            assert g>=fixed[i][j]
            if g!=fixed[i][j]:rescue.append([i,j])
            row.append(g)
            wr.writerow([i,j,g,g-fixed[i][j],"" if g else w(i),"" if g else w(j)])
        G.append(row)
    assert G==list(map(list,zip(*G)))
    assert sum(map(sum,G))==34178 and len(rescue)==38
    path=HERE/"data"/"free_pairs.csv"
    if write:path.write_text(s.getvalue(),encoding="utf8",newline="")
    else:assert path.read_text(encoding="utf8")==s.getvalue()
    unique=list(dict.fromkeys(tuple(row) for row in G))
    labels=[G.index(list(r))for r in unique]
    patterns=[[parts(i for i in range(201) if tuple(G[i])==r),parts(i for i in range(201) if r[i])]
              for r in unique]
    assert len(labels)==10 and rank(unique)==10 and all(G[30]) and all(G[7])
    win=[[G[i][j]for j in labels]for i in labels]
    labels.remove(7)
    loss=[[1-G[i][j]for j in labels]for i in labels]
    assert abs(det(win))==abs(det(loss))==1
    assert [i for i in range(201)if G[i][i]]==list(C)
    # Uniform on both axes, with or without a shared variable.
    hs={(i,j) for i in H for j in H}
    for i in range(122,129):
        for j in range(129,201):
            if sh[i][0]>sh[j][1]:
                hs.add((i,j));hs.add((j,i))
    assert len(hs)==5421 and all(not G[i][j]for i,j in hs)
    assert all(G[i][j]or (i,j) in hs for i in range(7,201) for j in range(7,201))
    assert 7*201<len(hs)
    # If at least one B is ordinary on 498 then that lane with i>=7 wins
    # at own cost below every dangerous B cost on the other lane.
    assert min(risk.values())>56999
    # If B shields twice the f=0 lane is lost; with the first shield and
    # either final command f>=1 is determined by sh, as verified in shield().
    z=step1(initial(2,(I(0),I(0),I(0)),10),10,None,False)
    z0=last_shield(z,10,10)
    assert z0[0].a>z0[1].b and z0[1]==I(119425)
    assert max(amax[i] for i in range(7,129))<81000
    assert max(sh[i][0] for i in range(1,129))<81000
    assert all(sh[i][0]<sh[i][1] for i in [1,2])
    # Shared randomness.
    assert [i for i in range(201)if all(G[i])]==list(R)
    assert not any(G[i][j] for i in U for j in U)
    assert len(C)==126 and len(U)==75 and len(R)==117
    m=max(sum(G[i][j] for j in U)for i in C if i not in R)
    assert m==66 and 201-150+m==117
    A0=[F(int(i not in R),84)for i in range(201)]
    A1=[F(int(i in R),117)for i in range(201)]
    V0=A1
    V1=[(1-84*q)/117 for q in V0]
    fair=[F(2,201)-q for q in V0]
    for p,q,x,y,z in ((A0,V0,A1,V1,F(84,201)),(V0,fair,fair,V0,F(1,2))):
        assert all(sum(t)==1 and min(t)>=0 for t in [p,q,x,y])
        for i in range(201):
            assert z*p[i]+(1-z)*x[i]==z*q[i]+(1-z)*y[i]==F(1,201)
            for j in range(201):
                if not G[i][j]:assert p[i]*q[j]==x[i]*y[j]==0
    assert all(G[i][(i+100)%201]for i in range(201))
    entropy=-sum(z/201*math.log2(z/201)for z in (84,117))
    return dict(converse=dict(rpt),extra=dict(extra),states=states,wins=sum(map(sum,G)),
                losing=40401-sum(map(sum,G)),rescued=rescue,patterns=patterns,
                win_det=det(win),loss_representatives=labels,loss_det=det(loss),loss_matrix=loss,
                product_forced_loss=len(hs),optimal_product=str(F(40401-len(hs),40401)),
                shared_cap="117/201",shared_entropy_bits=entropy,universal=parts(R))


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    z=run(True)
    print({k:v for k,v in z.items()if k not in ["loss_matrix","rescued"]})

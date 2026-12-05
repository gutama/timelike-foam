"""Independent finite-star reproduction directly from the paper's formulas.

Requires only NumPy and SciPy and the adjacent published numerical ledger.
The original rounded table values are retained; this evaluates them in a
direct local coordinate gauge instead of reconstructing each Gram matrix.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import root

ROOT = Path(__file__).resolve().parent
AREA, G, MASS, LAMBDA = .275, .005, 1.2, .5
HINGE = np.array([[0.,0.,0.,0.],[.2,1.,0.,0.],[-.15,2.,0.,0.]])
PAIRS = [(a,b) for a,b in combinations(range(5),2) if (a,b)!=(3,4)]


def ring(n, eps, lam, *, fermion=True, boson=True):
    th = (2*np.pi*np.arange(n)+eps/2)/n
    X = MASS**2-np.sin(th)**2
    Y = MASS**2+4*np.sin(th/2)**2-lam*AREA*eps/n
    sf, dsf = 0., 0.
    if fermion:
        if np.min(np.abs(X)) <= 1e-12:
            raise ValueError("inadmissible fermionic spectrum")
        sf = float(-2*np.log(np.abs(X)).sum())
        dsf = float(2/n*np.sum(np.sin(th)*np.cos(th)/X))
    sb, dsb = 0., 0.
    if boson:
        if np.min(Y) <= 1e-10:
            raise ValueError("inadmissible bosonic spectrum")
        sb = float(4*np.log(Y).sum())
        dsb = float(4/n*np.sum((np.sin(th)-lam*AREA)/Y))
    return np.array([sf, sb]), np.array([dsf, dsb]), float(Y.min())


def flux_curvature(n):
    rf=(MASS-np.sqrt(MASS**2-1))**2
    rb=((np.sqrt(MASS**2+4)-MASS)/2)**2
    d=np.gcd(n,2)
    z=(-rf)**(n//d)
    return -4*z/(d*(1-z)**2), 2*rb**n/(1-rb**n)**2


class Star:
    def __init__(self,n,kappa,reference=0.):
        self.n,self.k=n,kappa
        i=np.arange(n)
        self.t=np.sqrt(abs(kappa))
        self.d=.04*np.sin(2.1*i+.3)
        self.z=1+.12*np.cos(1.3*i+.5)
        self.r=1.1+.10*np.sin(.9*i+1.1)
        self.b=2*self.r*np.roll(self.r,-1)
        self.c=-kappa*(np.roll(self.d,-1)-self.d)**2-(np.roll(self.z,-1)-self.z)**2-self.r**2-np.roll(self.r,-1)**2
        self.metric=np.diag([-kappa,-1,-1,-1])
        self.s0=self.c+self.b*np.cos((2*np.pi-reference)/n)
        _, self.refpsi, _, self.branches=self.geometry(self.s0,None)

    def angle(self,s):
        v=(s-self.c)/self.b
        if np.any(np.abs(v)>=1):
            raise ValueError("rim angle outside domain")
        theta=np.arccos(v)
        if np.any(theta<=1e-4) or np.any(theta>=np.pi-1e-4):
            raise ValueError("degenerate hinge angle")
        return theta

    def geometry(self,s,branches):
        theta=self.angle(s)
        A=np.empty((self.n,len(PAIRS)))
        psi=A.copy()
        deriv=np.zeros_like(A)
        branch=np.ones_like(A)
        for j,th in enumerate(theta):
            next_i=(j+1)%self.n
            p=np.vstack([HINGE,[self.d[j],self.z[j],self.r[j],0],
                         [self.d[next_i],self.z[next_i],self.r[next_i]*np.cos(th),self.r[next_i]*np.sin(th)]])
            ns=[]
            slopes=[]
            sig=[]
            for a in range(5):
                ids=[v for v in range(5) if v!=a]
                E=p[ids[1:]]-p[ids[0]]
                # Exact outward affine conormal (up to positive scale).
                _,_,vh=np.linalg.svd(E,full_matrices=True)
                al=vh[-1]
                al*=1 if al@(p[a]-p[ids[0]])<0 else -1
                if a<3:
                    if abs(al[0])<1e-12:
                        raise ValueError("boundary facet is vertical")
                    w=al[1:]/al[0]
                    sign=np.sign(al[0])
                    factor=1+self.k*(w@w)
                    if factor<=1e-10:
                        raise ValueError("boundary facet is not spacelike")
                    normal=np.r_[-np.sign(self.k)*sign,-self.t*sign*w]/np.sqrt(factor) if self.t else np.r_[sign,w]
                    slopes.append(w)
                    sig.append(sign)
                    ns.append(normal)
                else:
                    u=-al[1:]/np.linalg.norm(al[1:])
                    slopes.append(u)
                    sig.append(0)
                    ns.append(np.r_[0,u])
            for i,(a,b) in enumerate(PAIRS):
                ids=[v for v in range(5) if v not in (a,b)]
                E=p[ids[1:]]-p[ids[0]]
                det=np.linalg.det(E@self.metric@E.T)
                if det<=0:
                    raise ValueError("nonspacelike boundary triangle")
                A[j,i]=np.sqrt(det)/2
                N,Np=ns[a],ns[b]
                if b<3:
                    natural=sig[a]*sig[b] if self.k<=0 else (1 if N@Np>=0 else -1)
                    sign=natural if branches is None else branches[j,i]
                    if self.k<=0 and natural!=sign:
                        raise ValueError("boundary branch crossed")
                    branch[j,i]=sign
                    if self.k==0:
                        psi[j,i]=sign*np.linalg.norm(slopes[a]-slopes[b])
                    elif self.k>0:
                        psi[j,i]=2*sign*np.arctan2(np.linalg.norm(N-sign*Np),np.linalg.norm(N+sign*Np))/self.t
                    else:
                        diff=N[1:]-sign*Np[1:]
                        d0=(N[1:]@N[1:]-Np[1:]@Np[1:])/(abs(N[0])+abs(Np[0]))
                        psi[j,i]=2*sign*np.arcsinh(np.sqrt(max(0.,diff@diff-d0*d0))/2)/self.t
                    # Both apexes present: only these areas vary with s_j.
                    q=p[ids[0]]
                    e1=p[3]-q
                    e2=p[4]-q
                    deriv[j,i]=(e1@self.metric@e1+e2@self.metric@e2-s[j])/(16*A[j,i])
                elif self.k==0:
                    psi[j,i]=sig[a]*(slopes[a]@slopes[b])
                elif self.k>0:
                    psi[j,i]=-np.arcsin(np.clip(N@Np,-1,1))/self.t
                else:
                    psi[j,i]=np.arcsinh(N[0]*Np[0]-N[1:]@Np[1:])/self.t
        return A,psi,deriv,branch

    def eval(self,s,alpha=.5,naive=False,boson=True,fermion=True):
        theta=self.angle(s)
        eps=2*np.pi-theta.sum()
        v=1/(self.b*np.sin(theta))
        A,psi,dA,_=self.geometry(s,self.branches)
        scale=self.t if naive else 1.
        use_fermion=bool(alpha and fermion)
        use_boson=bool(alpha and boson)
        f,df,mu=ring(self.n,eps,LAMBDA*scale,fermion=use_fermion,boson=use_boson)
        grav=-scale/(8*np.pi*G)*(AREA*eps+np.sum(A*(psi-self.refpsi)))
        ggrav=-scale/(8*np.pi*G)*np.sum((psi-self.refpsi)*dA,axis=1)
        mder=alpha*float(df.sum())
        return grav+alpha*float(f.sum()),ggrav+mder*v,eps,v,mu,ggrav,mder

    def hessian(self,s,alpha=.5,naive=False,boson=True,fermion=True):
        h=1e-5
        kw={"alpha":alpha,"naive":naive,"boson":boson,"fermion":fermion}
        _,_,eps,v,_,_,md=self.eval(s,**kw)
        ep=self.eval(s+h,**kw)
        em=self.eval(s-h,**kw)
        diag=(ep[5]-em[5]+md*(ep[3]-em[3]))/(2*h)
        lam=LAMBDA*(self.t if naive else 1.)
        use_fermion=bool(alpha and fermion)
        use_boson=bool(alpha and boson)
        dp=ring(self.n,eps+h,lam,fermion=use_fermion,boson=use_boson)[1]
        dm=ring(self.n,eps-h,lam,fermion=use_fermion,boson=use_boson)[1]
        m2=alpha*float(np.sum(dp-dm))/(2*h)
        return np.diag(diag)+m2*np.outer(v,v)

    def solve(self,**kw):
        s=self.s0.copy()
        for _ in range(40):
            val,g,eps,_v,mu,*_=self.eval(s,**kw)
            norm=np.linalg.norm(g)
            if norm<=1e-11:
                return s,eps,mu
            H=self.hessian(s,**kw)
            eig,U=np.linalg.eigh(H)
            step=-np.linalg.solve(H,g) if eig[0]>1e-8 else -U@((U.T@g)/np.maximum(eig,1e-4))
            step*=min(1.,.25/max(np.linalg.norm(step),1e-30))
            # Same damped Newton recipe as the paper.
            for j in range(25):
                a=2.**(-j)
                try:
                    vnew,gnew,*_=self.eval(s+a*step,**kw)
                except ValueError:
                    continue
                if vnew<=val+1e-4*a*(g@step) or np.linalg.norm(gnew)<.5*norm:
                    s=s+a*step
                    break
            else:
                raise ValueError("no admissible descent step")
        _,g,eps,_,mu,*_=self.eval(s,**kw)
        if np.linalg.norm(g)>1e-11:
            raise ValueError("iteration limit")
        return s,eps,mu


def check_close(x,y,label,tol=2e-7):
    if not np.allclose(x,y,atol=tol,rtol=tol):
        raise AssertionError(f"{label}: {x} != {y}")


def main():
    ledger=json.loads((ROOT/"data"/"hinge_dynamics.json").read_text())
    worst=0.
    for row in ledger["comparisons"]:
        star=Star(row["n"],row["kappa"],row["reference"])
        solved={}
        for kind,kw in [("vacuum",{"alpha":0.}),("fermion",{"boson":False}),("coupled",{})]:
            s,eps,mu=star.solve(**kw)
            solved[kind]=(s,eps,mu)
            expected=row[kind]
            check_close(s,expected["rim"],"stationary rim")
            check_close(eps,expected["deficit"],"stationary deficit")
            check_close(mu,expected["focusing_margin"],"stationary focusing margin")
            H=star.hessian(s,**kw)
            check_close(np.linalg.eigvalsh(H),expected["hessian_eigenvalues"],"stationary Hessian",5e-7)
            # Dense phase-gauge matrices independently evaluate the mode sums.
            n=star.n
            # Build explicit site shift to avoid relying on a circulant convention.
            T=np.zeros((4*n,4*n),complex)
            for i in range(n):
                j=(i+1)%n
                T[4*i:4*i+4,4*j:4*j+4]=np.eye(4) if j else np.diag(np.exp(1j*eps/2*np.array([1.,1.,-1.,-1.])))
            D=1j*MASS*np.eye(4*n)+(T-T.conj().T)/2
            F=(MASS**2+2-LAMBDA*AREA*eps/n)*np.eye(4*n)-T-T.conj().T
            modes,_,_=ring(n,eps,LAMBDA)
            check_close(modes,[-np.linalg.slogdet(D)[1],np.linalg.slogdet(F)[1]],"dense spectra",1e-10)
            worst=max(worst,abs(eps-expected["deficit"]))
        sv,_,muv=solved["vacuum"]
        sc,_,muc=solved["coupled"]
        Av,_,_,_=star.geometry(sv,star.branches)
        Ac,_,_,_=star.geometry(sc,star.branches)
        check_close(np.linalg.norm(sc-sv),row["rim_shift_norm"],"rim shift norm")
        check_close(np.max(np.abs(Ac-Av)),row["max_boundary_area_shift"],"max boundary area shift")
        check_close(muc-muv,row["focusing_margin_shift"],"focusing margin shift")
        if "max_interior_angle_shift" in row:
            check_close(np.max(np.abs(star.angle(sc)-star.angle(sv))),row["max_interior_angle_shift"],
                        "max interior angle shift")
    for row in ledger["weak_coupling"]:
        star=Star(row["n"],row["kappa"])
        s0=star.s0
        H=star.hessian(s0,alpha=0.)
        _,_,_,v,*_=star.eval(s0,alpha=0.)
        Q=v@np.linalg.solve(H,v)
        check_close(Q,row["Q"],"susceptibility")
        for r in row["rows"]:
            s,eps,_=star.solve(alpha=r["alpha"])
            check_close(eps,r["solution"]["deficit"],"weak-curvature solve")
    for row in ledger["flux"]:
        check_close(flux_curvature(row["n"]),[row["fermion_second"],row["boson_second"]],"flux curvature",1e-11)
    for scan in ledger["scans"]:
        n=scan["n"]
        for mode in ("controlled","naive"):
            for r in scan[mode]:
                star=Star(n,r["kappa"])
                kw={"naive":mode=="naive"}
                if not r["converged"]:
                    try:
                        star.solve(**kw)
                    except ValueError:
                        continue
                    raise AssertionError("expected guarded domain failure in this descent scan")
                s,eps,mu=star.solve(**kw)
                check_close(eps,r["deficit"],"contraction deficit")
                check_close(mu,r["focusing_margin"],"contraction margin")
                check_close(star.eval(s,**kw)[0],r["action_value"],"contraction action")
    for r in ledger["naive_local"]:
        star=Star(r["n"],r["kappa"])
        _,_,_,v,*_=star.eval(star.s0,alpha=0.)
        x=star.s0+v*r["predicted_slope"]/(r["speed"]*(v@v))
        sol=root(lambda s,st=star:st.eval(s,naive=True)[1],x,tol=1e-8)
        _,grad,eps,*_=star.eval(sol.x,naive=True)
        check_close(np.linalg.norm(grad),0.,"local saddle gradient",1e-8)
        check_close(eps,r["deficit"],"local branch")
        eig=np.linalg.eigvalsh(star.hessian(sol.x,naive=True))
        check_close(eig,r["hessian_eigenvalues"],"local Hessian",5e-7)
        assert sum(eig<0)==(1 if star.n%4==0 else 0)
    for row in ledger["differentiation"]:
        star=Star(3,row["kappa"])
        s,_,_=star.solve()
        h=row["step"]
        _,g,*_=star.eval(s)
        H=star.hessian(s)
        g_fd=np.empty_like(g)
        H_fd=np.empty_like(H)
        for j in range(star.n):
            step=np.zeros(star.n)
            step[j]=h
            vp,gp,*_=star.eval(s+step)
            vm,gm,*_=star.eval(s-step)
            g_fd[j]=(vp-vm)/(2*h)
            H_fd[:,j]=(gp-gm)/(2*h)
        assert row["gradient_error"]<2.1e-10
        assert row["hessian_error"]<5.2e-10
        assert np.linalg.norm(g-g_fd)<5e-10
        assert np.linalg.norm(H-H_fd,ord="fro")<1e-9
    check_schlafli(ledger["schlafli"])
    print("PASS: all published converged stationary, differentiation, weak-response, contraction, "
          f"flux-curvature and local-root examples; max comparison deficit error {worst:.3g}")


def check_schlafli(ledger_rows=None):
    """Use only affine coordinates and tangent-preserving conormal variations."""
    star=Star(4,0.,.25)
    th=star.angle(star.s0)[0]
    pstar=np.vstack([HINGE,[star.d[0],star.z[0],star.r[0],0],
                     [star.d[1],star.z[1],star.r[1]*np.cos(th),star.r[1]*np.sin(th)]])
    rng=np.random.default_rng(123)
    dm=rng.normal(scale=.04,size=(5,4))
    dm[4,1:]=dm[0,1:]
    da=rng.normal(scale=.05,size=(5,4))
    raw=np.array([[.05,-.03,.07,-.02],[-.04,.06,-.01,.08],[.03,.02,-.05,.04],
                  [-.02,-.07,.04,-.03],[.06,.01,-.02,.05]])
    cases=[
       ("sssss",np.array([[0.,0.,0.,0.],[.3,1.1,.1,-.2],[.2,-.1,1.2,.3],
                          [-.1,.2,-.2,1.3],[1.4,.35,.45,.25]]),da),
       ("ssssn",np.array([[0.,0.,0.,0.],[.2,1.,0.,0.],[.3,0.,1.,0.],
                          [-.2,.3,.5,0.],[.4,.25,.35,1.]]),None),
       ("sssnn",pstar,None),
       ("ssnnn",np.array([[0.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.1,0.],
                          [0.,0.,0.,1.2],[1.3,0.,0.,0.]]),dm)]

    def conormals(p):
        normals=[]
        signs=[]
        for a in range(5):
            ids=[j for j in range(5) if j!=a]
            E=p[ids[1:]]-p[ids[0]]
            _,_,vh=np.linalg.svd(E,full_matrices=True)
            al=vh[-1]
            al*=1 if al@(p[a]-p[ids[0]])<0 else -1
            if abs(al[0])<1e-10:
                signs.append(0)
                normals.append(-al[1:]/np.linalg.norm(al[1:]))
            else:
                signs.append(np.sign(al[0]))
                normals.append(al[1:]/al[0])
        return np.array(normals),np.array(signs)

    def angular(p,d=None):
        w,sg=conormals(p)
        dw=np.zeros_like(w)
        if d is not None:
            for a in range(5):
                ids=[j for j in range(5) if j!=a]
                E=p[ids[1:],1:]-p[ids[0],1:]
                Ed=d[ids[1:],1:]-d[ids[0],1:]
                if sg[a]:
                    dw[a]=np.linalg.solve(E,-(d[ids[1:],0]-d[ids[0],0])-Ed@w[a])
                else:
                    dw[a]=np.linalg.lstsq(np.vstack([E,w[a]]),np.r_[-Ed@w[a],0.],rcond=None)[0]
        areas=[]
        angles=[]
        derivs=[]
        for a,b in combinations(range(5),2):
            ids=[j for j in range(5) if j not in (a,b)]
            E=p[ids[1:]]-p[ids[0]]
            e,f=E
            if sg[a] and sg[b]:
                z=w[a]-w[b]
                length=np.linalg.norm(z)
                theta=sg[a]*sg[b]*length
                derivative=sg[a]*sg[b]*(z@(dw[a]-dw[b]))/length
            elif sg[a] or sg[b]:
                i,j=(a,b) if sg[a] else (b,a)
                theta=sg[i]*(w[i]@w[j])
                derivative=sg[i]*(dw[i]@w[j]+w[i]@dw[j])
            else:
                cos=w[a]@w[b]
                theta=np.arccos(np.clip(cos,-1,1))
                derivative=-(dw[a]@w[b]+w[a]@dw[b])/np.sqrt(max(1e-30,1-cos*cos))
            A=np.linalg.norm(np.cross(e[1:],f[1:]))/2 if sg[a] or sg[b] else np.linalg.norm(e[0]*f[1:]-f[0]*e[1:])/2
            areas.append(A)
            angles.append(theta)
            derivs.append(derivative)
        return np.array(areas),np.array(angles),np.array(derivs)

    expected=None
    if ledger_rows is not None:
        expected={r["topology"]:r for r in ledger_rows}
        assert list(expected)==[label for label,_,_ in cases]
    for label,p,d in cases:
        w,sg=conormals(p)
        assert np.count_nonzero(sg==0)==label.count("n")
        if d is None:
            d=raw.copy()
            nulls=np.flatnonzero(sg==0)
            for j in range(5):
                contain=[a for a in nulls if j!=a]
                if len(contain)>1:
                    d[j,1:]=0
                elif contain:
                    d[j,1:]-=(d[j,1:]@w[contain[0]])*w[contain[0]]
        A,theta,dt=angular(p,d)
        scale=np.sum(np.abs(A*dt))
        assert abs(A@dt)/scale<1e-12
        h=1e-6
        dp=(angular(p+h*d)[1]-angular(p-h*d)[1])/(2*h)
        assert abs(A@dp)/scale<1e-8
        for j,vel in enumerate((.7,-1.1,1.5)):
            q=p.copy()
            q[:,0]+=vel*q[:,j+1]
            Aq,tq,_=angular(q)
            assert abs(Aq@tq-A@theta)<1e-12
        if expected is not None:
            lrow=expected[label]
            assert lrow["analytic"]<1e-12
            assert lrow["finite_difference"]<1e-8
            assert lrow["shear"]<1e-12


if __name__=="__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 11 14:42:53 2024

@author: rkq
"""
import numpy as np
import numpy.linalg as la
import numpy.random as rd
from cgsplot import cgsplot,cmatplot
from RandomOp import * 

nr = np.array


CUTOFF = 1e-7
def spec(O):
    m,n = O.shape[:2]
    O_ = O.reshape((m*n,m*n))
    spectrum, vecs = la.eigh(O_)
    vecs = vecs.reshape(m,n,m*n)
    return spectrum,vecs

def spectrify(O):
    m,n = O.shape[:2]
    O_ = O.reshape((m*n,m*n))
    spectrum, vecs = la.eigh(O_)
    vecs = vecs.reshape(m,n,m*n)
    return spectrum,vecs


def random_bipartite_hermitian(da,db):
    O = rd.normal(size=(da,db,da,db))+rd.normal(size=(da,db,da,db))*1j
    return O + np.conj(O).swapaxes(0,2).swapaxes(1,3)
def rand_bipartite_pure(N,da,db):
    psi_nab = rd.normal(size=(N,da,db))+1j*rd.normal(size=(N,da,db))
    return psi_nab/np.sum(np.abs(psi_nab)**2,keepdims=True)
def truncate_raw(psi_nab,k):
    u,s,v = la.svd(psi_nab)
    s = s[:,:k]
    N = la.norm(s,axis=1,keepdims=False)
    s/=N[:,np.newaxis]
    return N,u[:,:,:k],s,v[:,:k,:]

def truncate(psi_nab,k):
    N,u,s,v = truncate_raw(psi_nab,k)
    return N, np.einsum("nij,nj,njk->nik",u,s,v)

def normalizer_help(x_):
    return 1/np.sqrt(x_)

def beye_like(rho):
    da,db = rho.shape[:2]
    return np.einsum("ij,kl->ikjl",np.eye(da),np.eye(db))

def reravel_spec(evals,evecs):
    return np.einsum("ij,j,kj",evecs,evals,np.conj(evecs))

def knumrange(W,k,N_samples=100,iters=100,direction=-1,vectors = False,all=False,cutoff=1e-7):
    #truncated lanzcos
    W_ = QS2((direction*W))
    spec =W_.spectrum()[0]
    lam_min = spec[0]
    lam_max = spec[-1]
    W_.rho = (W_.rho-lam_min*beye_like(W_.rho))/(lam_max-lam_min)
    L = []
    psi = truncate(rand_bipartite_pure(N_samples, W_.da, W_.db),k)[1]
    for i in range(iters):
        N, psi = truncate(W_.acton_n(psi),k)
        L.append(N.copy())
    L = nr(L)
    L = direction*((lam_max-lam_min)*L+lam_min)
    opti= direction*(np.max(direction*L))
    N = direction*((lam_max-lam_min)*N+lam_min)
    N = direction*(np.max(direction*N))
    print(N.shape)
    if (vectors == False)&(all == False):
        return opti
    if (vectors == False)&(all == True):
        return opti,L#direction*(np.max(direction*L))
    if (vectors == True)&(all == True):
        return opti,L,psi
    if (vectors == True)&(all == True):
        return L,psi
    if (vectors == True)&(all == False):
        return opti, psi[np.abs(L[-1,:]-opti)<cutoff,:,:]#psi[np.abs(N-opti)<cutoff,:,:]#, psi[np.abs(N-opti)<cutoff,:,:]





def BE_from_Witness(O,solver="mosek"):
    import picos as pc
    m,n = O.shape[:2]
    W = O.reshape(m*n,m*n)
    P= pc.Problem()
    W= pc.Constant(W)
    W = (W+W.H)/2
    rho = pc.HermitianVariable("rho", m*n)
    constr1 = (rho>>0)
    constr2 = (pc.partial_transpose(rho, dimensions=(m,n))>>0)
    constr3 = (pc.trace(rho)==1)
    P.set_objective("min", pc.trace(W*rho))
    P.add_constraint(constr1)
    P.add_constraint(constr2)
    P.add_constraint(constr3)
    sol = P.solve(solver=solver)
    return sol.reportedValue,nr(rho).reshape(m,n,m,n)

def ppt_reversibility(O,solver="mosek"):
    import picos as pc
    m,n = O.shape[:2]
    rho = O.reshape(m*n,m*n)
    rho_tb_map = (O.swapaxes(1,3)).swapaxes(1,2).reshape(m**2,n**2)
    P= pc.Problem()
    rho = pc.Constant(rho)
    W = (W+W.H)/2
    rho = pc.HermitianVariable("rho", m*n)
    constr1 = (rho>>0)
    constr2 = (pc.partial_transpose(rho, dimensions=(m,n))>>0)
    constr3 = (pc.trace(rho)==1)
    P.set_objective("min", pc.trace(W*rho))
    P.add_constraint(constr1)
    P.add_constraint(constr2)
    P.add_constraint(constr3)
    sol = P.solve(solver=solver)
    return sol.reportedValue,nr(rho).reshape(m,n,m,n)



def Dec_Witness_from_BE(O,solver="mosek"):
    import picos as pc
    m,n = O.shape[:2]
    rho = O.reshape(m*n,m*n)
    ###
    #Edge = GS((5,5), [[[0,2],[1,1],[2,0]]]).reshape(25,25)
    ###
    P= pc.Problem()
    rho= pc.Constant(rho)
    rho = (rho+rho.H)/2
    W_1 = pc.HermitianVariable("W_1", m*n)
    W_2 = pc.HermitianVariable("W_2", m*n)
    constr1 = (W_1>>0)
    constr2 = (W_2>>0)
    #constr2 = (pc.partial_transpose(rho, dimensions=(m,n))>>0)
    constr3 = (pc.trace(W_1)+pc.trace(W_2)==1)
    constr4 = pc.trace(W_1*rho+ W_2*pc.partial_transpose(rho, dimensions=(m,n)))==0
    P.set_objective("min", pc.trace(W_1*rho+ W_2*pc.partial_transpose(rho, dimensions=(m,n))))
    P.add_constraint(constr1)
    P.add_constraint(constr2)
    P.add_constraint(constr3)
    P.add_constraint(constr4)
    sol = P.solve()
    return sol.reportedValue,nr(W_1).reshape(m,n,m,n)+ np.einsum("ijkl->ilkj",nr(W_2).reshape(m,n,m,n))


def WitnessFromESv(rho):
    spectrum,vecs = spec(rho)
    #print(spectrum)
    spectrum = (spectrum>1e-4)
    P = np.einsum("ijm,klm,m->ijkl",vecs,np.conj(vecs),spectrum)
    spectrum,vecsQ = spec(rho.swapaxes(1,3))
    #print(spectrum)
    spectrum = (spectrum>1e-4)
    Ea= np.eye(rho.shape[0])
    Eb= np.eye(rho.shape[1])
    Q = np.einsum("ijm,klm,m->ijkl",vecsQ,np.conj(vecsQ),spectrum)
    Q_hyper = np.einsum("ehad,cg,bf ->  efghabcd",Q,Ea,Eb)
    Qhm = Q_hyper.reshape(2*[np.prod(rho.shape)])
    P_hyper = np.einsum("efab,cg,dh -> efghabcd",P,Ea,Eb)
    Phm = P_hyper.reshape(2*[np.prod(rho.shape)])
    Q_hyper = np.einsum("ehad,cbgf ->  efghabcd",Q,Q)
    Qhm = Q_hyper.reshape(2*[np.prod(rho.shape)])
    P_hyper = np.einsum("efab,cdgh -> efghabcd",P,P)
    Phm = P_hyper.reshape(2*[np.prod(rho.shape)])
    #print(la.eigvals(Qhm))
    #print(np.sum(la.eigvals(Qhm)))
    #print(la.svd(np.concatenate([Phm,Qhm]))[1])
    #print(np.sum((la.eigvalsh(Qhm@Phm@Qhm))))
    print(((la.eigvalsh(Qhm@Phm@Qhm))))
    #plt.hist(la.eigvalsh(Q))
    return P+Q.swapaxes(1,3)

def PPTFaceProj(rho,cutoff=1e-4):
    spectrum,vecs = spec(rho)
    #print(spectrum)
    spectrum = (spectrum>cutoff)
    P = np.einsum("ijm,klm,m->ijkl",vecs,np.conj(vecs),spectrum)
    spectrum,vecsQ = spec(rho.swapaxes(1,3))
    #print(spectrum)
    spectrum = (spectrum>1e-4)
    Ea= np.eye(rho.shape[0])
    Eb= np.eye(rho.shape[1])
    Q = np.einsum("ijm,klm,m->ijkl",vecsQ,np.conj(vecsQ),spectrum)
    Q_hyper = np.einsum("ehad,cg,bf ->  efghabcd",Q,Ea,Eb)
    Qhm = Q_hyper.reshape(2*[np.prod(rho.shape)])
    P_hyper = np.einsum("efab,cg,dh -> efghabcd",P,Ea,Eb)
    Phm = P_hyper.reshape(2*[np.prod(rho.shape)])
    Q_hyper = np.einsum("ehad,cbgf ->  efghabcd",Q,Q)
    Qhm = Q_hyper.reshape(2*[np.prod(rho.shape)])
    P_hyper = np.einsum("efab,cdgh -> efghabcd",P,P)
    Phm = P_hyper.reshape(2*[np.prod(rho.shape)])
    #print(((la.eigvalsh(Qhm@Phm@Qhm))))
    #plt.hist(la.eigvalsh(Q))
    return Qhm+Phm#P+Q.swapaxes(1,3)
def PPTFaceCoords(rho,cutoff=1e-4):
    proj = PPTFaceProj(rho,cutoff=cutoff)
    evals,evecs = la.eigh(proj)
    L=[]
    print(proj.shape)
    for i,val in enumerate(evals):
        if np.abs(val-2)<cutoff:
            L.append(evecs[:,i].reshape(rho.shape[0],rho.shape[1],rho.shape[0],rho.shape[1]))
    return L

def srkgn(V,k,N_samples=1000,N_parallel=100,thresh=1e-10,epochs=10,iters=100,rp=1e-14,
          max_sigma=1e-15,vecs = True,compressed_vecs=True):
    from tqdm import tqdm
    da,db,dim = V.shape
    o = min(da,db)
    x = rd.normal(size=(N_parallel,dim))+1j*rd.normal(size=(N_parallel,dim))
    ridge = rp*np.eye(2*dim)
    L = []
    tally=0
    pbar = tqdm(total=N_samples,desc = "#(SR k states)",unit="states")
    for ep in range(epochs):
        if tally>N_samples:
            break
        for i in range(iters):
            psi = np.einsum("ijk,lk->lij",V,x)
            u,s,v = la.svd(psi)
            u = u[:,:,k:].swapaxes(1,2)
            v = v[:,k:o,:]
            s = s[:,k:o]
            #print(s)
            #print(u.shape,v.shape,V.shape)
            M = np.einsum("ijl,ijm,lmk->ijk",np.conj(u),np.conj(v),V)
            A = np.concatenate((M, np.conj(M)),axis=2)
            dx = la.solve(np.einsum("ijk,ijl->ikl",np.conj(A),A)+ridge[np.newaxis,...],
                     -np.einsum("ijk,ij->ik",np.conj(A),s)
                )
            x+=((dx[:,:dim])+np.conj(dx[:,dim:]))/2
            x/= la.norm(x,axis=1,keepdims=True)
        Errs = np.sum(s,axis=1)
        x_converged = x[Errs<max_sigma,...]
        N_converged = x_converged.shape[0]
        L.append(x_converged.copy())
        tally+=N_converged
        pbar.update(N_converged)
        if tally>N_samples:
            break
        x[Errs<max_sigma,...] = rd.normal(size=(N_converged,dim))+1j*rd.normal(size=(N_converged,dim))            
    pbar.close()
    if compressed_vecs:
        return np.vstack(L)
    if vecs:
        return np.einsum("ijk,nk->nij",V,np.concatenate(L,axis=0))
    else:
        return V,np.concatenate(L,axis=0)

def H(x):
    return np.conj(x).T


def csign(x):
    return x /np.abs(x)

class QS2:
    def __init__(self,tensor_data,normalized = False):
        self.rho = tensor_data
        # (da,db,da,db)
        self.da,self.db = tensor_data.shape[:2]
        self.normalized = normalized
        self.rho = tensor_data
        if normalized:
            self.rho /= self.tr()
    def tr(self,party=-1):
        if party == 0:
            return np.einsum("ijik->jk",self.rho)
        elif party == 1:
            return np.einsum("ijkj-ik",self.rho)
        else:
            return np.einsum("ijij",self.rho)
    def plot(self):
        cgsplot(self.rho)# plotting utility
    def clip_spec(self,thresh=1e-8):
        """
        Sets small eigenvalues to zero. In-place operation

        Parameters
        ----------
        thresh : TYPE, optional
            DESCRIPTION. The default is 1e-8.

        Returns
        -------
        None.

        """
        evals,evecs = self.spectrum()
        rho_new = np.zeros_like(self.rho)
        for i,ev in enumerate(evals):
            if np.abs(ev)>thresh:
                rho_new+=ev * evecs[:,:,np.newaxis,np.newaxis,i]*np.conj(evecs[np.newaxis,np.newaxis,:,:,i])
        self.rho = rho_new
    def H(self):
        """
        Conjugate transpose

        Returns
        -------
        QS
            CT of operator

        """
        return QS2(
            np.conj(self.rho.swapaxes(0,2).swapaxes(1,3)), normalized = self.normalized)
    def T(self,party=0):
        if party == 0:
            return QS2(self.rho.swapaxes(0,2))
        elif party == 1:
            return QS2(self.rho.swapaxes(1,3))
        else:
            return QS2(self.rho.swapaxes(1,3))
    def swap_parties(self):
        return QS2(self.rho.swapaxes(0,1).swapaxes(2,3))
    def matplot(self):
        cmatplot(self.rho.reshape(self.da*self.db,self.da*self.db))
    def spectrum(self,evecs=True,hermitian=True):
        if hermitian:
            ev_func = la.eigh
        else:
            ev_func = la.eig
        evals_np,evecs_np = ev_func(self.rho.reshape(self.da*self.db,self.da*self.db))
        evecs = evecs_np.reshape(self.da,self.db,self.da*self.db)
        #for i in range(len(evals_np)):
        #    evecs[:,:,i]*=np.conj(csign(np.sum(evecs[0,:,i])))
        return evals_np, evecs
    def R(self,proj = True,cutoff = 1e-7):
        evals,evecs = self.spectrum()
        newop = np.zeros_like(self.rho)
        for i,lam in enumerate(evals):
            if lam>cutoff:
                newop += evecs[:,:,np.newaxis,np.newaxis,i]*np.conj(evecs)[np.newaxis,np.newaxis,:,:,i]
        return QS2(newop)
    def K(self,proj = True,cutoff = 1e-7):
        evals,evecs = self.spectrum()
        newop = np.zeros_like(self.rho)
        for i,lam in enumerate(evals):
            if lam<cutoff:
                newop += evecs[:,:,np.newaxis,np.newaxis,:i]*np.conj(evecs)[np.newaxis,np.newaxis,:,:i]
        return QS2(newop)
    def krr(self,k,thresh=1e-7,N=1000):
        p_i,e_i = self.spectrum()
        e_i = e_i[:,:,p_i>thresh]
        rk = e_i.shape[2]
        x = rd.normal(size=(N,rk))+rd.normal(size=(N,rk))*1j
        x/=la.norm(x,axis=1,keepdims=True)
        u,s,v = la.svd(np.einsum("ijk,Nk->Nij",e_i,x))
        b = s[:,k:]
        A = np.einsum("nij,njk,ikm-> njm", u[:,:,k:],v[:,k:,:],e_i)# check conjugation here...
        #la.solve(np.einsum("njm,njk->nkm",A,np.conj(A)),np.einsum("A,ni")#
    def test_ppt_extremality(self,cutoff=1e-7): # likely false
        PR = self.R(cutoff=cutoff)
        PTR = self.T(party=2).R(cutoff=cutoff)
        D = self.da*self.db
        PR = PR.rho.reshape(D,D)
        #PTR = PTR.reshape(D,D)
        sumP = np.einsum("ijkl,mnop->ipojknml",PTR).reshape(D**2,D**2) + np.einsum("ij,kl->iljk",PR,PR).reshape(D**2,D**"")
        if np.sum(la.eigvalsh(sumP)>(2-cutoff))!=1:
            return False
        else:
            return True
    def apply_analytical(self,f,hermitian=True):
        """
        Apply f to the eigenvalues

        Parameters
        ----------
        f : function(real)->real
            DESCRIPTION.
        hermitian : TYPE, optional
            DESCRIPTION. The default is True.

        Returns
        -------
        TYPE
            DESCRIPTION.

        """
        evals,evecs = self.spectrum(evecs=True,hermitian=hermitian)
        return QS2(
            np.einsum("ijm,m,klm->ijkl",
                      evecs,evals,np.conj(evecs)
                      )
            )
    def tensor(self,qs_):
        """
        Take the (flattened) tensor product across the AB bipartition

        Parameters
        ----------
        qs_ : TYPE
            DESCRIPTION.

        Returns
        -------
        TYPE
            DESCRIPTION.

        """
        da_,db_ = qs_.da,qs_.db
        return QS2(
            np.einsum("ijkl,mnop->imjnkolp",self.rho,qs_.rho).reshape(self.da*da_,self.db*db_,self.da*da_,self.db*db_)
            )
    def HS(self,qs_):
        """
        Hilbert-Schmidt inner product

        Parameters
        ----------
        qs_ : QS
            Other quantum state

        Returns
        -------
        complex
            value of inner product

        """
        return np.sum(np.conj(self.rho)*qs_.rho)
    def __mul__(self,qs_):
        return QS2(np.einsum("ijkl,klmn",self.rho,qs_.rho))
    def acton(self,ps):
        """
        Act on pure state with operator

        Parameters
        ----------
        ps : state[a,b]
            Pure state encoded as a matrix.

        Returns
        -------
        state[a,b]
            Resulting pure state

        """
        return np.einsum("ijkl,kl",self.rho,ps)
    def acton_n(self,ps):
        """
        Apply operator to a stack of vectors

        Parameters
        ----------
        ps : array[n,Ha,Hb]
            Stack of pure states

        Returns
        -------
        array[n,Ha,Hb]
            DESCRIPTION.

        """
        return np.einsum("ijkl,nkl->nij",self.rho,ps)
    def commutator(self,qs_):
        """
        Determine commutator between two operators

        Parameters
        ----------
        qs_ : operator[A,B,A,B]
            

        Returns
        -------for
        operator[A,B,A,B]
            commutator
        """
        return QS2(np.einsum("ijkl,klmn",self.rho,qs_.rho)-np.einsum("ijkl,klmn",qs_.rho,self.rho))
    def anticommutator(self,qs_):
        """
        Determine anticommutator between two operators

        Parameters
        ----------
        qs_ : operator[A,B,A,B]
            

        Returns
        -------
        operator[A,B,A,B]
            commutator
        """
        return QS2(np.einsum("ijkl,klmn",self.rho,qs_.rho)-np.einsum("ijkl,klmn",qs_.rho,self.rho))
    def vn_entropy(self,base=np.e):
        """
        Von-Neumann entropy

        Parameters
        ----------
        base : TYPE, optional
            basis for logarithm. The default is np.e.

        Returns
        -------
        TYPE
            DESCRIPTION.

        """
        spec = self.spectrum()[0]
        spec = spec[spec>0]
        return np.sum(-spec*np.log(spec))/np.log(base)
    def purity(self):
        """
        Determine the purity of the state

        Returns
        -------
        float
            purity.

        """
        return self.HS(self)
    def rank(self,cutoff = 1e-7): # assumes hermitian
        return np.sum(np.abs(la.eigvalsh(self.rho.reshape(self.da*self.db,self.da*self.db)))>cutoff)
    def birank(self,cutoff = 1e-7):
        return self.rank(cutoff=cutoff),self.T(party=2).rank(cutoff=cutoff)
    def SLOCCsp(self,M,party):
        if party==1:
            return QS2(np.einsum("ijkl,mi,nk",self.rho,M,np.conj(M)))
        elif party==2:
            return QS2(np.einsum("ijkl,mj,nl",self.rho,M,np.conj(M)))
        else:
            raise Exception("Please specify party (1 or 2)")
    def SLOCC(self,A,B):
        return self.SLOCCsp(A, 1).SLOCCsp(B, 2)
    def cb_slocc_sp(self,L,party): # add support for labeled tensor products
        """
        Local filtering in computational basis on one party.
        """
        mask = []
        d_tuple = (self.da,self.db)
        for i in range(d_tuple[party]):
            if i not in L:
                mask.append(i)
        if party == 0:
            return QS2(self.rho[mask,...][:,:,mask,:])
        elif party == 1:
            return QS2(self.rho[:,mask,...][...,mask])
    def cram_state_sp(self,party,cutoff=1e-7):
        if party ==1:
            rho_red = self.tr(party=2)
        elif party ==2:
            rho_red = self.tr(party=1)
        else:
            raise Exception("Please specify party (1 or 2)")
        evals,evecs = la.eigh(rho_red)
        obliq_proj = evecs[:,evals>cutoff]
        obliq_proj = np.conj(obliq_proj.T)
        return self.SLOCCsp(obliq_proj, party)
    def cram_state(self,cutoff=1e-7):
        return self.cram_state_sp(1,cutoff).cram_state_sp(2,cutoff)
    def ch_normalize(self,party):
        if party ==1:
            rho_red = self.tr(party=2)
        elif party ==2:
            rho_red = self.tr(party=1)
        else:
            raise Exception("Please specify party (1 or 2)")
        evals,evecs = la.eigh(rho_red)
        evals = 1/np.sqrt(evals)
        SL = reravel_spec(evals,evecs)
        return self.SLOCCsp(SL,party)
    def full_ch_normalize(self):
        return self.ch_normalize(1).ch_normalize(2)
    def knumrange(self,k,N_samples=100,iters=100,direction=-1,vectors = False,all=False,cutoff=1e-7):
        return knumrange(self.rho,k, N_samples=N_samples,iters=iters,direction=direction,vectors = vectors,all=all,cutoff=cutoff)
    def srk_in_range(self,k,N_samples=100,iters=100,cutoff=1e-7):
        opt,vects = knumrange(self.R().rho,k, N_samples=N_samples,iters=iters,direction=1,vectors=True,all=False,cutoff=cutoff)
        if np.abs(1-opt)<cutoff:
            return vects
        else:
            return nr([])
    def R_k(self,k,cutoff = 1e-3):
        #N = 50*self.da*self.db
        rk = self.rank()
        N = 10*rk**2
        #print(N)
        vecs = self.srk_in_range(k,N_samples=N,iters=700,cutoff=cutoff)
        if vecs.shape == (0,):
            return np.zeros_like(self.rho)
        P = QS2(np.einsum("nij,nkl->ijkl",vecs,np.conj(vecs))/vecs.shape[0])            
        evals,evecs = P.spectrum()
        #print(evals)
        P = np.zeros_like(P.rho)
        for i,lam in enumerate(evals):
            if lam>cutoff:
                P+=evecs[:,:,np.newaxis,np.newaxis,i]*np.conj(evecs)[np.newaxis,np.newaxis,:,:,i]
        return P
    def range_criterion(self,k,cutoff):
        return self.HS(QS2(self.R_k(k,cutoff)))
    def subtract_snk(self,k,cutoff=1e-7,nfac=100):
        """

        """
        import picos as pc
        #N = 50*self.da*self.db
        rk = self.rank()
        N = nfac*rk**2
        print(N)
        da,db = self.da,self.db
        vecs = self.srk_in_range(k,N_samples=N,iters=200,cutoff=cutoff)
        vecs = self.R().acton_n(vecs)
        N = vecs.shape[0]
        projs = (np.einsum("nij,nkl->nijkl",vecs,np.conj(vecs)))    
        M=projs.reshape([projs.shape[0]]+2*[self.da*self.db]).swapaxes(0,2).swapaxes(0,1)
        print(M[:,:,0])
        rho_flat = self.rho.reshape(2*[self.da*self.db,])
        #lam = pc.RealVariable("lam",N)
        lamL=[]
        cL = []
        constrL=[]
        #eps = pc.RealVariable("eps")
        P = pc.Problem()
        Mlam = 0
        for i in range(projs.shape[0]):
            l = pc.RealVariable(f"l_{i}")
            #Mlam+=M[:,:,i]*lam[i]
            Mlam+=M[:,:,i]*l
            cL.append(l)
            constrL.append(l>=0)
        rem = rho_flat-Mlam
        P.add_constraint(rem>>0)
        #P.add_constraint(rem.partial_transpose(1,(da,db))>>0)
        P.add_list_of_constraints(constrL)
        P.set_objective("max",pc.sum(cL))
        print(cL)
        print(P.solve(solver="mosek"))
        return QS2(rem,normalized=True)
    def srkgn(self,k,N_samples=1000,N_parallel=100,thresh=1e-10,epochs=10,iters=100,rp=1e-14,
              max_sigma=1e-15,vecs = True):
        from tqdm import tqdm
        evals,evecs = self.spectrum()
        evecs = evecs[:,:,evals>thresh]
        dim = evecs.shape[-1]
        o = min(self.da,self.db)
        x = rd.normal(size=(N_parallel,dim))+1j*rd.normal(size=(N_parallel,dim))
        ridge = rp*np.eye(2*dim)
        L = []
        tally=0
        pbar = tqdm(total=N_samples,desc = "#(SR k states)",unit="states")
        for ep in range(epochs):
            if tally>N_samples:
                break
            for i in range(iters):
                psi = np.einsum("ijk,lk->lij",evecs,x)
                u,s,v = la.svd(psi)
                u = u[:,:,k:].swapaxes(1,2)
                v = v[:,k:o,:]
                s = s[:,k:o]
                #print(s)
                #print(u.shape,v.shape,evecs.shape)
                M = np.einsum("ijl,ijm,lmk->ijk",np.conj(u),np.conj(v),evecs)
                A = np.concatenate((M, np.conj(M)),axis=2)
                dx = la.solve(np.einsum("ijk,ijl->ikl",np.conj(A),A)+ridge[np.newaxis,...],
                         -np.einsum("ijk,ij->ik",np.conj(A),s)
                    )
                x+=((dx[:,:dim])+np.conj(dx[:,dim:]))/2
                x/= la.norm(x,axis=1,keepdims=True)
            Errs = np.sum(s,axis=1)
            x_converged = x[Errs<max_sigma,...]
            N_converged = x_converged.shape[0]
            L.append(x_converged.copy())
            tally+=N_converged
            pbar.update(N_converged)
            if tally>N_samples:
                break
            x[Errs<max_sigma,...] = rd.normal(size=(N_converged,dim))+1j*rd.normal(size=(N_converged,dim))            
        pbar.close()
        if vecs:
            return np.einsum("ijk,nk->nij",evecs,np.concatenate(L,axis=0))
        else:
            return evecs,np.concatenate(L,axis=0)
    def srkgn_proj(self,W,vecs,k,N_samples=1000,N_parallel=100,thresh=1e-10,epochs=10,iters=100,rp=1e-14,
              max_sigma=1e-15):
        from tqdm import tqdm
        evals,evecs = self.spectrum()
        evecs = evecs[:,:,evals>thresh]
        dim = evecs.shape[-1]
        o = min(self.da,self.db)
        N_parallel = vecs.shape[0]#
        x = np.einsum("ijk,lij->lk",np.conj(evecs),vecs)#vecs.copy()#rd.normal(size=(N_parallel,dim))+1j*rd.normal(size=(N_parallel,dim))
        ridge = rp*np.eye(2*dim)
        L = []
        tally=0
        pbar = tqdm(total=N_samples,desc = "#(SR k states)",unit="states")
        for ep in range(epochs):
            if tally>N_samples:
                break
            for i in range(iters):
                psi = np.einsum("ijk,lk->lij",evecs,x)
                u,s,v = la.svd(psi)
                u = u[:,:,k:].swapaxes(1,2)
                v = v[:,k:o,:]
                s = s[:,k:o]
                #print(s)
                #print(u.shape,v.shape,evecs.shape)
                M = np.einsum("ijl,ijm,lmk->ijk",np.conj(u),np.conj(v),evecs)
                A = np.concatenate((M, np.conj(M)),axis=2)
                dx = la.solve(np.einsum("ijk,ijl->ikl",np.conj(A),A)+ridge[np.newaxis,...],
                         -np.einsum("ijk,ij->ik",np.conj(A),s)
                    )
                x+=((dx[:,:dim])+np.conj(dx[:,dim:]))/2
                x/= la.norm(x,axis=1,keepdims=True)
            for i in range(iters): # put the objective steps here
                psi = np.einsum("ijk,lk->lij",evecs,x)
                u,s,v = la.svd(psi)
                u = u[:,:,k:].swapaxes(1,2)
                v = v[:,k:o,:]
                s = s[:,k:o]
                #print(s)
                #print(u.shape,v.shape,evecs.shape)
                M = np.einsum("ijl,ijm,lmk->ijk",np.conj(u),np.conj(v),evecs)
                A = np.concatenate((M, np.conj(M)),axis=2)
                dx = la.solve(np.einsum("ijk,ijl->ikl",np.conj(A),A)+ridge[np.newaxis,...],
                         -np.einsum("ijk,ij->ik",np.conj(A),s)
                    )
                x+=((dx[:,:dim])+np.conj(dx[:,dim:]))/2
                x/= la.norm(x,axis=1,keepdims=True)
            Errs = np.sum(s,axis=1)
            x_converged = x[Errs<max_sigma,...]
            N_converged = x_converged.shape[0]
            L.append(x_converged.copy())
            tally+=N_converged
            pbar.update(N_converged)
            if tally>N_samples:
                break
            x[Errs<max_sigma,...] = rd.normal(size=(N_converged,dim))+1j*rd.normal(size=(N_converged,dim))            
        pbar.close()
        if vecs:
            return np.einsum("ijk,nk->nij",evecs,np.concatenate(L,axis=0))
        else:
            return evecs,np.concatenate(L,axis=0)
    def flat_extension(self,r,r_t,r_e,del_prods=False,thresh=1e-7,desired_prec=1e-13,iters=100,rp=1e-10,warmup=100,stepf=0.999):
        from scipy.sparse.linalg import cg
        P = self.R(cutoff=thresh).rho
        Q = self.T(party=1).R(cutoff=thresh).rho
        if del_prods:
            proj_prod = np.einsum("ijkl,kopn->ijlpno",self.rho,self.rho).reshape(self.da*self.db**2,self.da*self.db**2)
            pevals,pevecs = la.eigh(proj_prod)
            proj_prod = pevecs[:,pevals<thresh]@np.conj(pevecs[:,pevals<thresh]).T
            eigvals,eigvecs=la.eigh(proj_prod@np.einsum("abcd,cefg,fdhi->abehig",P,Q,P).reshape(self.da*self.db**2,self.da*self.db**2)@proj_prod)
        else:
            eigvals,eigvecs=la.eigh(np.einsum("abcd,cefg,fdhi->abehig",P,Q,P).reshape(self.da*self.db**2,self.da*self.db**2))
        eigvecs = eigvecs[:,eigvals>1-thresh]
        dim = eigvecs.shape[-1]
        basis = np.zeros((self.db,self.db,self.db**2),dtype=complex)
        o = self.db-r_e
        p = self.db-r
        q = self.db-r_t
        for i in range(self.db):
            basis[i,i,i]=1. 
        ctr = self.db
        isq2 = 1/np.sqrt(2)
        for i in range(self.db-1):
            for j in range(i+1,self.db):
                basis[i,j,ctr] = isq2
                basis[j,i,ctr] = isq2
                ctr+=1
        for i in range(self.db-1):
            for j in range(i+1,self.db):
                basis[i,j,ctr] = 1j*isq2
                basis[j,i,ctr] = -1j*isq2
                ctr+=1
        #import matplotlib.pyplot as plt
        #from cgsplot import cmatplot
        coords = eigvecs.reshape(self.da*self.db,self.db,dim)
        coords_t = eigvecs.reshape(self.da,self.db,self.db,dim).swapaxes(1,2).reshape(self.da*self.db,self.db,dim)
        #print(np.max(np.einsum("ijkl,klmn",self.T(party=1).R(cutoff=thresh).rho,coords_t.reshape(self.da,self.db,self.db,dim))-coords_t.reshape(self.da,self.db,self.db,dim)))
        rho_ci = la.pinv(self.rho.reshape(self.da*self.db,self.da*self.db),rcond=1e-9)
        rho_cit = la.pinv(self.T(party=1).rho.reshape(self.da*self.db,self.da*self.db),rcond=1e-9)
        x = (rd.normal(size=dim)+1j*rd.normal(size=dim))*1
        x_e = 1*rd.normal(size=(self.db**2)).astype(complex)
        x_e[:self.db]+=1
        tr = np.sum(x_e[:self.db])
        x_e/=tr
        x/=np.sqrt(tr)
        tensor_ = np.einsum("ij,ikl,jmn->kmln",rho_ci,np.conj(coords),coords)
        tensor_t = np.einsum("ij,ikl,jmn->kmln",rho_cit,np.conj(coords_t),coords_t)
        ridge = rp*np.eye(self.db**2+2*dim)
        #warmupf = True
        for i in range(iters):
            rho_e = np.einsum("ijk,k",basis,x_e)
            rho_ec = rho_e-np.einsum("kmln,l,n",tensor_,np.conj(x),x)#np.einsum("ij,ikl,jmn,l,n",rho_ci,np.conj(coords),coords,np.conj(x),x)
            rho_ect = rho_e.swapaxes(0,1)-np.einsum("kmln,l,n",tensor_t,np.conj(x),x)#np.einsum("ij,ikl,jmn,l,n->km",rho_ci,np.conj(coords_t),coords_t,np.conj(x),x)
            evals_e,evecs_e = la.eigh(rho_e)
            evals_e,evecs_e = evals_e[:o],evecs_e[:,:o]
            A = np.zeros((o+p+q,self.db**2+2*dim),dtype=complex)
            A[:o,:self.db**2] = np.einsum("mnj,mi,ni->ij",basis,np.conj(evecs_e),evecs_e)
            evals_ec,evecs_ec = la.eigh(rho_ec)
            evals_ec,evecs_ec = evals_ec[:p],evecs_ec[:,:p]
            #A = np.zeros((o,self.db**2+2*dim))
            #print(A[o:o+p,:self.db**2].shape,evecs_ec.shape)
            A[o:o+p,:self.db**2] = np.einsum("mnj,mi,ni->ij",basis,np.conj(evecs_ec),evecs_ec)
            A[o:o+p,self.db**2:self.db**2+dim] = -np.einsum("kmln,ki,mi,l->in",tensor_,np.conj(evecs_ec),evecs_ec,np.conj(x))
            A[o:o+p,self.db**2+dim:] = np.conj(A[o:o+p,self.db**2:self.db**2+dim])
            evals_ect,evecs_ect = la.eigh(rho_ect)
            evals_ect,evecs_ect = evals_ect[:q],evecs_ect[:,:q]
            #print(evals_ec)
            #print(evals_ect)
            #A = np.zeros((o,self.db**2+2*dim))
            A[o+p:o+p+q,:self.db**2] = np.einsum("nmj,mi,ni->ij",basis,np.conj(evecs_ect),evecs_ect)
            #A[o+p:o+p+q,int((self.db+1)*self.db/2):self.db**2]*=-1#Cancels error from PT i think
            A[o+p:o+p+q,self.db**2:self.db**2+dim] = -np.einsum("kmln,ki,mi,l->in",tensor_t,np.conj(evecs_ect),evecs_ect,np.conj(x))
            A[o+p:o+p+q,self.db**2+dim:] = np.conj(A[o+p:o+p+q,self.db**2:self.db**2+dim])
            #cmatplot(A)
            y = np.concatenate((evals_e,evals_ec,evals_ect))
            if np.all(np.abs(y)<desired_prec):
                print("in warmup")
                #print(b)
                print(i)
                iters=0
                break
            else:
                if i>warmup:
                    sol = la.solve(np.conj(A).T@A+ridge,-np.conj(A).T@y)
                else:
                    sol = cg(np.conj(A).T@A+1e-15*np.eye(self.db**2+2*dim),-np.conj(A).T@y)[0]
                x_e+=stepf*(sol[:self.db**2])
                x+=stepf*(sol[self.db**2:self.db**2+dim]+np.conj(sol[self.db**2+dim:]))/2
                tr = np.sum(x_e[:self.db])
                #x_e/=tr
                #x/=np.sqrt(tr)
        xi = np.einsum("ijk,k",coords,x).reshape(self.da,self.db,self.db)
        rho_new = np.zeros((self.da+1,self.db,self.da+1,self.db),dtype=complex)
        rho_new[:self.da,:,:self.da,:] = self.rho
        rho_new[:self.da,:,self.da,:] = xi
        rho_new[self.da,:,:self.da,:] = np.conj(xi).swapaxes(1,2).swapaxes(0,1)
        rho_new[self.da,:,self.da,:] = rho_e
        return QS2(rho_new)
    def dim_of_extension(self,party=1,thresh = 1e-10,del_prod=False):
        P = self.R(cutoff=thresh).rho
        Q = self.T(party=1).R(cutoff=thresh).rho
        if del_prod==False:
            return np.sum(la.eigvalsh(np.einsum("abcd,cefg,fdhi->abehig",P,Q,P).reshape(self.da*self.db**2,self.da*self.db**2))>1-thresh)
        else:
            proj_prod = np.einsum("ijkl,kopn->ijlpno",self.rho,self.rho).reshape(self.da*self.db**2,self.da*self.db**2)
            pevals,pevecs = la.eigh(proj_prod)
            #print(pevals)
            proj_prod = pevecs[:,pevals<thresh]@np.conj(pevecs[:,pevals<thresh]).T
            #print(la.eigvals(proj_prod))
            eigvals,eigvecs=la.eigh(proj_prod@(np.einsum("abcd,cefg,fdhi->abehig",P,Q,P).reshape(self.da*self.db**2,self.da*self.db**2))@proj_prod)
            print(eigvals)
            return np.sum(eigvals>1-thresh)
    def diag_slocc(self,Da,Db):
        return QS2(self.rho*Da[:,np.newaxis,np.newaxis,np.newaxis]*Db[np.newaxis,:,np.newaxis,np.newaxis]*np.conj(Da)[np.newaxis,np.newaxis,:,np.newaxis]*np.conj(Db)[np.newaxis,np.newaxis,np.newaxis,:])
    def apply_channel(self,qs2,wiring=(1,1)):
        if wiring==(1,1):
            return QS2(np.einsum("ijkl,inkp->njpl"))
    def optimize_ppt(self,state=True,solver="mosek"):
        if state:
            val,state = BE_from_Witness(self.rho,solver=solver)
            state = QS2(state)
            return val,state
        else:
            return BE_from_Witness(self.rho,solver=solver)[0]
    #def ppt_reversibility(self):
    def standard_dec_w(self,thresh):
        return self.R(cutoff = thresh).rho+self.T(party=1).R(cutoff = thresh).T(party=1).rho
    def optimize_decomposable_w(self,state=True,solver="mosek"):
        if state:
            val,W = Dec_Witness_from_BE(self.rho,solver=solver)
            W = QS2(W)
            return val,W
        else:
            return Dec_Witness_from_BE(self.rho,solver=solver)[0]   
    def is_ppt_extremal(self,thresh=1e-6,rank=False,exc=True):
        """
        Check if present state is an extreme pont of the PPT set, using 
        the method of Ovrum, Leinaas, et.al.
        Instead of a Boolean, the dimension of the face of the PPT set 
        containing the state can be returned.

        Parameters
        ----------
        thresh : TYPE, optional
            truncation parameter for small eigenvalues. The default is 1e-6.
        rank : TYPE, optional
            return face dimension instead of bool. The default is False.

        Raises
        ------
        Exception
            DESCRIPTION.

        Returns
        -------
        int
            Either extremality as a bool, or the dimension of the minimal face containing
            the state

        """
        spectrum,vecs = self.spectrum()
        #print(spectrum)
        spectrum = (spectrum>thresh)
        #print(spectrum)
        P = np.einsum("ijm,klm,m->ijkl",vecs,np.conj(vecs),spectrum)
        spectrum,vecsQ = self.T(party=1).spectrum()
        #print(spectrum)
        spectrum = (spectrum>thresh)
        #print(np.sum(spectrum))
        Ea= np.eye(self.da)
        #
        Eb= np.eye(self.db)
        Q = np.einsum("ijm,klm,m->ijkl",vecsQ,np.conj(vecsQ),spectrum)
        Q_hyper = np.einsum("ehad,cg,bf ->  efghabcd",Q,Ea,Eb)
        Qhm = Q_hyper.reshape(2*[np.prod(self.rho.shape)])
        P_hyper = np.einsum("efab,cg,dh -> efghabcd",P,Ea,Eb)
        Phm = P_hyper.reshape(2*[np.prod(self.rho.shape)])
        #abcd->adcb efgh->ehgf
        Q_hyper = np.einsum("ehad,cbgf ->  efghabcd",Q,Q)
        Qhm = Q_hyper.reshape(2*[np.prod(self.rho.shape)])
        P_hyper = np.einsum("efab,cdgh -> efghabcd",P,P)
        Phm = P_hyper.reshape(2*[np.prod(self.rho.shape)])
        #print(la.eigvals(Qhm))
        #print(np.sum(la.eigvals(Qhm)))
        #print(la.svd(np.concatenate([Phm,Qhm]))[1])
        #print(np.sum((la.eigvalsh(Qhm@Phm@Qhm))))
        #print(((la.eigvalsh(Qhm@Phm@Qhm))))
        #spec_hyper = la.eigvalsh(Qhm@Phm@Qhm)
        #print(la.eigvalsh(Qhm)[-30:])
        spec_hyper = la.eigvalsh(Qhm@Phm@Qhm)# la.eigvalsh(Qhm+Phm)/2 #
        print(spec_hyper[-10:])
        if rank ==True:
            return np.sum(spec_hyper>1-thresh)
        if (spec_hyper[-2]>1-thresh):
            return False
        elif (spec_hyper[-1]>1-thresh):
            return True
        else:
            if exc:
                raise Exception("Error, ill defined")
            else:
                return False
        #plt.hist(la.eigvalsh(Q))
        #return P+Q.swapaxes(1,3)
    def random_ppt_component(self,thresh=1e-5,solver="mosek"):
        import picos as pc
        m,n = self.da,self.db
        P = self.R(cutoff=thresh).rho
        Q = self.T(party=1).R(cutoff=thresh).T(party=1).rho
        #print(la.eigvalsh(P.reshape(12,12)))
        #print(la.eigvalsh(Q.reshape(12,12)))
        cgsplot(P+Q)
        W_c = (P+Q).reshape(self.da*self.db,self.da*self.db)
        W = random_herm(m,n,1)[0].reshape(m*n,m*n)
        P= pc.Problem()
        W= pc.Constant(W)
        W_c = pc.Constant(W_c)
        W = (W+W.H)/2
        W = pc.Constant(W)
        rho = pc.HermitianVariable("rho", m*n)
        constr1 = (rho>>0)
        constr2 = (pc.partial_transpose(rho, dimensions=(m,n))>>0)
        constr3 = (pc.trace(rho)==1)
        #
        constr4 = (pc.trace(rho*W_c)==2)
        #constr4 = (pc.trace(rho*W_c)>=2-1e-5)
        P.set_objective("min", pc.trace(W*rho))
        P.add_constraint(constr1)
        P.add_constraint(constr2)
        P.add_constraint(constr3)
        P.add_constraint(constr4)
        sol = P.solve(solver=solver)
        print(constr4)
        return QS2(nr(rho).reshape(m,n,m,n))
    def random_closeby(self,thresh=1e-5,solver="mosek"):
        import picos as pc
        m,n = self.da,self.db
        P = self.R(cutoff=thresh).rho
        Q = self.T(party=1).R(cutoff=thresh).T(party=1).rho
        #print(la.eigvalsh(P.reshape(12,12)))
        #print(la.eigvalsh(Q.reshape(12,12)))
        #cgsplot(P+Q)
        W_c = (P+Q).reshape(self.da*self.db,self.da*self.db)
        W = 0.001*random_herm(m,n,1)[0].reshape(m*n,m*n)
        P= pc.Problem()
        W= pc.Constant(W) +W_c
        W_c = pc.Constant(W_c)
        W = (W+W.H)/2
        W = pc.Constant(W)
        rho = pc.HermitianVariable("rho", m*n)
        constr1 = (rho>>0)
        constr2 = (pc.partial_transpose(rho, dimensions=(m,n))>>0)
        constr3 = (pc.trace(rho)==1)
        #
        #constr4 = (pc.trace(rho*W_c)==2)
        #constr4 = (pc.trace(rho*W_c)>=2-1e-5)
        P.set_objective("max", pc.trace(W*rho))
        P.add_constraint(constr1)
        P.add_constraint(constr2)
        P.add_constraint(constr3)
        #P.add_constraint(constr4)
        sol = P.solve(solver=solver)
        #print(constr4)
        return QS2(nr(rho).reshape(m,n,m,n))
    def random_P_component(self,thresh=1e-5,solver="mosek"):
        import picos as pc
        m,n = self.da,self.db
        P = self.R(cutoff=thresh).rho
        Q = self.T(party=1).R(cutoff=thresh).T(party=1).rho
        #print(la.eigvalsh(P.reshape(12,12)))
        #print(la.eigvalsh(Q.reshape(12,12)))
        cgsplot(P+Q)
        W_c = P.reshape(self.da*self.db,self.da*self.db)
        W = random_herm(m,n,1)[0].reshape(m*n,m*n)
        P= pc.Problem()
        W= pc.Constant(W)
        W_c = pc.Constant(W_c)
        W = (W+W.H)/2
        W = pc.Constant(W)
        rho = pc.HermitianVariable("rho", m*n)
        constr1 = (rho>>0)
        constr2 = (pc.partial_transpose(rho, dimensions=(m,n))>>0)
        constr3 = (pc.trace(rho)==1)
        constr4 = (pc.trace(rho*W_c)>=1-thresh)
        P.set_objective("min", pc.trace(W*rho))
        P.add_constraint(constr1)
        P.add_constraint(constr2)
        P.add_constraint(constr3)
        P.add_constraint(constr4)
        sol = P.solve(solver=solver)
        print(constr4)
        return QS2(nr(rho).reshape(m,n,m,n))
    def make_symmetric_subspace(self,k,thresh=1e-8):
        from itertools import combinations_with_replacement
        evals,evecs = self.spectrum()
        evecs = evecs[:,:,evals>thresh]
        da,db = evecs.shape[:2]
        m = evecs.shape[2]
        tuples = list(combinations_with_replacement(range(m), k))
        factorials_to_k = [1]
        basis = np.zeros(k*[da]+k*[db]+[len(tuples)])
        for i in range(1,k):
            factorials_to_k.append(factorials_to_k[-1]*i)
        for (i,tup) in enumerate(tuples):
            multis = np.zeros(m,dtype=int)
            for el in tup:
                multis[el]+=1
            normalization = factorials_to_k[multis]
            for el in multis:
                normalization/=factorials_to_k[el]
            normalization = np.sqrt(normalization)
            basis[...,i] = np.einsum()



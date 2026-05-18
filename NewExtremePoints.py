#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import numpy as np
import numpy.random as rd
import numpy.linalg as la
sq2i = 1/np.sqrt(2)

def hmat_basis(n):
    basis =  np.zeros((n**2,n,n),dtype=complex)
    for i in range(n):
        basis[i,i,i]=1
    ctr=n
    for i in range(n-1):
        for j in range(i+1,n):
            basis[ctr,i,j]=sq2i
            basis[ctr,j,i]=sq2i
            ctr+=1
    for i in range(n-1):
        for j in range(i+1,n):
            basis[ctr,i,j]=1j*sq2i
            basis[ctr,j,i]=-1j*sq2i
            ctr+=1
    return basis

# =============================================================================
# def restricted_hmat_basis(da,db,L):
#     n = da*db
#     L = [da*el[1] +el[0] for el in L]
#     basis =  np.zeros((n**2,n,n),dtype=complex)
#     ctr=0
#     for i in range(n):
#         if i not in L:
#             basis[ctr,i,i]=1
#             ctr+=1
#     for i in range(n-1):
#         for j in range(i+1,n):
#             if (i not in L) and (j not in L):
#                 basis[ctr,i,j]=sq2i
#                 basis[ctr,j,i]=sq2i
#                 ctr+=1
#     for i in range(n-1):
#         for j in range(i+1,n):
#             if (i not in L) and (j not in L):
#                 basis[ctr,i,j]=1j*sq2i
#                 basis[ctr,j,i]=-1j*sq2i
#                 ctr+=1
#     return basis
# 
# =============================================================================
def restricted_hmat_basis(da,db,L):
    n = da*db
    #L = [da*el[1] +el[0] for el in L]
    #basis =  np.zeros((n**2,n,n),dtype=complex)
    basis =  np.zeros((n**2,da,db,da,db),dtype=complex)
    ctr=0
    for i in range(da):
        for j in range(db):
            if [i,j] not in L:
                basis[ctr,i,j,i,j]=1
                ctr+=1
    pairings = []
    for i in range(da):
        for j in range(db):
            pairings.append([i,j])
    for i in range(n-1):
        for j in range(i+1,n):
            if (pairings[i] not in L) and (pairings[j] not in L) and ([pairings[i][0],pairings[j][1]] not in L) and ([pairings[j][0],pairings[i][1]] not in L):
                basis[ctr,*pairings[i],*pairings[j]]=sq2i
                basis[ctr,*pairings[j],*pairings[i]]=sq2i
                #basis[ctr,j,i]=sq2i
                ctr+=1
    for i in range(n-1):
        for j in range(i+1,n):
            if (pairings[i] not in L) and (pairings[j] not in L) and ([pairings[i][0],pairings[j][1]] not in L) and ([pairings[j][0],pairings[i][1]] not in L):
                basis[ctr,*pairings[i],*pairings[j]]=1j*sq2i
                basis[ctr,*pairings[j],*pairings[i]]=-1j*sq2i
                #basis[ctr,j,i]=sq2i
                ctr+=1
    return basis.reshape(n**2,n,n)[:ctr]



def special_restricted_hmat_basis(da,db,L):
    L+=[[0,0],[1,1],[2,2]]
    n = da*db
    #L = [da*el[1] +el[0] for el in L]
    #basis =  np.zeros((n**2,n,n),dtype=complex)
    basis =  np.zeros((n**2,da,db,da,db),dtype=complex)
    ctr=1
    psi = np.zeros((da,db),complex)
    psi[0,0]=1
    psi[1,1]=1
    psi[2,2]=1
    #psi = psi.reshape(da*db)
    basis[0] = psi[:,:,np.newaxis,np.newaxis]*psi[np.newaxis,np.newaxis,:,:]/3
    for i in range(da):
        for j in range(db):
            if [i,j] not in L:
                basis[ctr,i,j,i,j]=1
                ctr+=1
    pairings = []
    for i in range(da):
        for j in range(db):
            pairings.append([i,j])
    for i in range(n-1):
        for j in range(i+1,n):
            if (pairings[i] not in L) and (pairings[j] not in L):
                basis[ctr,*pairings[i],*pairings[j]]=sq2i
                basis[ctr,*pairings[j],*pairings[i]]=sq2i
                #basis[ctr,j,i]=sq2i
                ctr+=1
    for i in range(n-1):
        for j in range(i+1,n):
            if (pairings[i] not in L) and (pairings[j] not in L):
                basis[ctr,*pairings[i],*pairings[j]]=1j*sq2i
                basis[ctr,*pairings[j],*pairings[i]]=-1j*sq2i
                #basis[ctr,j,i]=sq2i
                ctr+=1
    return basis.reshape(n**2,n,n)[:ctr]



def extension_basis(da,db):
    basis =  np.zeros((da**2+2*(da**2)*db,da,db+1,da,db+1),dtype=complex)
    ebasis = np.zeros((da**2,da,da),dtype=complex)
    for i in range(da):
        basis[i,i,db,i,db]=1
        ebasis[i,i,i]=1
    ctr=da
    for i in range(da-1):
        for j in range(i+1,da):
            basis[ctr,i,db,j,db]=sq2i
            basis[ctr,j,db,i,db]=sq2i
            ebasis[ctr,i,j]=sq2i
            ebasis[ctr,j,i]=sq2i
            ctr+=1
    for i in range(da-1):
        for j in range(i+1,da):
            basis[ctr,i,db,j,db]=1j*sq2i
            basis[ctr,j,db,i,db]=-1j*sq2i
            ebasis[ctr,i,j]=1j*sq2i
            ebasis[ctr,j,i]=-1j*sq2i
            ctr+=1
    for i in range(da):
        for j in range(da):
            for k in range(db):
                basis[ctr,i,db,j,k]=sq2i
                basis[ctr,j,k,i,db]=sq2i
                ctr+=1
    for i in range(da):
        for j in range(da):
            for k in range(db):
                basis[ctr,i,db,j,k]=1j*sq2i
                basis[ctr,j,k,i,db]=-1j*sq2i
                ctr+=1
    return basis,ebasis


def extension_basis_from_state(da,db):
    basis =  np.zeros((da**2+2*(da**2)*db,da,db+1,da,db+1),dtype=complex)
    ebasis = np.zeros((da**2,da,da),dtype=complex)
    for i in range(da):
        basis[i,i,db,i,db]=1
        ebasis[i,i,i]=1
    ctr=da
    for i in range(da-1):
        for j in range(i+1,da):
            basis[ctr,i,db,j,db]=sq2i
            basis[ctr,j,db,i,db]=sq2i
            ebasis[ctr,i,j]=sq2i
            ebasis[ctr,j,i]=sq2i
            ctr+=1
    for i in range(da-1):
        for j in range(i+1,da):
            basis[ctr,i,db,j,db]=1j*sq2i
            basis[ctr,j,db,i,db]=-1j*sq2i
            ebasis[ctr,i,j]=1j*sq2i
            ebasis[ctr,j,i]=-1j*sq2i
            ctr+=1
    for i in range(da):
        for j in range(da):
            for k in range(db):
                basis[ctr,i,db,j,k]=sq2i
                basis[ctr,j,k,i,db]=sq2i
                ctr+=1
    for i in range(da):
        for j in range(da):
            for k in range(db):
                basis[ctr,i,db,j,k]=1j*sq2i
                basis[ctr,j,k,i,db]=-1j*sq2i
                ctr+=1
    return basis,ebasis


# actually, their algorithm should work well with L1 norm regularization terms!

def random_unit_centered(n,eps=0.1):
    ret = eps*rd.normal(size=n**2)
    ret[:n]+=1
    return ret

def random_extension_unit_centered(da,db,eps=0.1):
    ret = eps*rd.normal(size=da**2+2*(da**2)*db)
    ret[:da]+=1
    return ret

da,db = 3,3
n=da*db#2
basis = hmat_basis(n)
ptbasis = basis.reshape(n**2,da,db,da,db).swapaxes(2,4).reshape(n**2,n,n)

def compute_eigenvec_jacobian(x,k):
    evals, evecs = la.eigh(np.einsum("ijk,i->jk",basis,x))
    evecs = evecs[:,-k:]
    M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
    return M

def compute_jacobian_system(x,s,t):
    rho = np.einsum("ijk,i->jk",basis,x)
    evals, evecs = la.eigh(rho)
    evecs = evecs[:,:s]
    M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
    # now rho PT, but we like to save memory
    rho = rho.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
    evalsPT, evecs = la.eigh(rho)
    evecs = evecs[:,:t]                                               
    N = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
    return np.vstack((M,N)), np.concatenate((evals[:s],evalsPT[:t]))

def create_ext_sparse(da,db,rk,rkpt,iters=20,warmup=100,rp=1e-10):
    from scipy.sparse.linalg import cg
    n=da*db
    s = n - rk
    t = n - rkpt
    basis = hmat_basis(n)
    ptbasis = basis.reshape(n**2,da,db,da,db).swapaxes(2,4).reshape(n**2,n,n)
    def compute_jacobian_system(x,s,t):
        rho = np.einsum("ijk,i->jk",basis,x)
        evals, evecs = la.eigh(rho)
        evecs = evecs[:,:s]
        M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho = rho.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT, evecs = la.eigh(rho)
        evecs = evecs[:,:t]                                               
        N = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        return np.vstack((M,N)), np.concatenate((evals[:s],evalsPT[:t]))
    x = random_unit_centered(n).astype(complex)
    ridge = rp*np.eye(n**2,dtype=complex)
    for i in range(warmup):
        A,b = compute_jacobian_system(x, s, t)
        #print(A.shape)
        #print(b.shape)
        x+=la.solve(A.T@A+ridge,-A.T@b)#cg(A.T@A,-A.T@b)[0]
    for i in range(iters):
        A,b = compute_jacobian_system(x, s, t)
        #print(A.shape)
        #print(b.shape)
        x+=cg(A.T@A,-A.T@b)[0]#la.solve(A.T@A+ridge,-A.T@b)
    eps = 0.01
    for i in range(100):
        y = np.sign(x)
        y[:n] = -2
        A,b = compute_jacobian_system(x, s, t)
        u,sin,v = la.svd(A)
        print(A.shape)
        print(v.shape)
        y_proj = np.conj(v[A.shape[0]:,:]).T@(v[A.shape[0]:,:]@y)
        x[n:]-=eps*y_proj[n:]
        for i in range(20):
            A,b = compute_jacobian_system(x, s, t)
            #print(A.shape)
            #print(b.shape)
            x+=cg(A.T@A,-A.T@b)[0]
        x/=np.sum(x[:n])
    for i in range(1000):
        A,b = compute_jacobian_system(x, s, t)
        #print(A.shape)
        #print(b.shape)
        x+=cg(A.T@A,-A.T@b)[0]
    return np.einsum("ijk,i",basis,x)


def create_ext(da,db,rk,rkpt,flag=True,iters=20,warmup=100,desired_prec=1e-13,rp=1e-10,flat = False):
    from scipy.sparse.linalg import cg
    n=da*db
    s = n - rk
    t = n - rkpt
    basis = hmat_basis(n)#la.pinv()
    ptbasis = basis.reshape(n**2,da,db,da,db).swapaxes(2,4).reshape(n**2,n,n)
    def compute_jacobian_system(x,s,t):
        rho = np.einsum("ijk,i->jk",basis,x)
        evals, evecs = la.eigh(rho)
        evecs = evecs[:,:s]
        M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho = rho.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT, evecs = la.eigh(rho)
        evecs = evecs[:,:t]                                               
        N = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        return np.vstack((M,N)), np.concatenate((evals[:s],evalsPT[:t]))
    x = random_unit_centered(n,eps=2).astype(complex)
    ridge = rp*np.eye(n**2,dtype=complex)
    converge_flag = False
    for i in range(warmup):
        A,b = compute_jacobian_system(x, s, t)
        if np.all(np.abs(b)<desired_prec):
            print("in warmup")
            #print(b)
            print(i)
            iters=0
            converge_flag=True
            break
        else:
            x+=la.solve(A.T@A+ridge,-A.T@b)#cg(A.T@A,-A.T@b)[0]
    for i in range(iters):
        A,b = compute_jacobian_system(x, s, t)
        if np.all(np.abs(b)<desired_prec):
            #iters=0
            print(i)
            converge_flag=True
            break
        else:
            x+=cg(A.T@A,-A.T@b)[0]#la.solve(A.T@A+ridge,-A.T@b)
    if flat:
        ret= np.einsum("ijk,i",basis,x)
    else:
        ret= np.einsum("ijk,i",basis,x).reshape(da,db,da,db)
    if flag:
        return ret,converge_flag
    else:
        return ret


def create_ext_multi(da,db,rk,rkpt,rkg,rkgpt,iters=20,warmup=100,desired_prec=1e-13,rp=1e-10,flat = False):
    from scipy.sparse.linalg import cg
    n=da*db
    s = n - rk
    t = n - rkpt
    p = n - rkg
    q = n - rkgpt
    basis = hmat_basis(n)#la.pinv()
    ptbasis = basis.reshape(n**2,da,db,da,db).swapaxes(2,4).reshape(n**2,n,n)
    def compute_jacobian_system(x,s,t):
        rho = np.einsum("ijk,i->jk",basis,x)
        rho = rho.copy()
        rho = rho.reshape(3,4,3,4)
        rho1 = rho.copy()
        rho1[0,...]=0
        rho1[:,:,0,:]=0
        rho1=rho1.reshape(12,12)
        rho2 = rho.copy()
        rho2[1,...]=0
        rho2[:,:,1,:]=0
        rho2=rho2.reshape(12,12)
        rho3 = rho.copy()
        rho3[2,...]=0
        rho3[:,:,2,:]=0
        rho3=rho3.reshape(12,12)
        rho=rho.reshape(12,12)
        evals, evecs = la.eigh(rho)
        evecs = evecs[:,:p]
        M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho = rho.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT, evecs = la.eigh(rho)
        evecs = evecs[:,:q]                                               
        N = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        evals1, evecs = la.eigh(rho1)
        evecs = evecs[:,:s]
        M1 = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho1 = rho1.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT1, evecs = la.eigh(rho1)
        evecs = evecs[:,:t]                                               
        N1 = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        evals2, evecs = la.eigh(rho2)
        evecs = evecs[:,:s]
        M2 = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho2 = rho2.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT2, evecs = la.eigh(rho2)
        evecs = evecs[:,:t]                                               
        N2 = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        evals3, evecs = la.eigh(rho3)
        evecs = evecs[:,:s]
        M3 = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho3 = rho1.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT3, evecs = la.eigh(rho3)
        evecs = evecs[:,:t]                                               
        N3 = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        A,b = np.vstack((M,N,M1,N1,M2,N2,M3,N3)), np.concatenate((evals[:p],evalsPT[:q],evals1[:s],evalsPT1[:t],evals2[:s],evalsPT2[:t],evals3[:s],evalsPT3[:t]))
        A = A[b!=0,:]
        b = b[b!=0]
        return A,b
    x = random_unit_centered(n,eps=1e-2).astype(complex)
    ridge = rp*np.eye(n**2,dtype=complex)
    for i in range(warmup):
        A,b = compute_jacobian_system(x, s, t)
        if np.all(np.abs(b)<desired_prec):
            print("in warmup")
            #print(b)
            print(i)
            iters=0
            break
        else:
            x+=la.solve(A.T@A+ridge,-A.T@b)#cg(A.T@A,-A.T@b)[0]
    for i in range(iters):
        A,b = compute_jacobian_system(x, s, t)
        print(b)
        if np.all(np.abs(b)<desired_prec):
            #iters=0
            print(i)
            break
        else:
            x+=cg(A.T@A,-A.T@b)[0]#la.solve(A.T@A+ridge,-A.T@b)
    if flat:
        return np.einsum("ijk,i",basis,x)
    else:
        return np.einsum("ijk,i",basis,x).reshape(da,db,da,db)



def create_ext_ps(da,db,rk,rkpt,L,iters=20,warmup=100,desired_prec=1e-13,rp=1e-10,flat = False):
    from scipy.sparse.linalg import cg
    n=da*db
    s = n - rk
    t = n - rkpt
    basis = restricted_hmat_basis(da, db, L)#hmat_basis(n)#la.pinv()
    print(basis.shape)
    ptbasis = basis.reshape(basis.shape[0],da,db,da,db).swapaxes(2,4).reshape(basis.shape[0],n,n)
    L = [da*el[1] +el[0] for el in L]
    def compute_jacobian_system(x,s,t):
        rho = np.einsum("ijk,i->jk",basis,x)
        evals, evecs = la.eigh(rho)
        evecs = evecs[:,:s]
        M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho = rho.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT, evecs = la.eigh(rho)
        evecs = evecs[:,:t]                                               
        N = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        #O = nr([basis[:,el,el] for el in L])#.swapaxes(0,1)
        #o = nr([rho[el,el] for el in L])
        #print(M.shape,O.shape)
        return np.vstack((M,N)), np.concatenate((evals[:s],evalsPT[:t]))
    x = random_unit_centered(n,eps=0.01).astype(complex)
    x = 0.1*rd.normal(size=basis.shape[0]).astype(complex)
    x[:(n-len(L))]+=1
    ridge = rp*np.eye(basis.shape[0],dtype=complex)
    for i in range(warmup):
        A,b = compute_jacobian_system(x, s, t)
        if np.all(np.abs(b)<desired_prec):
            print("in warmup")
            #print(b)
            print(i)
            iters=0
            break
        else:
            x+=la.solve(A.T@A+ridge,-A.T@b)#cg(A.T@A,-A.T@b)[0]
    for i in range(iters):
        A,b = compute_jacobian_system(x, s, t)
        if np.all(np.abs(b)<desired_prec):
            #iters=0
            print(i)
            break
        else:
            x+=cg(A.T@A,-A.T@b)[0]#la.solve(A.T@A+ridge,-A.T@b)
    if flat:
        return np.einsum("ijk,i",basis,x)
    else:
        return np.einsum("ijk,i",basis,x).reshape(da,db,da,db)
    
    
def create_ext_special_ps(da,db,rk,rkpt,L,iters=20,warmup=100,desired_prec=1e-13,rp=1e-10,flat = False):
    from scipy.sparse.linalg import cg
    n=da*db
    s = n - rk
    t = n - rkpt
    basis = special_restricted_hmat_basis(da, db, L)#hmat_basis(n)#la.pinv()
    print(basis.shape)
    ptbasis = basis.reshape(basis.shape[0],da,db,da,db).swapaxes(2,4).reshape(basis.shape[0],n,n)
    L = [da*el[1] +el[0] for el in L]
    def compute_jacobian_system(x,s,t):
        rho = np.einsum("ijk,i->jk",basis,x)
        evals, evecs = la.eigh(rho)
        evecs = evecs[:,:s]
        M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho = rho.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT, evecs = la.eigh(rho)
        evecs = evecs[:,:t]                                               
        N = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        #O = nr([basis[:,el,el] for el in L])#.swapaxes(0,1)
        #o = nr([rho[el,el] for el in L])
        #print(M.shape,O.shape)
        return np.vstack((M,N)), np.concatenate((evals[:s],evalsPT[:t]))
    x = random_unit_centered(n,eps=0.01).astype(complex)
    x = 0.1*rd.normal(size=basis.shape[0]).astype(complex)
    x[:(n-len(L))]+=1
    ridge = rp*np.eye(basis.shape[0],dtype=complex)
    for i in range(warmup):
        A,b = compute_jacobian_system(x, s, t)
        if np.all(np.abs(b)<desired_prec):
            print("in warmup")
            #print(b)
            print(i)
            iters=0
            break
        else:
            x+=la.solve(A.T@A+ridge,-A.T@b)#cg(A.T@A,-A.T@b)[0]
    for i in range(iters):
        A,b = compute_jacobian_system(x, s, t)
        if np.all(np.abs(b)<desired_prec):
            #iters=0
            print(i)
            break
        else:
            x+=cg(A.T@A,-A.T@b)[0]#la.solve(A.T@A+ridge,-A.T@b)
    if flat:
        return np.einsum("ijk,i",basis,x)
    else:
        return np.einsum("ijk,i",basis,x).reshape(da,db,da,db)


def flatten(rho):
    return rho.reshape(2*[rho.shape[0]*rho.shape[1]])

from cgsplot import *

def create_extext(rho,delta,delta_pt,rk_e,iters=20,warmup=100,desired_prec=1e-13,rp=1e-10,flat = False):
    from scipy.sparse.linalg import cg
    thresh =1e-9
    da,db = rho.shape[:2]
    n=da*db+da
    rk   = np.sum(la.eigvalsh(flatten(rho))>thresh)
    rkpt = np.sum(la.eigvalsh(flatten(rho.swapaxes(1,3)))>thresh)
    s = n - rk-delta
    t = n - rkpt-delta_pt
    print(rk,rkpt)
    print(s,t)
    #return
    basis,ebasis = extension_basis(da, db)#hmat_basis(n)#la.pinv()
    ptbasis = basis.swapaxes(2,4)
    rho_trivial = np.zeros((da,db+1,da,db+1),dtype=complex)
    rho_trivial[:da,:,:,:][:,:db,:,:][:,:,:da][:,:,:,:db]+=rho
    def compute_jacobian_system(x,s,t,rk_e):
        #print(x.shape,basis.shape)
        rhon = (rho_trivial+np.einsum("ijklm,i->jklm",basis,x)).reshape(da*db+da,da*db+da)
        #cgsplot(rhon)
        evals, evecs = la.eigh(rhon)
        evecs = evecs[:,:s].reshape(da,db+1,s)
        M = np.einsum("ijklm,jko,lmo->oi",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rhon = rhon.reshape(da,db+1,da,db+1).swapaxes(1,3).reshape(n,n)
        evalsPT, evecs = la.eigh(rhon)
        evecs = evecs[:,:t].reshape(da,db+1,t)                                               
        N = np.einsum("ijklm,jko,lmo->oi",ptbasis,np.conj(evecs),(evecs))
        rhon = np.einsum("ijklm,i->jklm",basis[:da**2],x[:da**2]).reshape(da*db+da,da*db+da)
        evalse, evecs = la.eigh(rhon)
        evalse = evalse[da*db:da*db+da-rk_e]
        evecs = evecs[:,da*db:da*db+da-rk_e].reshape(da,db+1,da-rk_e)
        #evecs = evecs[:,:s]
        O = np.einsum("ijklm,jko,lmo->oi",basis,np.conj(evecs),(evecs))
        #print(M.shape,N.shape,O.shape)
        return np.vstack((M,N,O)), np.concatenate((evals[:s],evalsPT[:t],evalse))
    x = -5*random_extension_unit_centered(da,db,eps=0.001).astype(complex)
    ridge = rp*np.eye(basis.shape[0],dtype=complex)
    #print(ridge.shape)
    liniters=0
    for i in range(liniters):
        A,b = compute_jacobian_system(x, s, t,rk_e)
        #print(A.shape,b.shape)
        print(b)
        #print(A.shape,b.shape)
        if np.all(np.abs(b)<desired_prec):
            print("in warmup")
            #print(b)
            print(i)
            iters=0
            break
        else:
            x+=-0.1*A.T@b#cg(A.T@A,-A.T@b)[0]
            #x/=np.sum(x[:da])
    for i in range(warmup):
        A,b = compute_jacobian_system(x, s, t,rk_e)
        #print(A.shape,b.shape)
        print(b)
        #print(A.shape,b.shape)
        if np.all(np.abs(b)<desired_prec):
            print("in warmup")
            #print(b)
            print(i)
            iters=0
            break
        else:
            x+=la.solve(A.T@A+ridge,-A.T@b)#cg(A.T@A,-A.T@b)[0]
            #x/=np.sum(x[:da])
    for i in range(iters):
        A,b = compute_jacobian_system(x, s, t,rk_e)
        if np.all(np.abs(b)<desired_prec):
            #iters=0
            print(i)
            break
        else:
            x+=cg(A.T@A,-A.T@b)[0]#la.solve(A.T@A+ridge,-A.T@b)
            #x-=la.pinv(A)@b
            #x/=np.sum(x[:da])
    res = np.einsum("ijklm,i",basis,x)#.reshape(da*db+da,da*db+da)
    #import cgsplot
    #cgsplot(res)
    #res[:da,:,:,:][:,:db,:,:][:,:,:da,:][:,:,:,:db] 
    res+= rho_trivial
    
    return res
    if flat:
        return 
    else:
        return np.einsum("ijklm,i",basis,x)   

from QS2 import *
#rho = create_ext(4, 2, 5, 5,iters=500,warmup=500)
#state = QS2(create_extext(rho,0,0,3,rp=1e-10,iters=0,warmup=5))

def create_sparse_ext(da,db,delta,re,delta_pt,re_pt,iters=20,warmup=100,rp=1e-10,flat = False):
    from scipy.sparse.linalg import cg
    n=da*db
    s = n - rk
    t = n - rkpt
    basis = hmat_basis(n)#la.pinv()
    ptbasis = basis.reshape(n**2,da,db,da,db).swapaxes(2,4).reshape(n**2,n,n)
    def compute_jacobian_system(x,s,t):
        rho = np.einsum("ijk,i->jk",basis,x)
        evals, evecs = la.eigh(rho)
        evecs = evecs[:,:s]
        M = np.einsum("ijk,jl,kl->li",basis,np.conj(evecs),(evecs))
        # now rho PT, but we like to save memory
        rho = rho.reshape(da,db,da,db).swapaxes(1,3).reshape(n,n)
        evalsPT, evecs = la.eigh(rho)
        evecs = evecs[:,:t]                                               
        N = np.einsum("ijk,jl,kl->li",ptbasis,np.conj(evecs),(evecs))
        return np.vstack((M,N)), np.concatenate((evals[:s],evalsPT[:t]))
    x = random_unit_centered(n).astype(complex)
    ridge = rp*np.eye(n**2,dtype=complex)
    for i in range(warmup):
        A,b = compute_jacobian_system(x, s, t)
        #print(A.shape)
        #print(b.shape)
        x+=la.solve(A.T@A+ridge,-A.T@b)#cg(A.T@A,-A.T@b)[0]
    for i in range(iters):
        A,b = compute_jacobian_system(x, s, t)
        #print(A.shape)
        #print(b.shape)
        x+=cg(A.T@A,-A.T@b)[0]#la.solve(A.T@A+ridge,-A.T@b)
    if flat:
        return np.einsum("ijk,i",basis,x)
    else:
        return np.einsum("ijk,i",basis,x).reshape(da,db,da,db)

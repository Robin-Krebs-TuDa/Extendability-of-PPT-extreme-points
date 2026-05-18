#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 12:28:59 2024

@author: rkq
"""

import numpy as np
import numpy.random as rd
def H(x):
    return np.conj(x).T

def random_herm(da,db,N):
    M = rd.normal(size=(N,da*db,da*db))+1j*rd.normal(size=(N,da*db,da*db))
    M+=np.conj(M.swapaxes(1,2))
    return M.reshape(N,da,db,da,db)

def random_herm(da,db,N):
    M = rd.normal(size=(N,da*db,da*db))+1j*rd.normal(size=(N,da*db,da*db))
    M+=np.conj(M.swapaxes(1,2))
    return M.reshape(N,da,db,da,db)


def random_hmat(D,N):
    M = rd.normal(size=(N,D,D))+1j*rd.normal(size=(N,D,D))
    M+=np.conj(M.swapaxes(1,2))
    return M


def random_sparse_herm(da,db,N,nnz=0.2):
    M = rd.normal(size=(N,da*db,da*db))+1j*rd.normal(size=(N,da*db,da*db))
    mask = rd.rand(*M.shape)
    for i in range(M.shape[1]-1):
        for j in range(M.shape[2]):
            mask[:,i,j] = mask[:,j,i]
    #mask+=mask.swapaxes(1,2)
    mask#/=2
    M+=np.conj(M.swapaxes(1,2))
    M*=(mask<nnz)
    return M.reshape(N,da,db,da,db)

def random_psd(da,db,rk=0):
    if rk == 0:
        rk=da*db
    M = rd.normal(size=(da*db,rk))+1j*rd.normal(size=(da*db,rk))
    R = M@H(M)
    R+=np.conj(R.swapaxes(0,1))
    return R.reshape(da,db,da,db)
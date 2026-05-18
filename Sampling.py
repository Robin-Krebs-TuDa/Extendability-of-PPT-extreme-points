#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import numpy as np

from QS2 import *
from NewExtremePoints import *

biranks = [[[5,5],[5,6],[6,5]],
           [[4,4],[5,5],[5,6],[5,7],[6,6]],
           [[5,5],[6,6],[6,7],[6,8],[6,9],[6,10],[7,7],[7,8],[7,9],[8,8],[8,9]],
           [[6,6],[7,7],[7,8],[7,9],[7,10],[7,11],[7,12],[7,13],[7,14],[8,8],[8,9],[8,10],[8,11],[8,12],[8,13],
            [9,9],[9,10],[9,11],[9,12],[9,13],[10,10],[10,11],[10,12],[11,11]]
           ]

dimensions = [[2,4],[3,3],[3,4],[4,4]]

n_samples=100
data=[]
for brl,D_ in zip(biranks,dimensions):
    da,db = D_
    for (m,n) in brl:
        data_=[]
        print(da,db,m,n)
        for i in range(n_samples):
            flag =False
            while not flag:
                rho,flag = create_ext(da,db,m,n,iters=5000,warmup=5000)
                rho = QS2(rho)
                if rho.is_ppt_extremal()==False:
                    flag = False
            dim = rho.dim_of_extension(party=1)
            data_.append((da,db,m,n,dim,m+n-da*db))
            #print(dim)
        data.append(data_)
        
np.save("data.npy",data)

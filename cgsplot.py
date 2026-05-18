#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  7 14:38:13 2024

@author: rkq
"""
import numpy as np
nr = np.array
import numpy.linalg as la

def cmatplot(O):
    import matplotlib.pyplot as plt
    from matplotlib.colors import hsv_to_rgb
    h2r = hsv_to_rgb
    fig,(ax1,ax2)=plt.subplots(1,2)
    M = np.zeros((O.shape[0],O.shape[1],4))
    norm = np.max(np.abs(O))
    for i in range(O.shape[0]):
        for j in range(O.shape[1]):
            val=O[i,j]
            angle = np.angle(val)/(2*np.pi)
            #print(angle)
            if angle<0:
                angle=1+angle
            rad = np.abs(val)/norm
            M[i,j,:3] = h2r([angle,1,1])
            M[i,j,3] = rad
            ax2.scatter(val.real,val.imag,alpha=rad, c=h2r([angle,1,1]),edgecolor="black")
            ax2.scatter(val.real,val.imag,alpha=rad, facecolor="none",edgecolor="black")
    ax1.imshow(M)
    
def cgsplot(O,legend =False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import hsv_to_rgb
    h2r = hsv_to_rgb
    m,n = O.shape[:2]
    #print(m,n)
    coordsx=[]
    coordsy=[]
    intens = []
    norm = np.max(np.abs(O))
    fig,(ax1,ax2)=plt.subplots(1,2)
    for i in range(m):
        for j in range(n):
            coordsx.append( i )
            coordsy.append( j )
            intens.append(O[i,j,i,j]/norm)
    intens = nr(intens)
    intens = intens/np.max(intens)
    coordsx=nr(coordsx)
    coordsy=nr(coordsy)
    ax1.scatter(coordsx[intens>=0],coordsy[intens>=0],alpha=np.abs(intens[intens>=0]),c="black")
    #if np.sum(intens<0)>0:
        #print(len(intens<0))
        #ax1.scatter(coordsx[intens<0],coordsy[intens<0],alpha=np.abs(intens[intens<0])/norm,c="b")
    for i in range(m):
        for j in range(n):
            for k in range(m):
                for l in range(n):
                    val=O[i,j,k,l]
                    angle = np.angle(val)/(2*np.pi)
                    if angle<0:
                        angle=1+angle
                    rad = np.abs(val)/norm
                    if n*i+j<n*k+l:
                        ax1.plot((i,k),(j,l),alpha=rad, c=h2r([angle,1,1]))
                    ax2.scatter(val.real,val.imag,alpha=rad, c=h2r([angle,1,1]))
    ax1.set_aspect("equal",adjustable="box")
    ax2.set_aspect("equal",adjustable="box")
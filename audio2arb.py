# -*- coding: utf-8 -*-
"""
Created on Sun Aug 24 19:24:32 2025

@author: skish
"""

import librosa
import scipy as sp
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
import pandas as pd

file = "C:/Users/skish/Downloads/Echo_Pulse.mp3"
y,sr = librosa.load(file,mono=True,offset=0.025,duration=1.020)   # duration=end,offset=start
time = np.arange(len(y))/sr

f,t,Zxx = stft(y,fs=sr,return_onesided=True)

fig,(ax1,ax2) = plt.subplots(nrows=2,ncols=1,sharex=True)
ax1.plot(time,y)
ax1.tick_params(axis='x', which='both', labelbottom=True)
img2 = ax2.imshow(np.abs(Zxx),aspect='auto',origin='lower',extent=(t[0],t[-1],f[0],f[-1]))
fig.colorbar(img2)
fig.tight_layout()

y_max = np.max(np.absolute(y))
y = y/y_max
y = np.round(y*32767)

y_pd = pd.DataFrame(y)
y_pd.to_csv('file1.csv',index=False)
print("The length of y is ",len(y))

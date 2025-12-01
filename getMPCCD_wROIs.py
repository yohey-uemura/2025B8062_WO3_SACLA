#! /usr/bin/env /home/uemura/Apps/anaconda3_2021Aprl/bin/python3
detName = 'MPCCD-1B1-M03-004'
BL = 3
xshutter = 1
# pythondir = '/home/uemura/Apps/anaconda3_2021Aprl/bin'
# confdir = '/home/uemura/python/jupyter_notebook/2022June_2022A8069/syncDAQ/Event_Conf'
"""
You have to modify the following line
"""
_outdir = '/work/degroot/tmp/analysis_03June22'

############### The following part should be changed for each beamtime ###############

darkimage = '/work/uemura/tmp/analysis/Practice/dark_run739075.tif'
X0, width = 470, 300
# deltas = [-10,0,6,7,17,21]
# ROIs=[[72,80,X0+deltas[0],X0+deltas[0]+width],[95,110,X0+deltas[1],X0+deltas[1]+width],
#      [125,145,X0+deltas[2],X0+deltas[2]+width],[160,175,X0+deltas[3],X0+deltas[3]+width],
#       [205,225,X0+deltas[4],X0+deltas[4]+width],[235,255,X0+deltas[5],X0+deltas[5]+width]]

ROIs = [[105,125,442,792],
        [135,155,450,800],
        [170,190,455,805],
        [205,225,450,800],
        [245,265,450,800],
        [280,300,445,795]]

lowcut = 65

###########################################################################################

from math import sqrt
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import sys, h5py, os, re, tqdm, io, glob, csv, argparse, yaml, time
from yaml.loader import SafeLoader
import numexpr as nexpr
from operator import itemgetter
from itertools import zip_longest
import ipywidgets as widgets

if 'xhpcfep' in os.uname().nodename:
    sys.exit('You cannot use this script from a node of "xhpcfep"s.\nLog in "hpc"-nodes using "qsub -I -X"')
import yaml
import time
import re
import subprocess as sub
import dbpy, stpy
import tifffile as tif


import argparse

parser = argparse.ArgumentParser(description='Valiables')
parser.add_argument('--run', type=int,
                    help='Runnumber')
parser.add_argument('--nth', type=int,
                    help='split number')
parser.add_argument('--tags', type=str,
                    help='tagnumbers')
parser.add_argument('--outdir', type=str,)

def getMPCCD_roi(runnumber,_tagnumbers, nth,outdir,tagskip=1):
    s = stpy.StorageReader(detName,BL,tuple([runnumber]))
    buffer = stpy.StorageBuffer(s)
    print("######start runnumber: "+str(runnumber)+","+"split: {:d}".format(nth)+"#####")
    print (f"{outdir}")
    START = time.time()
    data_mpccd = []
    mpccd_imgs = []
    dark = tif.imread(darkimage)
    for i in range(len(_tagnumbers)):
        prjdata = []
        stime = time.time()
        s.collect(buffer,_tagnumbers[i])
        mpccd_data = buffer.read_det_data(0)
        mpccd_data -= dark
        mpccd_data = mpccd_data*(mpccd_data>lowcut)
        for i, roi in enumerate(ROIs):
            prjdata.append(mpccd_data[roi[2]:roi[3],roi[0]:roi[1]].sum(axis=1))
        prjdata = np.array(prjdata)
        data_mpccd.append(prjdata.sum(axis=0))
        mpccd_imgs.append(mpccd_data)
    if os.path.isfile(outdir+'/'+'run_{:d}_mpccd_{:03d}_prj.h5'.format(runnumber,nth)):
        os.remove(outdir+'/'+'run_{:d}_mpccd_{:03d}_prj.h5'.format(runnumber,nth))
    h5f = h5py.File(outdir+'/'+'run_{:d}_mpccd_{:03d}_prj.h5'.format(runnumber,nth),'w')
    h5f.create_group('run_{:d}'.format(runnumber))
    h5f.create_dataset('run_{:d}/xes'.format(runnumber),data=np.array(data_mpccd))
    h5f.create_dataset('run_{:d}/mpccd_img'.format(runnumber), data=np.array(mpccd_imgs))
    h5f.create_dataset('run_{:d}/tags'.format(runnumber),data=_tagnumbers)
    h5f.flush()
    h5f.close()
    print("######end runnumber: "+str(runnumber)+","+"split: {:d}".format(nth)+" ({:.1f} s)#####".format(time.time()-START))

if __name__=='__main__':
    args = parser.parse_args()
    tagnumbers = np.array(eval(args.tags)).astype(int)
    getMPCCD_roi(args.run,tagnumbers,args.nth,args.outdir)
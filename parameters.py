# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 12:18:27 2020

@author: WantaoJia
"""
import numpy as np
import tensorflow as tf
import utils


system_par={
    #坐标信息
    "Dim": 30,
    "M":2000,#sample number
    
    "T": 1.0,
    "N": 100,

    "lambda":0.0,
    
    "xi_A_fun_mat":None,
    "xi_B_fun_mat":None,
    }

ml_parameter={
    "epochs":10000,
    "learning_rate":0.001,
    "log_interval":100,
    # "weight_f":1.0,

    }

q_Net = {
    "NumOflayer":4,
    "NumOfNeuronEachLayer":[32,32,32,1],
    "ActivateFunOfEachLayer":['tanh','tanh','tanh','None'],
    }

u_Net = {
    "NumOflayer":4,
    "NumOfNeuronEachLayer":[32,32,32,system_par["Dim"]],
    "ActivateFunOfEachLayer":['tanh','tanh','tanh','None'],
    }

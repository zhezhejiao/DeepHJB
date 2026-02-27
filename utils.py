# -*- coding: utf-8 -*-
"""
Created on Fri Sep  6 16:08:42 2024

@author: lenovo
"""
import tensorflow as tf


def Constant_initial(x_initial_val,M): #x_initial_val是初始向量

    X_initial = x_initial_val[None,:]

    X0 = tf.tile(X_initial, (M, 1))
    return X0


def Gaussian_intial(miu,sigma,M):
    dim = miu.shape[0]
    intial_mat = tf.random.normal([M,dim])
    
    X0 = intial_mat * sigma + miu
    
    return X0

def Uniform_initial(lb,ub,M):
    dim = lb.shape[0]
    intial_mat = tf.random.uniform([M,dim])
    
    X0 = intial_mat * (ub-lb) + lb
    
    return X0    
        
def Xi_mat_fun(dim,v):
    xi_mat = tf.random.normal([dim,dim])*v
    return xi_mat

@tf.function   
def train_step(t, DW_1, DW_2,X0,model,optimizer):
    with tf.GradientTape() as tape:
        loss,loss_1,loss_2,loss_3, X_list,V_list,u_list = model(t, DW_1, DW_2,X0)
    trainable_vars = model.trainable_variables
    grads=tape.gradient(loss,trainable_vars)
    optimizer.apply_gradients(grads_and_vars=zip(grads,trainable_vars))
    return loss,loss_1,loss_2,loss_3, X_list,V_list,u_list


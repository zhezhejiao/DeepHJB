# -*- coding: utf-8 -*-
"""
Created on Sun Sep 27 15:24:24 2020

@author: WantaoJia
"""
import numpy as np
import tensorflow as tf
from NN import FCNN

import time

class HJB_PINN(tf.keras.Model): 
    
    def __init__(self,parameters):
        super ().__init__ ()
        
        self.net = net = FCNN(parameters)  
        self.T = parameters.system_par["T"]
        self.N = parameters.system_par["N"]
        self.Dim = parameters.system_par["Dim"]
        self.M = parameters.system_par["M"]
        
        self.lambda_par=parameters.system_par["lambda"]
        
        self.xi_A_fun_mat = parameters.system_par["xi_A_fun_mat"]
        self.xi_B_fun_mat = parameters.system_par["xi_B_fun_mat"]
        
        self.F_mat = tf.zeros((self.Dim,self.Dim),dtype = tf.float32)
        self.FT_mat = tf.zeros((self.Dim,self.Dim),dtype = tf.float32)
        
###############################################################################
    # Define the grid for SDE simulation
    def Grid(self):
        Dt = np.zeros ((self.M, self.N + 1, 1), dtype=np.float32)  # M x (N+1) x 1
        
        dt = self.T / self.N
        Dt[:, 1:, :] = dt
        DW_1 = np.sqrt (dt) * np.random.normal(size=(self.M, self.N, self.Dim))
        DW_2 = np.sqrt (dt) * np.random.normal(size=(self.M, self.N, 1))# MXDX1
        t = np.cumsum (Dt, axis=1)  # M x (N+1) x 1
        
        t = tf.constant(t)
        DW_1 = tf.constant(DW_1,dtype = tf.float32)
        DW_2 = tf.constant(DW_2,dtype = tf.float32)
        return t, DW_1,DW_2

   # A function
    @tf.function  
    def A_fun(self, t, X):  # MXD
        
        I_mat = tf.eye(self.Dim, self.Dim, dtype=tf.float32)     
        A_mat = - I_mat +  self.xi_A_fun_mat
        
        A_temp = tf.matmul(A_mat,tf.transpose(X))
        
        A_val = tf.transpose(A_temp)
        return A_val,A_mat
    
    # B function
    @tf.function  
    def B_fun(self, t, X , u_0):
        
        I_mat  = tf.eye(self.Dim, self.Dim, dtype=tf.float32)
        B_mat = I_mat +  self.xi_B_fun_mat
        
        B_temp = tf.matmul( B_mat,tf.transpose(u_0))
        B_val = tf.transpose(B_temp) 
        
        B_mat_repeat = tf.tile(tf.expand_dims(B_mat,axis=0),(self.M, 1, 1))
        return B_val,B_mat_repeat,B_mat
    
    # SIGMA function
    @tf.function  
    def C_fun(self, t, X):
        #C_val = self.C_par.repeat (self.M, 1, 1)
        I_mat  = tf.eye(self.Dim, self.Dim, dtype=tf.float32)
        B_mat = I_mat +  self.xi_B_fun_mat
        
        C_val = tf.tile(tf.expand_dims(B_mat,axis=0),(self.M, 1, 1))
        return C_val    

    # D function
    @tf.function  
    def D_fun(self, t, X):
        I_mat = tf.eye(self.Dim, self.Dim, dtype=tf.float32)
        D_val = tf.tile(tf.expand_dims(I_mat,axis=0),(self.M, 1, 1))
                
        return D_val

    # trace of a batch of matrices
    @tf.function  
    def trace(self, X):  # MXDXD
            
        trace_val = tf.einsum("ijj->i", X)
        return trace_val
    
    # G function
    @tf.function  
    def g_fun(self, t, X, F_mat):
        
        term1 = tf.einsum("ij,jk->ik", X, F_mat)
        
        g_val = tf.einsum("ik,ik->i",term1,X)
        
        return g_val
    
    # terminal cost function
    @tf.function  
    def psi(self, t, X, FT_mat):

        psi_val = tf.reduce_sum(X,axis=1,keepdims=True)
        return psi_val    
    
    # inverse of D
    @tf.function  
    def D_inv(self, D):
        
        D_inv_temp = tf.linalg.inv(D[0,:,:])
        D_inv_val = tf.tile(tf.expand_dims(D_inv_temp,axis=0),(self.M, 1, 1))
        return D_inv_val

    # loss function    
    @tf.function    
    def call(self, t, DW_1, DW_2,X0):
        loss = 0.0
        loss_1 = 0.0
        loss_2 = 0.0
         
        u_list = []
        X_list = []
        q_list = []
        
        t0 = t[:, 0, :]
    
        X_list.append (X0)
        
        for n in range (self.N):
            #start_time = time.time ()
            q_xx0, q_t0, q_x0, q_0, u_0 = self.DerivativeTerms(t0, X0)
            
            #elapsed = time.time () - start_time
            #print (f"SDE iter is {n}, time is {elapsed}")
            
            t1 = t[:, n + 1, :]
            DW_1_1 = DW_1[:, n, :]
            DW_2_1 = DW_2[:, n, :]
            
            A_val,_ = self.A_fun(t0, X0)
            B_val,B_mat,_ = self.B_fun(t0, X0, u_0)       
            C_val = self.C_fun(t0, X0)
            ###################################################################
            #SDE
            drift_sde = A_val * (t1 - t0)+ B_val * (t1 - t0)
            difus_sde = self.lambda_par * B_val * DW_2_1
            pert_sde = tf.einsum("ijk,ik->ij",C_val,DW_1_1)
            
            X1 = X0 + drift_sde + difus_sde + pert_sde
            ###################################################################
            #HJB
            second_order_1 = tf.einsum("ijk,ikm->ijm",tf.transpose(C_val, perm=[0, 2, 1]),q_xx0)
            second_order = 1.0 / 2.0 * self.trace(tf.einsum("ijk,ikm->ijm",second_order_1,C_val))
            
            first_order_1 = tf.einsum("ij,ij->i", A_val, q_x0)         
            first_order_2 = 1.0 / 2.0 * tf.einsum("ij,ij->i",q_x0,B_val)
            
            hjb_1 = q_t0[:,0] + second_order + first_order_1 + first_order_2 + self.g_fun(t0, X0,self.F_mat)
            
            #hjb_2 = Q_0 - q_x0
            
            loss_1 = loss_1 + tf.reduce_mean(tf.square (hjb_1)) #+ tf.reduce_mean(tf.square (hjb_2))
            ###################################################################
            #Control
            D_val = self.D_fun(t0, X0)
                  
            D_til_1 = tf.einsum("ijk,ikm->ijm", tf.transpose(B_mat, perm=[0, 2, 1]), q_xx0)
            D_til_2 = tf.einsum("ijk,ikm->ijm", D_til_1, B_mat)
            D_til =  D_val + self.lambda_par ** 2 * D_til_2
            
            u_temp_1 = tf.einsum("ijk,ikm->ijm",-self.D_inv(D_til),tf.transpose(B_mat, perm=[0, 2, 1])) 
            u_temp = tf.einsum("ijk,ik->ij",u_temp_1,q_x0)

            loss_2 = loss_2 + tf.reduce_mean(tf.square(u_0-u_temp))
            ###################################################################
            #updata 
            t0 = t1
            X0 = X1
            
            X_list.append (X0)
            q_list.append (q_0)
            u_list.append (u_0)
            
        q_xx0, q_t0, q_x0, q_0, u_0 = self.DerivativeTerms(t0, X0)
        q_list.append (q_0)
        u_list.append (u_0 )            

        ##########################################
        #terminal
        loss_3 = tf.reduce_mean(tf.square (q_0 - self.psi(t0, X0,self.FT_mat)))        

        loss = loss_1 + loss_2 + loss_3

        return loss, loss_1, loss_2, loss_3,  X_list, q_list, u_list
    
    @tf.function    
    def DerivativeTerms(self,t,x):
        
        with tf.GradientTape(persistent=True) as tape_o:
            tape_o.watch(x)
            with tf.GradientTape(persistent=True) as tape_i:
                tape_i.watch(t)
                tape_i.watch(x)
                q, u = self.net(tf.concat([t, x], 1))  # MXD:Dè¡¨ç¤ºç»´åº¦ä¸ºdim=1        
        
            q_t = tape_i.gradient(q, t)
            q_x = tape_i.gradient(q, x)
        q_xx = tape_o.batch_jacobian(q_x, x)
        
        del tape_i
        del tape_o
        
        return q_xx, q_t, q_x, q, u     
        
    
    

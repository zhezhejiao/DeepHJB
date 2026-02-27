# -*- coding: utf-8 -*-
"""
Created on Sun Sep 27 15:24:24 2020
 
@author: WantaoJia
"""

import scipy
import scipy.io as scio
import matplotlib.pyplot as plt
import tensorflow as tf
import time
#import math
import utils

from HJBPINN import HJB_PINN

import numpy as np

import parameters
from myFunctionforLBFGs import Function_LBFGS

run_total_start = time.time()

import os
os.makedirs('data', exist_ok=True)
log_file = open('data/training_log.txt', 'w')

def log(msg):
    print(msg)
    log_file.write(msg + '\n')
    log_file.flush()

###############################################################################

x_initial_val = tf.constant(np.zeros(parameters.system_par["Dim"]),dtype = tf.float32)
X0 = utils.Constant_initial(x_initial_val, parameters.system_par["M"])
# ###############################################################################
parameters.system_par["xi_A_fun_mat"] = utils.Xi_mat_fun(parameters.system_par["Dim"],0.1)
parameters.system_par["xi_B_fun_mat"] = utils.Xi_mat_fun(parameters.system_par["Dim"],0.1)
###############################################################################

model = HJB_PINN(parameters)

optimizer = tf.keras.optimizers.Adam(learning_rate=parameters.ml_parameter["learning_rate"])
F_lbfgs = Function_LBFGS()


t,DW_1,DW_2 = model.Grid()

adam_total_start = time.time()
adam_log_start = adam_total_start
steps_since_log = 0

loss_list = []
loss1_list = []
loss2_list = []
loss3_list = []

X_it_list = []
V_it_list = []
U_it_list = []

for it in range(parameters.ml_parameter["epochs"]):
    if (it % 2500 == 0 and it > 0):
        optimizer.learning_rate= optimizer.learning_rate / 2
    
    step_start = time.time()
    loss,loss_1,loss_2,loss_3, X_list,V_list,u_list = utils.train_step(t, DW_1, DW_2 ,X0 ,model ,optimizer)
    step_elapsed = time.time() - step_start
    steps_since_log += 1
    
    if it % parameters.ml_parameter["log_interval"] == 0:
        loss_list.append(loss)
        loss1_list.append(loss_1)
        loss2_list.append(loss_2)
        loss3_list.append(loss_3)
        X_it_list.append(tf.reduce_mean(X_list,axis=1))
        V_it_list.append(tf.reduce_mean(V_list,axis=1))
        U_it_list.append(tf.reduce_mean(u_list,axis=1))
        log_now = time.time()
        block_elapsed = log_now - adam_log_start
        avg_step_elapsed = block_elapsed / steps_since_log
        adam_elapsed = log_now - adam_total_start
        log(f"iter is {it},step_time is {step_elapsed:.6f}s,avg_step_time(last {steps_since_log}) is {avg_step_elapsed:.6f}s,adam_total_time is {adam_elapsed:.6f}s,Total_loss is {loss}")
        log(f"loss_1 is {loss_1},loss_2 is {loss_2},loss_3 is {loss_3}")
        adam_log_start = log_now
        steps_since_log = 0
###############################################
adam_total_elapsed = time.time() - adam_total_start
log(f"Adam training finished,total_time is {adam_total_elapsed:.6f}s")

lbfgs_total_start = time.time()
history_lbfgs = F_lbfgs.train_lbfgs(model,model,t, DW_1, DW_2,X0,2000,log_file,parameters.ml_parameter["log_interval"])
lbfgs_total_elapsed = time.time() - lbfgs_total_start
log(f"LBFGS training finished,total_time is {lbfgs_total_elapsed:.6f}s")
###############################################
loss_list = loss_list + history_lbfgs.loss_list
loss1_list = loss1_list + history_lbfgs.loss1_list
loss2_list = loss2_list + history_lbfgs.loss2_list
loss3_list = loss3_list + history_lbfgs.loss3_list

X_it_list = X_it_list + history_lbfgs.X_list
V_it_list = V_it_list + history_lbfgs.q_list
U_it_list = U_it_list + history_lbfgs.u_list
###############################################
loss_np = np.array(loss_list)
loss1_np = np.array(loss1_list)
loss2_np = np.array(loss2_list)
loss3_np = np.array(loss3_list)

loss_save='data/loss.mat'
scio.savemat(loss_save,{'loss':np.array(loss_list),
                              'loss1':np.array(loss1_list),
                              'loss2':np.array(loss2_list),
                              'loss3':np.array(loss3_list)})

X_it_np = np.array(X_it_list)
trajectories_it_save='data/trajectory_it.mat'
scio.savemat(trajectories_it_save,{'trajectory': X_it_np})

V_it_np = np.array(V_it_list)
valfun_it_save='data/valfun_it.mat'
scio.savemat(valfun_it_save,{'valfun': V_it_np})

U_it_np = np.array(U_it_list)
control_it_save='data/control_it.mat'
scio.savemat(control_it_save,{'control': U_it_np})
###############################################
_,_,_,_, X_list,V_list,u_list = model(t, DW_1, DW_2,X0)

U_numpy = np.array(u_list)
control_save='data/control.mat'
scio.savemat(control_save,{'control': U_numpy})

V_numpy = np.array(V_list)
valfun_save='data/valfun.mat'
scio.savemat(valfun_save,{'valfun': V_numpy})

X_numpy = np.array(X_list)

trajectories_save='data/trajectory.mat'
scio.savemat(trajectories_save,{'trajectory': X_numpy})
###############################################
t1=t[0].numpy()
time_save='data/time.mat'
scio.savemat(time_save,{'time': t1})
###############################################
###reference control

_, A_matrix = model.A_fun(t1,X0)
_, _, B_matrix = model.B_fun(t1,X0,X0)

A_matrix = A_matrix.numpy()
B_matrix = B_matrix.numpy()

u_ref = np.zeros((parameters.system_par["N"]+1,parameters.system_par["Dim"]))
for i in range(parameters.system_par["N"]+1):
    u_ref[i] = np.sum(np.dot(-B_matrix.T, scipy.linalg.expm((A_matrix.T)*(parameters.system_par["T"] - t1[i]))),axis = 1)

control_ref_save='data/control_ref.mat'
scio.savemat(control_ref_save,{'control': u_ref})    
##############################################
###optimal control
U_means=np.mean(U_numpy,axis=1)

u11=U_means[:,0:1]
u22=U_means[:,1:2]
u33=U_means[:,2:3]
u44=U_means[:,3:4]


u1=u11
u2=u22
u3=u33
u4=u44

plt.figure()
plt.plot(t1,u_ref[:,0], 'r--')
plt.plot(t1,u1, 'b')
plt.savefig('u1.png')

plt.figure()
plt.plot(t1,u_ref[:,1], 'r--')
plt.plot(t1,u2, 'b')
plt.savefig('u2.png')

plt.figure()
plt.plot(t1,u_ref[:,2], 'r--')
plt.plot(t1,u3, 'b')
plt.savefig('u3.png')

plt.figure()
plt.plot(t1,u_ref[:,3], 'r--')
plt.plot(t1,u4, 'b')
plt.savefig('u4.png')
#########################################
###value function

V_means=np.mean(V_numpy,axis=1)

v1=V_means

plt.figure()

plt.plot(t1,v1, 'b')
plt.savefig('v1.png')
#################################################
#save data
os.makedirs('saved/model_weights', exist_ok=True)
model.net.save_weights("saved/model_weights/net_weight")

run_total_elapsed = time.time() - run_total_start
log(f"All steps finished,total_time is {run_total_elapsed:.6f}s")

log_file.close()






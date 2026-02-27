# -*- coding: utf-8 -*-
"""
Created on Fri Aug  5 21:22:08 2022

@author: WantaoJia
"""

import tensorflow as tf
import numpy as np

###############################################################################
class FCNN(tf.keras.Model):
    def __init__(self,parameters):
        super().__init__()
        
        self.subnet_q = FCNN_subnet(parameters.q_Net)
        self.subnet_u = FCNN_subnet(parameters.u_Net)

    #@tf.function
    def call(self, input):
        q = self.subnet_q(input)
        u = self.subnet_u(input)

        return q,u

###############################################################################
class FCNN_subnet(tf.keras.Model):
    def __init__(self,NN_parameters):
        super().__init__()
        self.NN_parameters = NN_parameters
        self.NN_net_list = self.NN_layers(NN_parameters)

    #@tf.function
    def call(self, input):
        x = input

        for i_layer in range(0,self.NN_parameters["NumOflayer"]):
            x = self.NN_net_list[i_layer](x)
            
        output = x
        return output

    def NN_layers(self,NN_parameters):
        
        NN_net_list = []
        
        for i_layer in range(0,NN_parameters["NumOflayer"]):
            
            numOfNeronsOfthislayer =  NN_parameters["NumOfNeuronEachLayer"][i_layer]
            nameActiveFun = NN_parameters["ActivateFunOfEachLayer"][i_layer]
            
            if nameActiveFun == 'tanh':
                activefun = tf.keras.activations.tanh
            elif nameActiveFun == 'exp':
                activefun = tf.keras.activations.exponential
            elif nameActiveFun == 'softmax':
                activefun = tf.keras.activations.softmax
            elif nameActiveFun == 'None':
                activefun = None
            else:
                print('Please add this acitive function')
            
            denselayer = tf.keras.layers.Dense(units=numOfNeronsOfthislayer,
                                               activation=activefun)
            NN_net_list.append(denselayer)
            
        return NN_net_list
    


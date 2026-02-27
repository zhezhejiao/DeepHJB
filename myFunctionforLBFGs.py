# -*- coding: utf-8 -*-
"""
Created on Sat Jun  8 22:56:43 2024

@author: lenovo
"""
import numpy
import tensorflow as tf
import tensorflow_probability as tfp

class Function_LBFGS():
    def __init__(self):
        super().__init__()
        
        temp = 0.0
    
    #@tf.function
    def train_lbfgs(self,model,loss_fun,t, DW_1, DW_2,X0,num_inter,log_file=None,log_interval=100):

        func = self.function_factory(model, loss_fun, t, DW_1, DW_2,X0,log_file,log_interval)
        # convert initial model parameters to a 1D tf.Tensor
        init_params = tf.dynamic_stitch(func.idx, model.trainable_variables)

        # train the model with L-BFGS solver
        results = tfp.optimizer.lbfgs_minimize(
            value_and_gradients_function=func, initial_position=init_params, max_iterations=num_inter,x_tolerance=0.000001)

        # after training, the final optimized parameters are still in results.position
        # so we have to manually put them back to the model
        func.assign_new_model_parameters(results.position)
        
        return func
    
    def function_factory(self,model, loss, t, DW_1, DW_2,X0,log_file=None,log_interval=100):
        """A factory to create a function required by tfp.optimizer.lbfgs_minimize.

        Args:
            model [in]: an instance of `tf.keras.Model` or its subclasses.
            loss [in]: a function with signature loss_value = loss(pred_y, true_y).
            train_x [in]: the input part of training data.
            train_y [in]: the output part of training data.

        Returns:
            A function that has a signature of:
                loss_value, gradients = f(model_parameters).
        """

        # obtain the shapes of all trainable parameters in the model
        shapes = tf.shape_n(model.trainable_variables)
        n_tensors = len(shapes)

        # we'll use tf.dynamic_stitch and tf.dynamic_partition later, so we need to
        # prepare required information first
        count = 0
        idx = [] # stitch indices
        part = [] # partition indices

        for i, shape in enumerate(shapes):
            n = numpy.product(shape)
            idx.append(tf.reshape(tf.range(count, count+n, dtype=tf.int32), shape))
            part.extend([i]*n)
            count += n

        part = tf.constant(part)

        def write_log(iter_val, loss_val, loss1_val, loss2_val, loss3_val, step_time, avg_time, total_time):
            if log_file is not None:
                msg = (f"[LBFGS] Iter: {int(iter_val.numpy())}, "
                       f"loss: {loss_val.numpy()}, loss_1: {loss1_val.numpy()}, "
                       f"loss_2: {loss2_val.numpy()}, loss_3: {loss3_val.numpy()}, "
                       f"step_time: {step_time.numpy():.6f}s, "
                       f"avg_step_time(last 10): {avg_time.numpy():.6f}s, "
                       f"lbfgs_total_time: {total_time.numpy():.6f}s")
                log_file.write(msg + '\n')
                log_file.flush()

        @tf.function
        def assign_new_model_parameters(params_1d):
            """A function updating the model's parameters with a 1D tf.Tensor.

            Args:
                params_1d [in]: a 1D tf.Tensor representing the model's trainable parameters.
            """

            params = tf.dynamic_partition(params_1d, part, n_tensors)
            for i, (shape, param) in enumerate(zip(shapes, params)):
                model.trainable_variables[i].assign(tf.reshape(param, shape))

        # now create a function that will be returned by this factory
        @tf.function
        def f(params_1d):
            """A function that can be used by tfp.optimizer.lbfgs_minimize.

            This function is created by function_factory.

            Args:
               params_1d [in]: a 1D tf.Tensor.

            Returns:
                A scalar loss and the gradients w.r.t. the `params_1d`.
            """
            eval_start_ts = tf.timestamp()
            if tf.equal(f.iter, 0):
                f.total_start_ts.assign(eval_start_ts)
                f.log_start_ts.assign(eval_start_ts)

            # use GradientTape so that we can calculate the gradient of loss w.r.t. parameters
            with tf.GradientTape() as tape:
                # update the parameters in the model
                assign_new_model_parameters(params_1d)
                # calculate the loss
                loss_value, loss_1, loss_2, loss_3, X_list, q_list, u_list = loss( t, DW_1, DW_2,X0)

            # calculate gradients and convert to 1D tf.Tensor
            grads = tape.gradient(loss_value, model.trainable_variables)
            grads = tf.dynamic_stitch(idx, grads)
            eval_elapsed = tf.timestamp() - eval_start_ts

            # print out iteration & loss
            f.iter.assign_add(1)
            if tf.equal(tf.math.floormod(f.iter, log_interval), 0):
                log_now = tf.timestamp()
                block_elapsed = log_now - f.log_start_ts
                avg_step_elapsed = block_elapsed / float(log_interval)
                total_elapsed = log_now - f.total_start_ts

                tf.print("Iter:", f.iter )
                tf.print("loss:", loss_value )
                tf.print("loss_1:", loss_1)
                tf.print("loss_2:", loss_2)
                tf.print("loss_3:", loss_3)

                # store loss value so we can retrieve later
                tf.py_function(f.loss_list.append, inp=[loss_value], Tout=[])
                tf.py_function(f.q_list.append, inp=[tf.reduce_mean(q_list,axis=1)], Tout=[])
                tf.py_function(f.X_list.append, inp=[tf.reduce_mean(X_list,axis=1)], Tout=[])
                tf.py_function(f.u_list.append, inp=[tf.reduce_mean(u_list,axis=1)], Tout=[])
                tf.py_function(f.loss1_list.append, inp=[loss_1], Tout=[])
                tf.py_function(f.loss2_list.append, inp=[loss_2], Tout=[])
                tf.py_function(f.loss3_list.append, inp=[loss_3], Tout=[])
                tf.print("step_time:", eval_elapsed)
                tf.print("avg_step_time(last 10):", avg_step_elapsed)
                tf.print("lbfgs_total_time:", total_elapsed)
                tf.py_function(write_log, inp=[f.iter, loss_value, loss_1, loss_2, loss_3, eval_elapsed, avg_step_elapsed, total_elapsed], Tout=[])
                f.log_start_ts.assign(log_now)
                
                

            return loss_value, grads

        # store these information as members so we can use them outside the scope
        f.iter = tf.Variable(0)
        f.idx = idx
        f.part = part
        f.shapes = shapes
        f.assign_new_model_parameters = assign_new_model_parameters
        f.total_start_ts = tf.Variable(0.0, dtype=tf.float64, trainable=False)
        f.log_start_ts = tf.Variable(0.0, dtype=tf.float64, trainable=False)
        f.history = []
        f.q_list = []
        f.X_list = []
        f.u_list = []
        f.loss_list = []
        f.loss1_list = []
        f.loss2_list = []
        f.loss3_list = []
        f.history = f.loss_list

        return f
        
    

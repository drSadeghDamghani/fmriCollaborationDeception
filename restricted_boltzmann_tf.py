import tensorflow as tf
import numpy as np
from tqdm import tqdm


def RBM_sampler(V,W_vh,b_v,b_h,Marcov_sample_size = 20, seed = 0):
    rec_v = V
    sampled_V = tf.zeros(V.shape)
    sampled_H = tf.zeros(V.shape[:-1] + (W_vh.shape[0],))
    for i in range(Marcov_sample_size):
        Z_h = tf.tensordot(rec_v, W_vh, axes = [[-1],[1]]) + b_h
        H_prob = tf.cast(1/(1+tf.math.exp(-Z_h)), dtype = tf.float32)
        if i == 0:
            H_prob0 = H_prob
        H = 1 - tf.cast((tf.random.uniform(H_prob.shape, minval =0, maxval = 1) >= H_prob), dtype = tf.float32)
        sampled_H += H
        Z_v = tf.tensordot(H, W_vh, axes = [[-1],[0]]) + b_v
        rec_v_prob = tf.cast((1/(1+tf.math.exp(-Z_v))), dtype = tf.float32)
        rec_v = 1 - tf.cast(tf.random.uniform(V.shape, minval = 0, maxval = 1) >= rec_v_prob , dtype =tf.float32)
        sampled_V += rec_v
    sampled_V /= Marcov_sample_size
    sampled_H /= Marcov_sample_size
    return (V, H_prob0), (sampled_V , sampled_H)
    

def RBM_update(V,W_vh, b_v, b_h, iter = 100, learning_rate = 0.01, Marcov_sample_size = 20, seed = 0, tqdm_flag = True, return_cache = False):
    cache = {"name": "gradients of RBM"}
    ## use TQDM:
    if tqdm_flag:
        
        for i in tqdm(range(iter)):
            (V_data, H_data), (V_model , H_model) = RBM_sampler(V,W_vh,b_v,b_h, Marcov_sample_size, seed)
            V_data_res = tf.reshape(V_data, (-1,V_data.shape[-1]))
            V_model_res = tf.reshape(V_model, (-1,V_model.shape[-1]))
            n_data = V_data_res.shape[0]
            H_data_res = tf.reshape(H_data, (-1,H_data.shape[-1]))
            H_model_res = tf.reshape(H_model, (-1,H_model.shape[-1]))
            SiSj_data = tf.tensordot(H_data_res, V_data_res, axes = [[0],[0]])/n_data
            SiSj_model = tf.tensordot(H_model_res, V_model_res, axes = [[0],[0]])/n_data
            dW_vh = SiSj_data - SiSj_model
            db_v = tf.math.reduce_sum(V_data_res - V_model_res , axis = 0)/n_data
            db_h = tf.math.reduce_sum(H_data_res - H_model_res , axis = 0)/n_data
            if return_cache :
                cache.update({f"dW_vh{i}" : dW_vh, f"db_v{i}" : db_v, f"db_h{i}" : db_h})
            
            # Gradient Ascent:
            W_vh += learning_rate * dW_vh
            b_v += learning_rate * db_v
            b_h += learning_rate * db_h
    
    
            ### !!! ADAM and RMSprop to be substituted !!!

    ## dont use TQDM:
    else:
        for i in range(iter):
            (V_data, H_data), (V_model , H_model) = RBM_sampler(V,W_vh,b_v,b_h, Marcov_sample_size, seed)
            V_data_res = tf.reshape(V_data, (-1,V_data.shape[-1]))
            V_model_res = tf.reshape(V_model, (-1,V_model.shape[-1]))
            n_data = V_data_res.shape[0]
            H_data_res = tf.reshape(H_data, (-1,H_data.shape[-1]))
            H_model_res = tf.reshape(H_model, (-1,H_model.shape[-1]))
            SiSj_data = tf.tensordot(H_data_res, V_data_res, axes = [[0],[0]])/n_data
            SiSj_model = tf.tensordot(H_model_res, V_model_res, axes = [[0],[0]])/n_data
            dW_vh = SiSj_data - SiSj_model
            db_v = tf.math.reduce_sum(V_data_res - V_model_res , axis = 0)/n_data
            db_h = tf.math.reduce_sum(H_data_res - H_model_res , axis = 0)/n_data
            if return_cache :
                cache.update({f"dW_vh{i}" : dW_vh, f"db_v{i}" : db_v, f"db_h{i}" : db_h})
            
            # Gradient Ascent:
            W_vh += learning_rate * dW_vh
            b_v += learning_rate * db_v
            b_h += learning_rate * db_h
    
    
            ### !!! ADAM and RMSprop to be substituted !!!
    

    if return_cache:
        return W_vh, b_v, b_h, cache
    else:
        return W_vh, b_v, b_h

class RestrictedBoltzmann(tf.keras.layers.Layer):
    def __init__(self, units, RBM_iter = 100, RBM_learning_rate = 0.01, Marcov_sample_size = 100, initializer ="GlorotUniform", seed = 0):
        super().__init__()
        self.units = units
        self.RBM_iter = RBM_iter
        self.RBM_learning_rate = RBM_learning_rate
        self.Marcov_sample_size = Marcov_sample_size
        self.seed = seed
        ## W_vh, b_h, b_v to be defined!!!
        if initializer == "GlorotNormal":
            self.initializer = tf.keras.initializers.GlorotNormal(seed = int(np.random.rand()*1000))
        elif initializer == "HeNormal":
            self.initializer = tf.keras.initializers.HeNormal(seed = int(np.random.rand()*1000))
        elif initializer == "HeUniform":
            self.initializer = tf.keras.initializers.HeUniform(seed = int(np.random.rand()*1000))
        else:
            self.initializer = tf.keras.initializers.GlorotUniform(seed = int(np.random.rand()*1000))

    def call(self, inputs):
        super().call(inputs)
        W_vh = self.initializer(shape = (self.units,inputs.shape[-1]))
        b_v = self.initializer(shape = (1, 1, inputs.shape[-1]))
        b_h = self.initializer(shape = (1, 1, self.units))
        W_vh, b_v, b_h, cache = RBM_update(inputs, W_vh, b_v, b_h, self.RBM_iter, self.RBM_learning_rate, self.Marcov_sample_size, self.seed)
        #Running RBM:
        Z_h = tf.tensordot(inputs, W_vh, [[-1],[1]]) + b_h
        H_prob = tf.cast((1/(1 + tf.math.exp(-Z_h))), dtype = tf.float32)
        H = 1 - tf.cast(tf.random.uniform(H_prob.shape, minval = 0, maxval = 1) >= H_prob, dtype = tf.float32)

        return H, W_vh, b_v, b_h, cache
        
class RecurrentRestrictedBoltzmann(tf.keras.layers.Layer):
    def __init__(self, units, return_states = False, RBM_iter = 100, RBM_learning_rate = 0.01, Marcov_sample_size = 100, initializer ="GlorotUniform", seed = 0):
        super().__init__()
        self.units = units
        self.RBM_iter = RBM_iter
        self.RBM_learning_rate = RBM_learning_rate
        self.Marcov_sample_size = Marcov_sample_size
        self.seed = seed
        self.return_states = return_states
        ## W_vh, b_h, b_v to be defined!!!
        if initializer == "GlorotNormal":
            self.initializer = tf.keras.initializers.GlorotNormal(seed = int(np.random.rand()*1000))
        elif initializer == "HeNormal":
            self.initializer = tf.keras.initializers.HeNormal(seed = int(np.random.rand()*1000))
        elif initializer == "HeUniform":
            self.initializer = tf.keras.initializers.HeUniform(seed = int(np.random.rand()*1000))
        else:
            self.initializer = tf.keras.initializers.GlorotUniform(seed = int(np.random.rand()*1000))

    def call(self, inputs, *H_t_prev):
        # inputs in shape : (m,T,n)
        super().call(inputs)
        if len(H_t_prev) > 0:
            H_t_prev = H_t_prev[0]
        else:
            H_t_prev = tf.zeros((inputs.shape[0], self.units))
        W_vh = self.initializer(shape = (self.units, inputs.shape[-1] + H_t_prev.shape[-1]))
        b_v = self.initializer(shape = (1, inputs.shape[-1] + H_t_prev.shape[-1]))
        b_h = self.initializer(shape = (1, self.units))
        T = inputs.shape[-2]
        if self.return_states:
            H_seq = np.zeros(inputs.shape[:-1] + (self.units,))
        for i in range(T):
            concat_inputs = tf.concat((inputs[:,i,:], H_t_prev), axis = -1)
            W_vh, b_v, b_h, cache = RBM_update(concat_inputs, W_vh, b_v, b_h, self.RBM_iter, self.RBM_learning_rate, self.Marcov_sample_size, self.seed)
            #Running RBM:
            Z_h = tf.tensordot(concat_inputs, W_vh, [[-1],[1]]) + b_h
            H_prob = tf.cast((1/(1 + tf.math.exp(-Z_h))), dtype = tf.float32)
            H_t_prev = 1 - tf.cast(tf.random.uniform(H_prob.shape, minval = 0, maxval = 1) >= H_prob, dtype = tf.float32)
            if self.return_states:
                H_seq[:,i,:] = H_t_prev

        #Running RBM:
        Z_h = tf.tensordot(concat_inputs, W_vh, [[-1],[1]]) + b_h
        H_prob = tf.cast((1/(1 + tf.math.exp(-Z_h))), dtype = tf.float32)
        H = 1 - tf.cast(tf.random.uniform(H_prob.shape, minval = 0, maxval = 1) >= H_prob, dtype = tf.float32)
        if self.return_states:
            H_seq[:,-1,:] = H
            H_seq = tf.convert_to_tensor(H_seq)
            return H, H_seq, W_vh, b_v, b_h, cache
        else:
            return H, W_vh, b_v, b_h, cache
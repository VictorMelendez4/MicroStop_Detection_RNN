import numpy as np
from lstm_cell import LstmCell
from attention_layer import AttentionLayer

# ==============================================================================
# FUNCIONES DE ACTIVACIÓN Y PÉRDIDA
# ==============================================================================

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def binary_cross_entropy(y_true, y_pred, peso_falla=5.0): 

    epsilon = 1e-15
    y_pred  = np.clip(y_pred, epsilon, 1 - epsilon)
    return -(peso_falla * y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# ==============================================================================
# MODELO DE DETECCIÓN — clasificación binaria
# Entrada : ventana temporal  (window_size, n_features)
# Salida  : probabilidad de micro-parada  [0, 1]
# ==============================================================================

class DetectionModel:

    def __init__(self, input_size, hidden_size, attention_size, peso_falla=5.0):
        self.lstm       = LstmCell(input_size, hidden_size)
        self.attention  = AttentionLayer(hidden_size, attention_size)
        self.peso_falla = peso_falla 

        limit_dense = np.sqrt(6 / (hidden_size + 1))
        self.weights_dense = np.random.uniform(-limit_dense, limit_dense, (1, hidden_size))
        
        self.bias_dense = np.array([[0.0]])  
                    

    def predecir(self, x_sequence):
        h_states, lstm_cache       = self.lstm.procesar(x_sequence)
        context_vector, attn_cache = self.attention.calcular(h_states)

        
        z      = np.dot(self.weights_dense, context_vector) + self.bias_dense
        y_pred = sigmoid(z)[0, 0]

        
        cache = (lstm_cache, attn_cache, context_vector, y_pred)
        return y_pred, cache

    def calcular_gradientes(self, y_true, cache):
        # Extraemos el caché limpio
        lstm_cache, attn_cache, context_vector, y_pred = cache

        if y_true == 1.0:
            dz = np.array([[self.peso_falla * (y_pred - 1.0)]])
        else:
            dz = np.array([[y_pred]])

        # Gradientes puros para la capa densa
        d_weights_dense   = np.dot(dz, context_vector.T)
        d_bias_dense      = dz
        
        # El gradiente fluye a las capas inferiores con toda su fuerza (Sin el * gain)
        d_context_vector  = np.dot(self.weights_dense.T, dz)

        dh_states, attn_grads  = self.attention.calcular_gradientes(d_context_vector, attn_cache)
        _,         lstm_grads  = self.lstm.calcular_gradientes(dh_states, lstm_cache)

        gradients = (d_weights_dense, d_bias_dense, attn_grads, lstm_grads)
        return gradients

    # ------------------------------------------------------------------
    # ACTUALIZAR_PESOS
    # ------------------------------------------------------------------
    def actualizar_pesos(self, gradients, learning_rate):
        d_weights_dense, d_bias_dense, attn_grads, lstm_grads = gradients

        np.clip(d_weights_dense, -1, 1, out=d_weights_dense)
        np.clip(d_bias_dense,    -1, 1, out=d_bias_dense)

        self.weights_dense -= learning_rate * d_weights_dense
        self.bias_dense    -= learning_rate * d_bias_dense

        self.attention.actualizar_pesos(attn_grads, learning_rate)
        self.lstm.actualizar_pesos(lstm_grads, learning_rate)

    # ------------------------------------------------------------------
    # PASO_ENTRENAMIENTO — una muestra completa
    # ------------------------------------------------------------------
    def paso_entrenamiento(self, x_sequence, y_true, learning_rate):
        y_pred, cache = self.predecir(x_sequence)
        
        
        loss          = binary_cross_entropy(y_true, y_pred, self.peso_falla)
        gradients     = self.calcular_gradientes(y_true, cache)
        
        self.actualizar_pesos(gradients, learning_rate)
        return loss, y_pred
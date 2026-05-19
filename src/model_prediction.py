import numpy as np
from lstm_cell import LstmCell
from attention_layer import AttentionLayer

# ==============================================================================
# FUNCIÓN DE PÉRDIDA
# ==============================================================================

def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


# ==============================================================================
# MODELO DE PREDICCIÓN TEMPORAL — regresión
# Predice el tiempo normalizado hasta la siguiente micro-parada.
# ==============================================================================

class PredictionModel:

    def __init__(self, input_size, hidden_size, attention_size):
        self.lstm      = LstmCell(input_size, hidden_size)
        self.attention = AttentionLayer(hidden_size, attention_size)

        limit_dense = np.sqrt(6 / (hidden_size + 1))
        self.weights_dense = np.random.uniform(-limit_dense, limit_dense, (1, hidden_size))
        self.bias_dense    = np.zeros((1, 1))

    # ------------------------------------------------------------------
    # PREDECIR — LSTM → Atención → Densa lineal (sin activación)
    # ------------------------------------------------------------------
    def predecir(self, x_sequence):
        h_states, lstm_cache       = self.lstm.procesar(x_sequence)
        context_vector, attn_cache = self.attention.calcular(h_states)

        y_pred_matrix = np.dot(self.weights_dense, context_vector) + self.bias_dense
        y_pred        = y_pred_matrix[0, 0]

        cache = (lstm_cache, attn_cache, context_vector, y_pred_matrix)
        return y_pred, cache

    # ------------------------------------------------------------------
    # CALCULAR_GRADIENTES
    # CORRECCIÓN: gradiente de MSE es 2*(y_pred - y_true)/n
    # Para n=1 (muestra individual): dL/dy_pred = 2*(y_pred - y_true)
    # ------------------------------------------------------------------
    def calcular_gradientes(self, y_true, cache):
        lstm_cache, attn_cache, context_vector, y_pred_matrix = cache

        y_pred = y_pred_matrix[0, 0]
        # dL/dz = 2 * (y_pred - y_true)  (n=1)
        dz = np.array([[2.0 * (y_pred - y_true)]])

        d_weights_dense  = np.dot(dz, context_vector.T)
        d_bias_dense     = dz
        d_context_vector = np.dot(self.weights_dense.T, dz)

        dh_states, attn_grads = self.attention.calcular_gradientes(d_context_vector, attn_cache)
        _,         lstm_grads = self.lstm.calcular_gradientes(dh_states, lstm_cache)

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
    # PASO_ENTRENAMIENTO
    # ------------------------------------------------------------------
    def paso_entrenamiento(self, x_sequence, y_true, learning_rate):
        y_pred, cache = self.predecir(x_sequence)
        loss          = mean_squared_error(y_true, y_pred)
        gradients     = self.calcular_gradientes(y_true, cache)
        self.actualizar_pesos(gradients, learning_rate)
        return loss, y_pred
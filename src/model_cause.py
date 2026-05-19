import numpy as np
from lstm_cell import LstmCell
from attention_layer import AttentionLayer

# ==============================================================================
# FUNCIONES DE ACTIVACIÓN Y PÉRDIDA
# ==============================================================================

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()

def categorical_cross_entropy(y_true, y_pred):
    epsilon = 1e-15
    y_pred  = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.sum(y_true * np.log(y_pred))


# ==============================================================================
# MODELO DE CAUSA — clasificación multiclase (4 clases)
# Solo se activa cuando el modelo de detección confirma una micro-parada.
# ==============================================================================

class CauseModel:

    def __init__(self, input_size, hidden_size, attention_size, num_classes=4):
        self.num_classes = num_classes
        self.lstm        = LstmCell(input_size, hidden_size)
        self.attention   = AttentionLayer(hidden_size, attention_size)

        limit_dense = np.sqrt(6 / (hidden_size + num_classes))
        self.weights_dense = np.random.uniform(-limit_dense, limit_dense, (num_classes, hidden_size))
        self.bias_dense    = np.zeros((num_classes, 1))

    # ------------------------------------------------------------------
    # PREDECIR — LSTM → Atención → Densa → Softmax
    # ------------------------------------------------------------------
    def predecir(self, x_sequence):
        h_states, lstm_cache       = self.lstm.procesar(x_sequence)
        context_vector, attn_cache = self.attention.calcular(h_states)

        z      = np.dot(self.weights_dense, context_vector) + self.bias_dense
        y_pred = softmax(z)

        cache = (lstm_cache, attn_cache, context_vector, y_pred)
        return y_pred, cache

    # ------------------------------------------------------------------
    # CALCULAR_GRADIENTES
    # ------------------------------------------------------------------
    def calcular_gradientes(self, y_true, cache):
        lstm_cache, attn_cache, context_vector, y_pred = cache

        # Gradiente combinado softmax + CCE: dL/dz = y_pred - y_true
        dz = y_pred - y_true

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
    def paso_entrenamiento(self, x_sequence, y_true_idx, learning_rate):
        y_true           = np.zeros((self.num_classes, 1))
        y_true[y_true_idx] = 1.0

        y_pred, cache = self.predecir(x_sequence)
        loss          = categorical_cross_entropy(y_true, y_pred)
        gradients     = self.calcular_gradientes(y_true, cache)
        self.actualizar_pesos(gradients, learning_rate)
        return loss, y_pred
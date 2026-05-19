import numpy as np

# ==============================================================================
# FUNCIONES DE ACTIVACIÓN
# ==============================================================================

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2


# ==============================================================================
# CELDA LSTM MANUAL (solo numpy)
# Nombres de métodos: procesar / calcular_gradientes / actualizar_pesos
# ==============================================================================

class LstmCell:

    def __init__(self, input_size, hidden_size):
        self.input_size  = input_size
        self.hidden_size = hidden_size

        concat_size = input_size + hidden_size
        limit = np.sqrt(6 / (concat_size + hidden_size))

        # Puerta de olvido — bias inicializado en 1 para evitar vanishing gradient
        self.weights_f = np.random.uniform(-limit, limit, (hidden_size, concat_size))
        self.bias_f    = np.ones((hidden_size, 1))

        # Puerta de entrada
        self.weights_i = np.random.uniform(-limit, limit, (hidden_size, concat_size))
        self.bias_i    = np.zeros((hidden_size, 1))

        # Candidato de celda
        self.weights_c = np.random.uniform(-limit, limit, (hidden_size, concat_size))
        self.bias_c    = np.zeros((hidden_size, 1))

        # Puerta de salida
        self.weights_o = np.random.uniform(-limit, limit, (hidden_size, concat_size))
        self.bias_o    = np.zeros((hidden_size, 1))

    # ------------------------------------------------------------------
    # PROCESAR — propagación hacia adelante sobre una secuencia completa
    # CORRECCIÓN: se retorna h_states[seq_length-1] (último estado real)
    # en lugar de descartar el último elemento con [:-1].
    # ------------------------------------------------------------------
    def procesar(self, x_sequence):
        seq_length = x_sequence.shape[0]

        # índice 0 = estado inicial (ceros); índices 1..seq_length = estados calculados
        h_states   = np.zeros((seq_length + 1, self.hidden_size, 1))
        c_states   = np.zeros((seq_length + 1, self.hidden_size, 1))

        f_gates     = np.zeros((seq_length, self.hidden_size, 1))
        i_gates     = np.zeros((seq_length, self.hidden_size, 1))
        c_bar_gates = np.zeros((seq_length, self.hidden_size, 1))
        o_gates     = np.zeros((seq_length, self.hidden_size, 1))

        for t in range(seq_length):
            x_t    = x_sequence[t].reshape(-1, 1)
            h_prev = h_states[t]     # t=0 → estado inicial cero
            c_prev = c_states[t]

            concat_input = np.vstack((h_prev, x_t))

            f_gates[t]     = sigmoid(np.dot(self.weights_f, concat_input) + self.bias_f)
            i_gates[t]     = sigmoid(np.dot(self.weights_i, concat_input) + self.bias_i)
            c_bar_gates[t] = np.tanh(np.dot(self.weights_c, concat_input) + self.bias_c)

            c_states[t + 1] = f_gates[t] * c_prev + i_gates[t] * c_bar_gates[t]

            o_gates[t]     = sigmoid(np.dot(self.weights_o, concat_input) + self.bias_o)
            h_states[t + 1] = o_gates[t] * np.tanh(c_states[t + 1])

        # Retornar todos los estados CALCULADOS (índices 1..seq_length)
        # incluido el último, que contiene el contexto final de la secuencia.
        h_out  = h_states[1:]   # shape: (seq_length, hidden_size, 1)
        cache  = (x_sequence, h_states, c_states, f_gates, i_gates, c_bar_gates, o_gates)
        return h_out, cache

    # ------------------------------------------------------------------
    # CALCULAR_GRADIENTES — retropropagación a través del tiempo (BPTT)
    # ------------------------------------------------------------------
    def calcular_gradientes(self, dh_states, cache):
        x_sequence, h_states, c_states, f_gates, i_gates, c_bar_gates, o_gates = cache
        seq_length = x_sequence.shape[0]

        d_weights_f = np.zeros_like(self.weights_f)
        d_weights_i = np.zeros_like(self.weights_i)
        d_weights_c = np.zeros_like(self.weights_c)
        d_weights_o = np.zeros_like(self.weights_o)
        d_bias_f    = np.zeros_like(self.bias_f)
        d_bias_i    = np.zeros_like(self.bias_i)
        d_bias_c    = np.zeros_like(self.bias_c)
        d_bias_o    = np.zeros_like(self.bias_o)

        dh_next = np.zeros((self.hidden_size, 1))
        dc_next = np.zeros((self.hidden_size, 1))
        dx_sequence = np.zeros_like(x_sequence)

        for t in reversed(range(seq_length)):
            # dh_states[t] corresponde a h_states[t+1]
            dh_t = dh_states[t].reshape(-1, 1) + dh_next

            # Gradiente sobre el estado de celda
            dc_t = dh_t * o_gates[t] * tanh_derivative(c_states[t + 1]) + dc_next

            do_t       = dh_t * np.tanh(c_states[t + 1]) * sigmoid_derivative(o_gates[t])
            dc_bar_t   = dc_t * i_gates[t] * tanh_derivative(c_bar_gates[t])
            di_t       = dc_t * c_bar_gates[t] * sigmoid_derivative(i_gates[t])
            df_t       = dc_t * c_states[t] * sigmoid_derivative(f_gates[t])

            x_t          = x_sequence[t].reshape(-1, 1)
            h_prev        = h_states[t]             # índice t (no t-1) por el desplazamiento
            concat_input  = np.vstack((h_prev, x_t))

            d_weights_o += np.dot(do_t,     concat_input.T)
            d_weights_c += np.dot(dc_bar_t, concat_input.T)
            d_weights_i += np.dot(di_t,     concat_input.T)
            d_weights_f += np.dot(df_t,     concat_input.T)

            d_bias_o += do_t
            d_bias_c += dc_bar_t
            d_bias_i += di_t
            d_bias_f += df_t

            d_concat = (np.dot(self.weights_o.T, do_t)     +
                        np.dot(self.weights_c.T, dc_bar_t)  +
                        np.dot(self.weights_i.T, di_t)      +
                        np.dot(self.weights_f.T, df_t))

            dh_next        = d_concat[:self.hidden_size]
            dx_sequence[t] = d_concat[self.hidden_size:].reshape(-1)
            dc_next        = f_gates[t] * dc_t

        gradients = (d_weights_f, d_bias_f,
                     d_weights_i, d_bias_i,
                     d_weights_c, d_bias_c,
                     d_weights_o, d_bias_o)
        return dx_sequence, gradients

    # ------------------------------------------------------------------
    # ACTUALIZAR_PESOS — gradient clipping + descenso de gradiente
    # ------------------------------------------------------------------
    def actualizar_pesos(self, gradients, learning_rate):
        (d_weights_f, d_bias_f,
         d_weights_i, d_bias_i,
         d_weights_c, d_bias_c,
         d_weights_o, d_bias_o) = gradients

        for grad in [d_weights_f, d_weights_i, d_weights_c, d_weights_o]:
            np.clip(grad, -1, 1, out=grad)

        self.weights_f -= learning_rate * d_weights_f
        self.bias_f    -= learning_rate * d_bias_f
        self.weights_i -= learning_rate * d_weights_i
        self.bias_i    -= learning_rate * d_bias_i
        self.weights_c -= learning_rate * d_weights_c
        self.bias_c    -= learning_rate * d_bias_c
        self.weights_o -= learning_rate * d_weights_o
        self.bias_o    -= learning_rate * d_bias_o
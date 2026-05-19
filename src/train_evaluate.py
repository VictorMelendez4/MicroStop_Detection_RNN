import numpy as np
from model_detection import DetectionModel
from model_cause import CauseModel
from model_prediction import PredictionModel

# ==============================================================================
# MÉTRICAS
# ==============================================================================

def calcular_metricas_clasificacion(y_true, y_pred_prob, threshold=0.5):
    """F1, recall, precision, accuracy para clasificación binaria."""
    y_pred = (y_pred_prob >= threshold).astype(float)

    tp = np.sum((y_true == 1.0) & (y_pred == 1.0))
    fp = np.sum((y_true == 0.0) & (y_pred == 1.0))
    fn = np.sum((y_true == 1.0) & (y_pred == 0.0))
    tn = np.sum((y_true == 0.0) & (y_pred == 0.0))

    precision = tp / (tp + fp + 1e-15)
    recall    = tp / (tp + fn + 1e-15)
    f1        = 2 * precision * recall / (precision + recall + 1e-15)
    accuracy  = (tp + tn) / len(y_true)

    return accuracy, precision, recall, f1


def calcular_metricas_regresion(y_true, y_pred, max_time):
    """MAE y RMSE en segundos (desnormalizados)."""
    mae  = np.mean(np.abs(y_true - y_pred)) * max_time
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2)) * max_time
    return mae, rmse


def calcular_tiempo_anticipacion(y_stop_true, y_stop_pred_prob, threshold=0.5):
    """
    Tiempo de anticipación: cuántos pasos ANTES del evento real
    el modelo ya predijo positivo.

    Para cada micro-parada real en el conjunto de test, busca el primer
    instante anterior en que el modelo superó el umbral, y registra
    la diferencia.  Devuelve la media y la mediana (en pasos de tiempo).

    Un valor positivo = el modelo se adelantó al evento.
    Un valor 0        = detectó justo en el momento.
    No se calcula para falsas alarmas (solo eventos reales).
    """
    y_pred_bin   = (y_stop_pred_prob >= threshold).astype(float)
    stop_indices = np.where(y_stop_true == 1.0)[0]

    if len(stop_indices) == 0:
        return 0.0, 0.0

    lead_times = []
    for idx in stop_indices:
        # Buscar hacia atrás la primera predicción positiva más cercana al evento.
        # Se considera hasta 100 pasos antes para no confundir con alertas previas.
        anticipacion = 0
        ventana = min(100, idx)
        for t in range(idx - 1, idx - ventana - 1, -1):
            if y_pred_bin[t] == 1.0:
                anticipacion = idx - t
                break   # tomamos el primer positivo más cercano al evento
        lead_times.append(anticipacion)

    lead_times = np.array(lead_times)
    return float(np.mean(lead_times)), float(np.median(lead_times))


def calcular_metricas_multiclase(y_true_idx, y_pred_probs, num_classes=4):
    """F1-macro para clasificación de causa."""
    y_pred_idx = np.argmax(y_pred_probs, axis=1)
    f1_per_class = []
    for c in range(num_classes):
        tp = np.sum((y_true_idx == c) & (y_pred_idx == c))
        fp = np.sum((y_true_idx != c) & (y_pred_idx == c))
        fn = np.sum((y_true_idx == c) & (y_pred_idx != c))
        p  = tp / (tp + fp + 1e-15)
        r  = tp / (tp + fn + 1e-15)
        f1_per_class.append(2 * p * r / (p + r + 1e-15))
    return float(np.mean(f1_per_class)), f1_per_class


# ==============================================================================
# EVALUACIÓN DE UN CONJUNTO (val o test)
# ==============================================================================

def _evaluar_conjunto(model, x, y):
    """Retorna predicciones y pérdida promedio para DetectionModel.
    Usa la misma BCE penalizada del modelo si tiene peso_falla definido."""
    preds = np.zeros(len(x))
    total_loss = 0.0
    peso = getattr(model, 'peso_falla', 1.0)
    for i in range(len(x)):
        y_p, _ = model.predecir(x[i])
        preds[i] = y_p
        epsilon = 1e-15
        y_p_c   = np.clip(y_p, epsilon, 1 - epsilon)
        total_loss += -(peso * y[i] * np.log(y_p_c) + (1 - y[i]) * np.log(1 - y_p_c))
    return preds, total_loss / len(x)


# ==============================================================================
# ENTRENAMIENTO: MODELO DE DETECCIÓN
# CORRECCIÓN: incluye validación por epoch
# ==============================================================================

def entrenar_deteccion(model, x_train, y_train, x_val, y_val,
                       epochs, learning_rate):
    train_losses = []
    val_losses   = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        idx_shuffle = np.random.permutation(len(x_train))
        x_sh = x_train[idx_shuffle]
        y_sh = y_train[idx_shuffle]

        for i in range(len(x_sh)):
            loss, _ = model.paso_entrenamiento(x_sh[i], y_sh[i], learning_rate)
            epoch_loss += loss

        train_losses.append(epoch_loss / len(x_train))

        # Pérdida de validación
        _, val_loss = _evaluar_conjunto(model, x_val, y_val)
        val_losses.append(val_loss)

        print(f"[Detección] Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_losses[-1]:.4f} | "
              f"Val Loss: {val_losses[-1]:.4f}")

    return train_losses, val_losses


# ==============================================================================
# ENTRENAMIENTO: MODELO DE CAUSA
# CORRECCIÓN: incluye validación por epoch
# ==============================================================================

def _evaluar_causa(model, x, y_cause):
    """Pérdida CCE promedio sobre el conjunto dado (solo muestras con causa > 0)."""
    mask = y_cause > 0
    if not np.any(mask):
        return 0.0
    x_c   = x[mask]
    y_idx = (y_cause[mask] - 1).astype(int)
    total = 0.0
    for i in range(len(x_c)):
        y_p, _ = model.predecir(x_c[i])
        y_true = np.zeros((model.num_classes, 1))
        y_true[y_idx[i]] = 1.0
        epsilon = 1e-15
        y_p_c   = np.clip(y_p, epsilon, 1 - epsilon)
        total  += -np.sum(y_true * np.log(y_p_c))
    return total / len(x_c)


def entrenar_causa(model, x_train, y_cause_train,
                   x_val, y_cause_val,
                   epochs, learning_rate):
    train_losses = []
    val_losses   = []

    mask_tr   = y_cause_train > 0
    x_tr_c    = x_train[mask_tr]
    y_tr_idx  = (y_cause_train[mask_tr] - 1).astype(int)

    for epoch in range(epochs):
        epoch_loss  = 0.0
        idx_shuffle = np.random.permutation(len(x_tr_c))
        x_sh  = x_tr_c[idx_shuffle]
        y_sh  = y_tr_idx[idx_shuffle]

        for i in range(len(x_sh)):
            loss, _ = model.paso_entrenamiento(x_sh[i], int(y_sh[i]), learning_rate)
            epoch_loss += loss

        train_losses.append(epoch_loss / len(x_sh) if len(x_sh) > 0 else 0.0)

        val_loss = _evaluar_causa(model, x_val, y_cause_val)
        val_losses.append(val_loss)

        print(f"[Causa]     Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_losses[-1]:.4f} | "
              f"Val Loss: {val_losses[-1]:.4f}")

    return train_losses, val_losses


# ==============================================================================
# ENTRENAMIENTO: MODELO DE PREDICCIÓN TEMPORAL
# CORRECCIÓN: incluye validación por epoch
# ==============================================================================

def _evaluar_prediccion(model, x, y):
    preds      = np.zeros(len(x))
    total_loss = 0.0
    for i in range(len(x)):
        y_p, _   = model.predecir(x[i])
        preds[i] = y_p
        total_loss += (y[i] - y_p) ** 2
    return preds, total_loss / len(x)


def entrenar_prediccion(model, x_train, y_train,
                        x_val, y_val,
                        epochs, learning_rate):
    train_losses = []
    val_losses   = []

    for epoch in range(epochs):
        epoch_loss  = 0.0
        idx_shuffle = np.random.permutation(len(x_train))
        x_sh = x_train[idx_shuffle]
        y_sh = y_train[idx_shuffle]

        for i in range(len(x_sh)):
            loss, _ = model.paso_entrenamiento(x_sh[i], y_sh[i], learning_rate)
            epoch_loss += loss

        train_losses.append(epoch_loss / len(x_train))

        _, val_loss = _evaluar_prediccion(model, x_val, y_val)
        val_losses.append(val_loss)

        print(f"[Predicción] Epoch {epoch+1}/{epochs} | "
              f"Train Loss (MSE): {train_losses[-1]:.6f} | "
              f"Val Loss (MSE): {val_losses[-1]:.6f}")

    return train_losses, val_losses


# ==============================================================================
#  imprime reporte de métricas
# ==============================================================================

def evaluar_sistema(detection_model, cause_model, prediction_model,
                    x_test, y_stop_test, y_cause_test, y_time_test,
                    max_time, threshold=0.5):
    print("\n" + "="*60)
    print("       EVALUACIÓN FINAL — CONJUNTO DE TEST")
    print("="*60)

    # ── Modelo de detección ────────────────────────────────────────
    det_preds = np.zeros(len(x_test))
    for i in range(len(x_test)):
        det_preds[i], _ = detection_model.predecir(x_test[i])

    acc, prec, rec, f1 = calcular_metricas_clasificacion(
        y_stop_test, det_preds, threshold
    )
    lead_mean, lead_median = calcular_tiempo_anticipacion(
        y_stop_test, det_preds, threshold
    )

    print("\n── Detección (binaria) ──")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}  ← detectar todos los eventos")
    print(f"  F1-score  : {f1:.4f}")
    print(f"  Tiempo anticipación (media)  : {lead_mean:.1f} pasos")
    print(f"  Tiempo anticipación (mediana): {lead_median:.1f} pasos")

    # ── Modelo de causa ───────────────────────────────────────────
    mask_cause = y_cause_test > 0
    if np.any(mask_cause):
        x_c     = x_test[mask_cause]
        y_c_idx = (y_cause_test[mask_cause] - 1).astype(int)
        cause_preds = np.zeros((len(x_c), cause_model.num_classes))
        for i in range(len(x_c)):
            p, _ = cause_model.predecir(x_c[i])
            cause_preds[i] = p.flatten()

        f1_macro, f1_per_class = calcular_metricas_multiclase(y_c_idx, cause_preds)
        print("\n── Clasificación de causa (multiclase) ──")
        print(f"  F1-macro : {f1_macro:.4f}")
        causas = ["falta_material", "desalineacion", "error_humano", "fallo_mecanico"]
        for j, nombre in enumerate(causas):
            print(f"  F1 {nombre:<20}: {f1_per_class[j]:.4f}")
    else:
        print("\n[!] Sin muestras de causa en el conjunto de test.")

    # ── Modelo de predicción temporal ─────────────────────────────
    time_preds = np.zeros(len(x_test))
    for i in range(len(x_test)):
        time_preds[i], _ = prediction_model.predecir(x_test[i])

    mae, rmse = calcular_metricas_regresion(y_time_test, time_preds, max_time)
    print("\n── Predicción temporal ──")
    print(f"  MAE  : {mae:.2f} pasos de tiempo")
    print(f"  RMSE : {rmse:.2f} pasos de tiempo")
    print("="*60 + "\n")

    return {
        'detection': {'accuracy': acc, 'precision': prec,
                      'recall': rec, 'f1': f1,
                      'lead_mean': lead_mean, 'lead_median': lead_median},
        'prediction': {'mae': mae, 'rmse': rmse}
    }
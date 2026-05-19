import numpy as np

# ========================================
# CONSTANTES
# ========================================

WINDOW_SIZE    = 20
N_FEATURES     = 4
RANDOM_SEED    = 42
SMOTE_NEIGHBORS = 3

# Ratio máximo de sobremuestreo: llevar minoría hasta 1:10 respecto a la mayoría,
# NO hasta igualar clases (evita patrones artificiales).
SMOTE_TARGET_RATIO = 0.10   # ~10% de muestras positivas tras SMOTE


# ========================================
# CARGA DE DATOS
# ========================================

def load_raw_data(file_path):
    data = np.genfromtxt(
        file_path,
        delimiter=',',
        skip_header=1,
        filling_values=np.nan
    )
    x_raw  = data[:, :4].astype(float)
    y_stop  = data[:, 4].astype(float)
    y_cause = data[:, 5].astype(float)
    return x_raw, y_stop, y_cause


# ========================================
# IMPUTACIÓN
# CORRECCIÓN: se calcula sobre x_train
# y se aplica a val/test para evitar leakage.
# ========================================

def compute_column_medians(x):
    medians = np.zeros(x.shape[1])
    for col in range(x.shape[1]):
        col_data = x[:, col]
        valid    = col_data[~np.isnan(col_data)]
        medians[col] = np.median(valid) if len(valid) > 0 else 0.0
    return medians


def impute_with_medians(x, medians):
    x_imp = x.copy()
    for col in range(x_imp.shape[1]):
        nan_mask = np.isnan(x_imp[:, col])
        x_imp[nan_mask, col] = medians[col]
    return x_imp


# ========================================
# CLIPPING DE OUTLIERS
# CORRECCIÓN: percentiles calculados solo
# sobre entrenamiento.
# ========================================

def compute_clip_bounds(x, lower_p=1, upper_p=99):
    bounds = np.zeros((x.shape[1], 2))
    for col in range(x.shape[1]):
        bounds[col, 0] = np.percentile(x[:, col], lower_p)
        bounds[col, 1] = np.percentile(x[:, col], upper_p)
    return bounds


def apply_clip(x, bounds):
    x_clipped = x.copy()
    for col in range(x_clipped.shape[1]):
        x_clipped[:, col] = np.clip(
            x_clipped[:, col], bounds[col, 0], bounds[col, 1]
        )
    return x_clipped


# ========================================
# NORMALIZACIÓN
# CORRECCIÓN: media y std calculadas solo
# sobre entrenamiento.
# ========================================

def compute_normalization_params(x):
    mean = np.mean(x, axis=0)
    std  = np.std(x,  axis=0)
    std[std == 0] = 1.0
    return mean, std


def normalize(x, mean, std):
    return (x - mean) / std


# ========================================
# SPLIT TEMPORAL — antes de cualquier
# transformación estadística
# ========================================

def temporal_split_raw(x, y_stop, y_cause,
                        train_ratio=0.70, val_ratio=0.15):
    n         = len(y_stop)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))

    return (
        x[:train_end],     x[train_end:val_end],  x[val_end:],
        y_stop[:train_end], y_stop[train_end:val_end], y_stop[val_end:],
        y_cause[:train_end], y_cause[train_end:val_end], y_cause[val_end:]
    )


# ========================================
# CONSTRUCCIÓN DE VENTANAS TEMPORALES
# ========================================

def build_windows(x, y_stop, y_cause, window_size=WINDOW_SIZE):
    n_samples  = x.shape[0] - window_size
    x_windows  = np.zeros((n_samples, window_size, x.shape[1]))
    y_stop_w   = np.zeros(n_samples)
    y_cause_w  = np.zeros(n_samples)

    for i in range(n_samples):
        x_windows[i] = x[i : i + window_size]
        y_stop_w[i]  = y_stop[i + window_size]
        y_cause_w[i] = y_cause[i + window_size]

    return x_windows, y_stop_w, y_cause_w


# ========================================
# ETIQUETA TEMPORAL: tiempo hasta la
# siguiente micro-parada (normalizado)
# ========================================

def build_time_to_next_stop(y_stop, window_size=WINDOW_SIZE):
    n           = len(y_stop)
    time_to_stop = np.full(n, np.nan)

    for i in range(n):
        if y_stop[i] == 1.0:
            time_to_stop[i] = 0.0
        else:
            for future in range(i + 1, n):
                if y_stop[future] == 1.0:
                    time_to_stop[i] = float(future - i)
                    break

    valid_mask = ~np.isnan(time_to_stop)
    valid_vals = time_to_stop[valid_mask]
    max_time   = np.max(valid_vals) if len(valid_vals) > 0 else 1.0

    time_norm  = np.where(valid_mask, time_to_stop / max_time, 0.0)
    windowed   = time_norm[window_size:]
    return windowed, max_time


# ========================================
# SMOTE SIMPLIFICADO — MODERADO
# CORRECCIÓN: sobremuestrear hasta
# SMOTE_TARGET_RATIO, no hasta 50/50.
# ========================================

def _euclidean_distance(a, b):
    diff = a.reshape(-1) - b.reshape(-1)
    return np.sqrt(np.dot(diff, diff))


def smote_oversample(x_windows, y_stop, y_cause, y_time,
                     seed=RANDOM_SEED, k=SMOTE_NEIGHBORS,
                     target_ratio=SMOTE_TARGET_RATIO):
    rng = np.random.default_rng(seed)

    minority_mask = y_stop == 1.0
    x_min         = x_windows[minority_mask]
    y_cause_min   = y_cause[minority_mask]
    y_time_min    = y_time[minority_mask]

    n_minority = x_min.shape[0]
    n_majority = int(np.sum(y_stop == 0.0))

    # Número de sintéticos necesarios para alcanzar target_ratio
    # target_ratio = (n_min + n_syn) / (n_maj + n_min + n_syn)
    # → n_syn = (target_ratio * (n_maj + n_min) - n_min) / (1 - target_ratio)
    n_desired  = int(
        (target_ratio * (n_majority + n_minority) - n_minority)
        / (1 - target_ratio)
    )
    n_synthetic = max(0, n_desired)

    if n_synthetic == 0 or n_minority < 2:
        return x_windows, y_stop, y_cause, y_time

    x_min_flat   = x_min.reshape(n_minority, -1)
    synthetic_x      = []
    synthetic_cause  = []
    synthetic_time   = []

    for _ in range(n_synthetic):
        idx         = rng.integers(0, n_minority)
        sample_flat = x_min_flat[idx]

        distances = np.array([
            _euclidean_distance(sample_flat, x_min_flat[j])
            for j in range(n_minority) if j != idx
        ])
        neighbor_indices = np.argsort(distances)[:k]
        neighbor_idx     = int(neighbor_indices[rng.integers(0, k)])
        if neighbor_idx >= idx:
            neighbor_idx += 1

        neighbor_flat  = x_min_flat[neighbor_idx]
        alpha          = rng.uniform(0, 1)
        new_flat       = sample_flat + alpha * (neighbor_flat - sample_flat)
        new_sample     = new_flat.reshape(x_min.shape[1], x_min.shape[2])

        synthetic_x.append(new_sample)
        synthetic_cause.append(y_cause_min[idx])
        synthetic_time.append(y_time_min[idx])

    synthetic_x     = np.array(synthetic_x)
    synthetic_cause = np.array(synthetic_cause)
    synthetic_time  = np.array(synthetic_time)
    synthetic_stop  = np.ones(n_synthetic)

    x_bal      = np.concatenate([x_windows, synthetic_x],     axis=0)
    y_stop_bal = np.concatenate([y_stop,    synthetic_stop],   axis=0)
    y_cause_bal = np.concatenate([y_cause,  synthetic_cause],  axis=0)
    y_time_bal = np.concatenate([y_time,   synthetic_time],   axis=0)

    shuffle_idx = rng.permutation(len(y_stop_bal))
    return (
        x_bal[shuffle_idx],
        y_stop_bal[shuffle_idx],
        y_cause_bal[shuffle_idx],
        y_time_bal[shuffle_idx]
    )


# ========================================
# PIPELINE COMPLETO
# CORRECCIÓN: split ANTES de calcular
# estadísticas de preprocesamiento.
# ========================================

def preprocess_pipeline(file_path):
    # 1. Cargar datos crudos
    x_raw, y_stop, y_cause = load_raw_data(file_path)

    # 2. Split temporal PRIMERO (sobre señal cruda)
    (x_tr_raw, x_val_raw, x_te_raw,
     y_stop_tr, y_stop_val, y_stop_te,
     y_cause_tr, y_cause_val, y_cause_te) = temporal_split_raw(
        x_raw, y_stop, y_cause
    )

    # 3. Estadísticas de imputación SOLO sobre train
    medians      = compute_column_medians(x_tr_raw)
    x_tr_imp     = impute_with_medians(x_tr_raw,  medians)
    x_val_imp    = impute_with_medians(x_val_raw, medians)
    x_te_imp     = impute_with_medians(x_te_raw,  medians)

    # 4. Clip SOLO calculado sobre train
    clip_bounds  = compute_clip_bounds(x_tr_imp)
    x_tr_clip    = apply_clip(x_tr_imp,  clip_bounds)
    x_val_clip   = apply_clip(x_val_imp, clip_bounds)
    x_te_clip    = apply_clip(x_te_imp,  clip_bounds)

    # 5. Normalización SOLO calculada sobre train
    mean, std    = compute_normalization_params(x_tr_clip)
    x_tr_norm    = normalize(x_tr_clip,  mean, std)
    x_val_norm   = normalize(x_val_clip, mean, std)
    x_te_norm    = normalize(x_te_clip,  mean, std)

    # 6. Ventanas temporales
    x_tr_w,  y_stop_tr_w,  y_cause_tr_w  = build_windows(x_tr_norm,  y_stop_tr,  y_cause_tr)
    x_val_w, y_stop_val_w, y_cause_val_w = build_windows(x_val_norm, y_stop_val, y_cause_val)
    x_te_w,  y_stop_te_w,  y_cause_te_w  = build_windows(x_te_norm,  y_stop_te,  y_cause_te)

    # 7. Etiqueta temporal (tiempo hasta próxima parada)
    y_time_tr_w,  max_time_tr  = build_time_to_next_stop(y_stop_tr,  WINDOW_SIZE)
    y_time_val_w, _            = build_time_to_next_stop(y_stop_val, WINDOW_SIZE)
    y_time_te_w,  _            = build_time_to_next_stop(y_stop_te,  WINDOW_SIZE)

    # Alinear longitudes
    for arr_list in [(x_tr_w, y_stop_tr_w, y_cause_tr_w, y_time_tr_w),
                     (x_val_w, y_stop_val_w, y_cause_val_w, y_time_val_w),
                     (x_te_w,  y_stop_te_w,  y_cause_te_w,  y_time_te_w)]:
        min_len = min(len(a) for a in arr_list)
        # recortar in-place via slicing asignado a variables locales
    min_tr  = min(len(x_tr_w),  len(y_time_tr_w))
    min_val = min(len(x_val_w), len(y_time_val_w))
    min_te  = min(len(x_te_w),  len(y_time_te_w))

    x_tr_w        = x_tr_w[:min_tr];        y_stop_tr_w  = y_stop_tr_w[:min_tr]
    y_cause_tr_w  = y_cause_tr_w[:min_tr];  y_time_tr_w  = y_time_tr_w[:min_tr]
    x_val_w       = x_val_w[:min_val];      y_stop_val_w = y_stop_val_w[:min_val]
    y_cause_val_w = y_cause_val_w[:min_val]; y_time_val_w = y_time_val_w[:min_val]
    x_te_w        = x_te_w[:min_te];        y_stop_te_w  = y_stop_te_w[:min_te]
    y_cause_te_w  = y_cause_te_w[:min_te];  y_time_te_w  = y_time_te_w[:min_te]

    # 8. SMOTE moderado SOLO sobre train
    (x_tr_bal, y_stop_tr_bal,
     y_cause_tr_bal, y_time_tr_bal) = smote_oversample(
        x_tr_w, y_stop_tr_w, y_cause_tr_w, y_time_tr_w
    )

    preprocessing_params = {
        'medians'    : medians,
        'clip_bounds': clip_bounds,
        'mean'       : mean,
        'std'        : std,
        'max_time'   : max_time_tr,
        'window_size': WINDOW_SIZE
    }

    print("=== Preprocesamiento completado ===")
    print(f"Train  : {x_tr_bal.shape[0]} muestras "
          f"(stops={int(y_stop_tr_bal.sum())}, "
          f"{y_stop_tr_bal.mean()*100:.1f}%)")
    print(f"Val    : {x_val_w.shape[0]} muestras "
          f"(stops={int(y_stop_val_w.sum())}, "
          f"{y_stop_val_w.mean()*100:.1f}%)")
    print(f"Test   : {x_te_w.shape[0]} muestras "
          f"(stops={int(y_stop_te_w.sum())}, "
          f"{y_stop_te_w.mean()*100:.1f}%)")

    return (
        x_tr_bal, x_val_w, x_te_w,
        y_stop_tr_bal,  y_stop_val_w,  y_stop_te_w,
        y_cause_tr_bal, y_cause_val_w, y_cause_te_w,
        y_time_tr_bal,  y_time_val_w,  y_time_te_w,
        preprocessing_params
    )
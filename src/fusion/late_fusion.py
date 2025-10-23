
import numpy as np

def quality_weight(conf_yolo: float, snr_db: float):
    alpha = np.clip(0.3 + 0.7*conf_yolo, 0.3, 1.0)
    beta  = np.clip(0.3 + 0.7*(snr_db/20.0), 0.0, 1.0)
    s = alpha + beta + 1e-9
    return alpha/s, beta/s

def fuse(p_vis: float, p_aud: float, conf_yolo: float = 0.5, snr_db: float = 10.0):
    a,b = quality_weight(conf_yolo, snr_db)
    return float(a*p_vis + b*p_aud)

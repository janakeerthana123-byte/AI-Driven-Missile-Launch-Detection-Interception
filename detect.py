"""
detect.py — Professional Radar Detection, Trajectory Prediction & Interception System
- CNN classification with confidence scores
- FFT-based real velocity extraction from Doppler data
- Kalman Filter tracking
- Multiple candidate trajectory generation
- Trajectory scoring (most probable path)
- Interception point calculation
- 4-level alert system
- Full audit logging
- Real-time folder watcher + single file mode
"""

import os
import time
import json
import logging
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from scipy.fft import fft, fftfreq

warnings.filterwarnings("ignore")

# =============================
# CONFIGURATION
# =============================

CONFIG = {
    "model_path":    r"C:\Users\sastra\Desktop\Missile detection\models\radar_classifier_final.pth",
    "scaler_path":   r"C:\Users\sastra\Desktop\Missile detection\models\scaler.pkl",
    "signal_length": 671,
    "num_classes":   4,
    "missile_confidence_threshold": 0.65,
    "watch_folder":  r"C:\Users\sastra\Desktop\Missile detection\incoming_signals",
    "log_path":      r"C:\Users\sastra\Desktop\Missile detection\logs",
    "detections_db": r"C:\Users\sastra\Desktop\Missile detection\logs\detections.jsonl",

    # Radar hardware parameters
    "radar_carrier_freq_hz": 10e9,   # 10 GHz X-band radar
    "radar_prf_hz":          1000,   # Pulse Repetition Frequency
    "speed_of_light":        3e8,

    # Trajectory prediction
    "num_trajectories":  7,
    "prediction_steps":  50,
    "dt":                0.1,

    # Interception
    "interceptor_speed":       600.0,
    "interceptor_origin":      (0.0, 0.0),
    "protected_zone_radius":   50.0,
}

LABEL_NAMES  = {0: "Car", 1: "Drone", 2: "Person", 3: "Missile"}
LABEL_COLORS = {0: "#2196F3", 1: "#4CAF50", 2: "#FF9800", 3: "#F44336"}

os.makedirs(CONFIG["log_path"],     exist_ok=True)
os.makedirs(CONFIG["watch_folder"], exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(CONFIG["log_path"],
                         f"detect_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        ),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# =============================
# STEP 1: CNN ARCHITECTURE
# Must match train.py exactly
# =============================

class RadarCNN(nn.Module):
    def __init__(self, signal_length, num_classes):
        super(RadarCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(16), nn.Dropout(0.3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =============================
# STEP 2: FFT VELOCITY EXTRACTOR
# Extracts real velocity from Doppler shift using physics formula:
#   velocity = (doppler_freq * speed_of_light) / (2 * carrier_freq)
# =============================

def extract_velocity_from_doppler(radar_matrix):
    fc  = CONFIG["radar_carrier_freq_hz"]
    prf = CONFIG["radar_prf_hz"]
    c   = CONFIG["speed_of_light"]

    mean_signal = np.mean(radar_matrix, axis=0)
    window      = np.hanning(len(mean_signal))
    windowed    = mean_signal * window

    N        = len(windowed)
    spectrum = np.abs(fft(windowed))[:N // 2]
    freqs    = fftfreq(N, d=1.0 / prf)[:N // 2]

    spectrum[0]  = 0  # remove DC component
    peak_idx     = np.argmax(spectrum)
    peak_freq    = freqs[peak_idx]

    radial_velocity = (peak_freq * c) / (2.0 * fc)

    az_rad   = np.radians(45.0)  # assumed azimuth — replace with real antenna angle
    vx       = radial_velocity * np.cos(az_rad)
    vy       = radial_velocity * np.sin(az_rad)
    speed_ms = abs(radial_velocity)

    log.info(f"  Doppler Peak : {peak_freq:.2f} Hz")
    log.info(f"  Velocity     : {radial_velocity:.2f} m/s  ({speed_ms*3.6:.1f} km/h)")
    log.info(f"  (vx, vy)     : ({vx:.2f}, {vy:.2f}) m/s")

    return {
        "radial_velocity_ms": round(radial_velocity, 2),
        "speed_ms":           round(speed_ms, 2),
        "speed_kmh":          round(speed_ms * 3.6, 1),
        "vx":                 round(vx, 2),
        "vy":                 round(vy, 2),
        "peak_doppler_hz":    round(float(peak_freq), 2),
    }


# =============================
# STEP 3: KALMAN FILTER TRACKER
# State: [x, y, vx, vy]
# =============================

class KalmanTracker:
    def __init__(self, dt=0.1):
        self.dt = dt
        self.F  = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], dtype=np.float64)
        self.H  = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float64)
        self.Q  = np.eye(4) * 0.1
        self.R  = np.eye(2) * 2.0
        self.x  = np.zeros((4, 1))
        self.P  = np.eye(4) * 500
        self.initialized   = False
        self.track_history = []

    def update(self, mx, my):
        z = np.array([[mx], [my]])
        if not self.initialized:
            self.x = np.array([[mx],[my],[0.0],[0.0]])
            self.initialized = True
            self.track_history.append([mx, my])
            return self.x[:2].flatten()
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q
        S      = self.H @ P_pred @ self.H.T + self.R
        K      = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ (z - self.H @ x_pred)
        self.P = (np.eye(4) - K @ self.H) @ P_pred
        self.track_history.append(self.x[:2].flatten().tolist())
        return self.x[:2].flatten()

    def get_state(self):
        return {k: float(v) for k, v in zip(["x","y","vx","vy"], self.x.flatten())}

    def get_speed(self):
        return float(np.sqrt(self.x[2]**2 + self.x[3]**2))


# =============================
# STEP 4: MULTIPLE TRAJECTORY GENERATOR
# Generates 7 candidate trajectories with different maneuver profiles
# =============================

def generate_candidate_trajectories(x0, y0, vx0, vy0, steps, dt, n):
    maneuvers = [
        {"ax":  0.0, "ay":  0.0, "name": "Straight"},
        {"ax": -5.0, "ay":  0.0, "name": "Left Turn"},
        {"ax":  5.0, "ay":  0.0, "name": "Right Turn"},
        {"ax":  0.0, "ay":  5.0, "name": "Pull Up"},
        {"ax":  0.0, "ay": -5.0, "name": "Dive"},
        {"ax": -3.0, "ay":  3.0, "name": "Left + Climb"},
        {"ax":  3.0, "ay": -3.0, "name": "Right + Dive"},
    ]
    trajectories = []
    for profile in maneuvers[:n]:
        traj = []
        x, y, vx, vy = x0, y0, vx0, vy0
        ax, ay = profile["ax"], profile["ay"]
        for _ in range(steps):
            x  += vx * dt + 0.5 * ax * dt**2
            y  += vy * dt + 0.5 * ay * dt**2
            vx += ax * dt
            vy += ay * dt
            traj.append([x, y])
        trajectories.append({"name": profile["name"], "points": traj, "ax": ax, "ay": ay})
    return trajectories


# =============================
# STEP 5: TRAJECTORY SCORER
# Ranks trajectories by physical probability
# Straight paths score highest, sharp maneuvers score lower
# =============================

def score_trajectories(trajectories, vx0, vy0):
    scored = []
    for traj in trajectories:
        ax, ay          = traj["ax"], traj["ay"]
        maneuver_cost   = np.sqrt(ax**2 + ay**2) * 0.1
        init_heading    = np.arctan2(vy0, vx0) if (vx0 or vy0) else 0
        traj_heading    = np.arctan2(ay, ax)   if (ax or ay)   else init_heading
        heading_cost    = abs(init_heading - traj_heading) * 0.05
        score           = 1.0 / (1.0 + maneuver_cost + heading_cost)
        scored.append({**traj, "score": round(score, 4)})

    scored.sort(key=lambda t: t["score"], reverse=True)
    log.info("Trajectory scores:")
    for t in scored:
        log.info(f"  {t['name']:20s} score={t['score']:.4f}")
    return scored


# =============================
# STEP 6: INTERCEPTION POINT CALCULATOR
# Finds earliest point where interceptor can meet the missile
# =============================

def calculate_interception(best_traj, interceptor_origin, interceptor_speed, dt):
    ix, iy = interceptor_origin
    for step, (mx, my) in enumerate(best_traj["points"]):
        t_missile     = (step + 1) * dt
        dist          = np.sqrt((mx - ix)**2 + (my - iy)**2)
        t_interceptor = dist / interceptor_speed if interceptor_speed > 0 else float("inf")
        if t_interceptor <= t_missile:
            log.info(f"  Intercept @ ({mx:.1f}, {my:.1f}) in {t_missile:.2f}s, dist={dist:.1f}m")
            return {"found": True, "x": round(mx,2), "y": round(my,2),
                    "time_to_intercept": round(t_missile,2), "distance_m": round(dist,2), "step": step}
    log.warning("  No interception window found.")
    return {"found": False, "x": None, "y": None, "time_to_intercept": None, "distance_m": None, "step": None}


# =============================
# STEP 7: DETECTION RESULT
# =============================

@dataclass
class DetectionResult:
    timestamp:         str
    source_file:       str
    predicted_class:   str
    class_id:          int
    confidence:        float
    all_probabilities: dict
    is_threat:         bool
    alert_level:       str
    velocity_data:     dict
    track_history:     list
    candidate_trajs:   list
    best_trajectory:   dict
    interception:      dict


def get_alert_level(class_id, confidence):
    if class_id != 3: return "CLEAR"
    if confidence >= 0.90: return "CRITICAL"
    if confidence >= 0.75: return "WARNING"
    if confidence >= CONFIG["missile_confidence_threshold"]: return "CAUTION"
    return "CLEAR"


# =============================
# STEP 8: MODEL LOADER
# =============================

def load_model(device):
    model = RadarCNN(CONFIG["signal_length"], CONFIG["num_classes"]).to(device)
    model.load_state_dict(torch.load(CONFIG["model_path"], map_location=device))
    model.eval()
    scaler = joblib.load(CONFIG["scaler_path"])
    log.info("Model and scaler loaded.")
    return model, scaler


# =============================
# STEP 9: PREPROCESSOR
# =============================

def load_and_preprocess(file_path, scaler):
    df           = pd.read_csv(file_path, header=None)
    radar_matrix = df.values.astype(np.float32)
    signal       = radar_matrix.flatten()
    if len(signal) < CONFIG["signal_length"]:
        signal = np.pad(signal, (0, CONFIG["signal_length"] - len(signal)))
    else:
        signal = signal[:CONFIG["signal_length"]]
    signal_scaled = scaler.transform(signal.reshape(1, -1))
    tensor        = torch.tensor(signal_scaled, dtype=torch.float32).unsqueeze(1)
    return tensor, radar_matrix


def extract_radar_positions(radar_matrix):
    return [(float(i), float(np.argmax(np.abs(row)))) for i, row in enumerate(radar_matrix)]


# =============================
# STEP 10: FULL DETECTION PIPELINE
# =============================

def detect(file_path, model, scaler, device, tracker):
    tensor, radar_matrix = load_and_preprocess(file_path, scaler)

    with torch.no_grad():
        probs = torch.softmax(model(tensor.to(device)), dim=1).cpu().numpy()[0]

    class_id   = int(np.argmax(probs))
    confidence = float(probs[class_id])
    all_probs  = {LABEL_NAMES[i]: round(float(probs[i]), 4) for i in range(CONFIG["num_classes"])}
    is_threat  = class_id == 3 and confidence >= CONFIG["missile_confidence_threshold"]

    log.info(f"\nDetected: {LABEL_NAMES[class_id]} ({confidence*100:.1f}%)")

    velocity_data = extract_velocity_from_doppler(radar_matrix)

    for t, r in extract_radar_positions(radar_matrix):
        tracker.update(t, r)

    state = tracker.get_state()
    vx0   = velocity_data["vx"] if abs(velocity_data["vx"]) > 0.01 else state["vx"]
    vy0   = velocity_data["vy"] if abs(velocity_data["vy"]) > 0.01 else state["vy"]

    candidate_trajs = []
    best_trajectory = {}
    interception    = {"found": False}
    scored_trajs    = []

    if is_threat:
        log.info("Missile — generating trajectories...")
        candidate_trajs = generate_candidate_trajectories(
            state["x"], state["y"], vx0, vy0,
            CONFIG["prediction_steps"], CONFIG["dt"], CONFIG["num_trajectories"]
        )
        scored_trajs    = score_trajectories(candidate_trajs, vx0, vy0)
        best_trajectory = scored_trajs[0]
        interception    = calculate_interception(
            best_trajectory, CONFIG["interceptor_origin"],
            CONFIG["interceptor_speed"], CONFIG["dt"]
        )

    return DetectionResult(
        timestamp=datetime.now().isoformat(),
        source_file=os.path.basename(file_path),
        predicted_class=LABEL_NAMES[class_id],
        class_id=class_id,
        confidence=confidence,
        all_probabilities=all_probs,
        is_threat=is_threat,
        alert_level=get_alert_level(class_id, confidence),
        velocity_data=velocity_data,
        track_history=tracker.track_history[-30:],
        candidate_trajs=[{"name": t["name"], "points": t["points"][:20], "score": t.get("score", 0)}
                         for t in scored_trajs],
        best_trajectory=best_trajectory,
        interception=interception,
    ), radar_matrix


# =============================
# STEP 11: ALERT SYSTEM
# =============================

def trigger_alert(result):
    border = {"CRITICAL": "🔴🔴🔴 CRITICAL ALERT 🔴🔴🔴",
               "WARNING":  "🟠🟠  WARNING        🟠🟠",
               "CAUTION":  "🟡   CAUTION         🟡",
               "CLEAR":    "🟢   CLEAR           🟢"}[result.alert_level]

    log.info(f"\n{'='*55}")
    log.info(border)
    log.info(f"  Class      : {result.predicted_class}")
    log.info(f"  Confidence : {result.confidence*100:.1f}%")
    log.info(f"  Speed      : {result.velocity_data.get('speed_ms',0):.1f} m/s  "
             f"({result.velocity_data.get('speed_kmh',0):.1f} km/h)")
    log.info(f"  Probs      : {result.all_probabilities}")
    if result.is_threat:
        log.info(f"  Best Path  : {result.best_trajectory.get('name','N/A')}")
        ic = result.interception
        if ic.get("found"):
            log.info(f"  INTERCEPT @ ({ic['x']}, {ic['y']}) in {ic['time_to_intercept']}s")
        else:
            log.warning("  NO INTERCEPTION WINDOW FOUND")
    log.info(f"{'='*55}\n")

    entry = {"timestamp": result.timestamp, "file": result.source_file,
             "class": result.predicted_class, "confidence": result.confidence,
             "alert": result.alert_level, "velocity": result.velocity_data,
             "interception": result.interception,
             "best_traj": result.best_trajectory.get("name", "N/A")}
    with open(CONFIG["detections_db"], "a") as f:
        f.write(json.dumps(entry) + "\n")


# =============================
# STEP 12: VISUALIZATION DASHBOARD
# Military-grade dark tactical display
# Trajectory shown ONLY for missile detections
# =============================

# =============================
# STEP 12: VISUALIZATION DASHBOARD
# Military-grade aesthetic — dark tactical display
# Trajectory panel only shown for missile detections
# =============================

def _style_ax(ax, title="", xlabel="", ylabel="", grid=True):
    """Apply consistent dark military styling to an axes."""
    ax.set_facecolor("#050a0f")
    ax.tick_params(colors="#3a7ca5", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor("#1a3a5c")
        sp.set_linewidth(0.8)
    if title:
        ax.set_title(title, color="#7ab8d4", fontsize=10,
                     fontfamily="monospace", pad=6, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, color="#3a7ca5", fontsize=8, fontfamily="monospace")
    if ylabel:
        ax.set_ylabel(ylabel, color="#3a7ca5", fontsize=8, fontfamily="monospace")
    if grid:
        ax.grid(color="#0d2137", linewidth=0.5, linestyle="--", alpha=0.7)
        ax.set_axisbelow(True)


def _draw_scan_lines(ax):
    """Add subtle horizontal scan lines for CRT radar effect."""
    ylim = ax.get_ylim()
    for y in np.linspace(ylim[0], ylim[1], 40):
        ax.axhline(y, color="#001a2e", linewidth=0.3, alpha=0.4, zorder=0)


def _draw_border(ax, color="#1a3a5c", linewidth=1.5):
    """Draw a glowing border around the axes."""
    for sp in ax.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(linewidth)


def visualize(result, radar_matrix):
    # ── Layout: missile gets 2-row layout; others get compact 1-row ──
    is_missile = result.is_threat

    BG        = "#020810"
    GRID_COL  = "#0a1828"
    ACCENT    = "#00d4ff"
    DIM       = "#2a4a6a"
    MONO      = "monospace"

    alert_palette = {
        "CRITICAL": {"fg": "#ff2233", "glow": "#ff000055", "label": "⬛ CRITICAL THREAT"},
        "WARNING":  {"fg": "#ff8800", "glow": "#ff880044", "label": "⬛ WARNING"},
        "CAUTION":  {"fg": "#ffe000", "glow": "#ffe00033", "label": "⬛ CAUTION"},
        "CLEAR":    {"fg": "#00ff88", "glow": "#00ff8822", "label": "⬛ CLEAR"},
    }
    ap        = alert_palette[result.alert_level]
    obj_color = LABEL_COLORS.get(result.class_id, "#ffffff")

    # Figure size — taller for missile (adds trajectory row)
    fig_h = 11 if is_missile else 7
    fig   = plt.figure(figsize=(20, fig_h), facecolor=BG)
    fig.patch.set_facecolor(BG)

    if is_missile:
        # 2-row layout: top = heatmap + confidence + info; bottom = full-width trajectory
        gs = gridspec.GridSpec(2, 3, figure=fig,
                               hspace=0.38, wspace=0.30,
                               left=0.04, right=0.97, top=0.91, bottom=0.06)
        ax_heat = fig.add_subplot(gs[0, 0:2])
        ax_conf = fig.add_subplot(gs[0, 2])
        ax_traj = fig.add_subplot(gs[1, 0:3])   # full width bottom
    else:
        # 1-row layout: heatmap + confidence + info only
        gs = gridspec.GridSpec(1, 3, figure=fig,
                               hspace=0.3, wspace=0.30,
                               left=0.04, right=0.97, top=0.88, bottom=0.10)
        ax_heat = fig.add_subplot(gs[0, 0:2])
        ax_conf = fig.add_subplot(gs[0, 2])
        ax_traj = None

    # ── TOP HEADER BAR ─────────────────────────────────────────────
    header_text = (
        f"◈  RADAR THREAT DETECTION SYSTEM  ◈"
        f"          {result.timestamp[0:10]}  {result.timestamp[11:19]}"
        f"          FILE: {result.source_file}"
    )
    fig.text(0.5, 0.975, header_text,
             ha="center", va="top", color=ACCENT,
             fontsize=9, fontfamily=MONO, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#001020",
                       edgecolor="#1a3a5c", linewidth=1.0))

    # ── ALERT BANNER ───────────────────────────────────────────────
    banner_y = 0.945 if is_missile else 0.945
    fig.text(0.5, banner_y,
             f"  {ap['label']}  ·  {result.predicted_class.upper()}  "
             f"·  CONFIDENCE: {result.confidence*100:.1f}%  "
             f"·  SPEED: {result.velocity_data.get('speed_ms',0):.1f} m/s  "
             f"({result.velocity_data.get('speed_kmh',0):.0f} km/h)  ",
             ha="center", va="top", color=ap["fg"],
             fontsize=10, fontfamily=MONO, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#020810",
                       edgecolor=ap["fg"], linewidth=2.0))

    # ══════════════════════════════════════════════════════
    # PANEL 1: RADAR DOPPLER HEATMAP
    # ══════════════════════════════════════════════════════
    im = ax_heat.imshow(radar_matrix, cmap="plasma", aspect="auto",
                        interpolation="bilinear")
    _style_ax(ax_heat, title="[ DOPPLER RANGE-TIME MAP ]",
              xlabel="DOPPLER FREQUENCY BIN", ylabel="TIME WINDOW", grid=False)
    _draw_border(ax_heat, color=DIM)

    # Colorbar with military styling
    cbar = plt.colorbar(im, ax=ax_heat, fraction=0.025, pad=0.01)
    cbar.ax.tick_params(colors="#3a7ca5", labelsize=7)
    cbar.outline.set_edgecolor("#1a3a5c")
    cbar.set_label("Signal Intensity", color="#3a7ca5", fontsize=7, fontfamily=MONO)

    # Overlay scan line effect
    for y in np.linspace(0, radar_matrix.shape[0], 30):
        ax_heat.axhline(y, color="#000510", linewidth=0.4, alpha=0.35, zorder=2)

    # Mark peak energy row
    peak_row = int(np.argmax(np.max(np.abs(radar_matrix), axis=1)))
    ax_heat.axhline(peak_row, color=ap["fg"], linewidth=1.0,
                    linestyle="--", alpha=0.7, zorder=3, label=f"Peak @ row {peak_row}")
    ax_heat.legend(facecolor="#020810", labelcolor=ap["fg"],
                   fontsize=7, loc="upper right", framealpha=0.8,
                   edgecolor="#1a3a5c")

    # ══════════════════════════════════════════════════════
    # PANEL 2: CLASSIFICATION CONFIDENCE
    # ══════════════════════════════════════════════════════
    classes    = list(result.all_probabilities.keys())
    probs      = list(result.all_probabilities.values())
    bar_colors = [LABEL_COLORS[i] for i in range(len(classes))]

    # Horizontal bars with glow effect for detected class
    bars = ax_conf.barh(classes, probs, color=bar_colors,
                        alpha=0.75, height=0.55, zorder=3)

    # Highlight detected class bar with brighter color + edge
    detected_bar = bars[result.class_id]
    detected_bar.set_alpha(1.0)
    detected_bar.set_edgecolor(obj_color)
    detected_bar.set_linewidth(1.5)

    # Add a dim background bar (track style)
    ax_conf.barh(classes, [1.0]*len(classes), color="#0a1828",
                 height=0.55, zorder=1)

    # Probability labels
    for bar, prob, cls in zip(bars, probs, classes):
        ax_conf.text(min(prob + 0.02, 0.97),
                     bar.get_y() + bar.get_height()/2,
                     f"{prob*100:.1f}%",
                     va="center", color="white" if prob > 0.05 else DIM,
                     fontsize=8, fontfamily=MONO, fontweight="bold", zorder=5)

    # Threshold line
    ax_conf.axvline(CONFIG["missile_confidence_threshold"], color="#ff4444",
                    linewidth=0.8, linestyle=":", alpha=0.6, zorder=4)
    ax_conf.text(CONFIG["missile_confidence_threshold"] + 0.01, -0.45,
                 f"THREAT\nTHRESH", color="#ff4444",
                 fontsize=6, fontfamily=MONO, va="bottom")

    ax_conf.set_xlim(0, 1.05)
    _style_ax(ax_conf, title="[ CLASSIFICATION SCORES ]",
              xlabel="PROBABILITY", grid=False)
    ax_conf.tick_params(axis="y", colors="white", labelsize=9)
    ax_conf.set_facecolor("#050a0f")
    _draw_border(ax_conf, color=DIM)

    # ══════════════════════════════════════════════════════
    # PANEL 3: TRAJECTORY (MISSILE ONLY)
    # ══════════════════════════════════════════════════════
    if is_missile and ax_traj is not None:
        _style_ax(ax_traj, title="[ THREAT TRAJECTORY ANALYSIS & INTERCEPTION SOLUTION ]",
                  xlabel="X POSITION (m)", ylabel="Y POSITION (m)", grid=True)
        ax_traj.grid(color="#071828", linewidth=0.6, linestyle="--", alpha=0.9)
        _draw_border(ax_traj, color=ap["fg"], linewidth=1.5)
        _draw_scan_lines(ax_traj)

        # Candidate trajectories (dimmed)
        palette = ["#ff6b6b","#ffb347","#87ceeb","#90ee90",
                   "#dda0dd","#f0e68c","#b0c4de"]
        for i, traj in enumerate(result.candidate_trajs):
            pts = np.array(traj["points"])
            if not len(pts): continue
            sc  = traj["score"]
            col = palette[i % len(palette)]
            ax_traj.plot(pts[:,0], pts[:,1], "--",
                         color=col, linewidth=0.8 + sc*1.5,
                         alpha=0.15 + sc*0.35, zorder=2,
                         label=f"{traj['name']} [{sc:.2f}]")

        # Best trajectory — bright solid line
        bt = result.best_trajectory
        if bt.get("points"):
            bp     = np.array(bt["points"])
            bname  = bt.get("name","Best")
            bscore = bt.get("score", 0)

            # Glow effect — draw 3 times with decreasing width and alpha
            for lw, al in [(6, 0.08), (3.5, 0.18), (2.0, 0.95)]:
                ax_traj.plot(bp[:,0], bp[:,1], "-",
                             color=ap["fg"], linewidth=lw, alpha=al, zorder=4)

            # Uncertainty envelope
            spread = np.linspace(0, 20, len(bp))
            ax_traj.fill_between(bp[:,0], bp[:,1]-spread, bp[:,1]+spread,
                                 color=ap["fg"], alpha=0.06, zorder=3,
                                 label="Uncertainty Envelope")

            # Direction arrow on best trajectory midpoint
            mid = len(bp) // 2
            if mid > 0:
                dx = bp[mid,0] - bp[mid-1,0]
                dy = bp[mid,1] - bp[mid-1,1]
                ax_traj.annotate("", xy=(bp[mid,0], bp[mid,1]),
                                 xytext=(bp[mid-1,0], bp[mid-1,1]),
                                 arrowprops=dict(arrowstyle="-|>", color=ap["fg"],
                                                 lw=1.5, mutation_scale=15))

        # Observed track (Kalman smoothed)
        if result.track_history:
            hist = np.array(result.track_history)
            # Glow
            ax_traj.plot(hist[:,0], hist[:,1], "-",
                         color=ACCENT, linewidth=5, alpha=0.08, zorder=5)
            ax_traj.plot(hist[:,0], hist[:,1], "o-",
                         color=ACCENT, linewidth=1.8, markersize=3,
                         alpha=0.9, zorder=6, label="Observed Track (Kalman)")
            # First detection marker
            ax_traj.scatter(hist[0,0], hist[0,1], s=120,
                            color="white", marker="D", zorder=7,
                            label="First Detection")
            # Current position pulsing marker
            ax_traj.scatter(hist[-1,0], hist[-1,1], s=200,
                            color=ap["fg"], marker="*", zorder=8,
                            edgecolors="white", linewidths=0.8,
                            label="Current Position")

        # Interceptor base
        ox, oy = CONFIG["interceptor_origin"]
        ax_traj.scatter(ox, oy, s=200, color="#00bfff",
                        marker="^", zorder=9, edgecolors="white",
                        linewidths=0.8, label="Interceptor Base")
        ax_traj.annotate("  INTERCEPTOR\n  BASE", xy=(ox, oy),
                         color="#00bfff", fontsize=7,
                         fontfamily=MONO, fontweight="bold",
                         xytext=(5, 8), textcoords="offset points")

        # Interception point
        ic = result.interception
        if ic.get("found"):
            ix_, iy_ = ic["x"], ic["y"]
            # Large pulsing X marker
            for s, al in [(600, 0.15), (300, 0.35), (150, 1.0)]:
                ax_traj.scatter(ix_, iy_, s=s, color="#00ff88",
                                marker="X", zorder=10, alpha=al)
            ax_traj.annotate(
                f"  ✦ INTERCEPT SOLUTION\n"
                f"  T + {ic['time_to_intercept']:.2f}s\n"
                f"  DIST: {ic['distance_m']:.0f} m",
                xy=(ix_, iy_), color="#00ff88",
                fontsize=8, fontfamily=MONO, fontweight="bold",
                xytext=(12, -20), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#001a10",
                          edgecolor="#00ff88", linewidth=1.0),
                arrowprops=dict(arrowstyle="-", color="#00ff88", lw=0.8)
            )

            # Draw interceptor path to intercept point
            ax_traj.plot([ox, ix_], [oy, iy_], ":",
                         color="#00bfff", linewidth=1.2, alpha=0.6,
                         zorder=7, label="Interceptor Path")

        # Protected zone circle
        zone_circle = plt.Circle(CONFIG["interceptor_origin"],
                                 CONFIG["protected_zone_radius"],
                                 color="#00bfff", fill=False,
                                 linewidth=0.8, linestyle="--",
                                 alpha=0.3, zorder=3)
        ax_traj.add_patch(zone_circle)
        ax_traj.text(ox + CONFIG["protected_zone_radius"] * 0.7,
                     oy + CONFIG["protected_zone_radius"] * 0.7,
                     "PROTECTED\nZONE", color="#00bfff",
                     fontsize=6, fontfamily=MONO, alpha=0.5)

        # Legend — compact military style
        leg = ax_traj.legend(facecolor="#020810", labelcolor="#8ab8d4",
                             fontsize=7, loc="upper right",
                             framealpha=0.9, edgecolor="#1a3a5c",
                             ncol=2, prop={"family": MONO, "size": 7})

    # ── NO TRAJECTORY PANEL FOR NON-MISSILES ──────────────
    # Just show a status note in the figure
    if not is_missile:
        fig.text(0.5, 0.04,
                 f"[ TRAJECTORY ANALYSIS NOT APPLICABLE — OBJECT CLASSIFIED AS {result.predicted_class.upper()} ]",
                 ha="center", color=DIM, fontsize=8, fontfamily=MONO)

    # ── BOTTOM STATUS BAR ──────────────────────────────────
    vd = result.velocity_data
    ic = result.interception
    status_parts = [
        f"DOPPLER: {vd.get('peak_doppler_hz',0):.1f} Hz",
        f"Vx: {vd.get('vx',0):.1f} m/s",
        f"Vy: {vd.get('vy',0):.1f} m/s",
    ]
    if is_missile:
        status_parts += [
            f"BEST PATH: {result.best_trajectory.get('name','—')}",
            f"INTERCEPT: {'YES @ ' + str(ic.get('time_to_intercept','')) + 's' if ic.get('found') else 'NO WINDOW'}",
        ]
    status_parts.append(f"ALERT: {result.alert_level}")

    fig.text(0.5, 0.01, "   |   ".join(status_parts),
             ha="center", color="#2a5a7a",
             fontsize=7.5, fontfamily=MONO,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#010810",
                       edgecolor="#1a3a5c", linewidth=0.8))

    # ── SAVE & SHOW ────────────────────────────────────────
    out = os.path.join(CONFIG["log_path"],
                       f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plt.savefig(out, dpi=160, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.show()
    log.info(f"Dashboard saved → {out}")

# =============================
# STEP 13: REAL-TIME FOLDER WATCHER
# =============================

def watch_folder(model, scaler, device):
    log.info(f"Watching: {CONFIG['watch_folder']}")
    log.info("Drop CSV files into the folder. Ctrl+C to stop.\n")
    seen    = set()
    tracker = KalmanTracker(dt=CONFIG["dt"])
    while True:
        try:
            for fpath in Path(CONFIG["watch_folder"]).glob("*.csv"):
                if str(fpath) not in seen:
                    seen.add(str(fpath))
                    log.info(f"New signal: {fpath.name}")
                    result, radar_matrix = detect(str(fpath), model, scaler, device, tracker)
                    trigger_alert(result)
                    visualize(result, radar_matrix)
            time.sleep(1)
        except KeyboardInterrupt:
            log.info("Watcher stopped.")
            break


# =============================
# STEP 14: SINGLE FILE MODE
# =============================

def detect_single_file(file_path, model, scaler, device):
    tracker = KalmanTracker(dt=CONFIG["dt"])
    result, radar_matrix = detect(file_path, model, scaler, device, tracker)
    trigger_alert(result)
    visualize(result, radar_matrix)
    return result


# =============================
# MAIN
# =============================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")
    model, scaler = load_model(device)

    print("\n" + "="*40)
    print("  RADAR DETECTION SYSTEM")
    print("="*40)
    print("  1 — Single file detection")
    print("  2 — Real-time folder watcher")
    print("="*40)
    mode = input("\nSelect mode (1 or 2): ").strip()

    if mode == "1":
        fp = input("Enter radar CSV file path: ").strip().strip('"')
        detect_single_file(fp, model, scaler, device)
    elif mode == "2":
        watch_folder(model, scaler, device)
    else:
        log.error("Invalid mode.")
"""
app.py — Advanced Radar Threat Detection System v2.0
Run: python app.py  → opens browser at http://localhost:8000
"""
import os,json,logging,warnings,threading,webbrowser,io,math,random
import numpy as np,pandas as pd
import torch,torch.nn as nn,joblib
from datetime import datetime
from scipy.fft import fft,fftfreq
from scipy.signal import find_peaks
from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,format="%(asctime)s [%(levelname)s] %(message)s")
log=logging.getLogger(__name__)

BASE=r"C:\Users\janak\Downloads\Missile Detection"
CONFIG={
    "model_path":   BASE+r"\models\radar_classifier_final.pth",
    "scaler_path":  BASE+r"\models\scaler.pkl",
    "signal_length":671,"num_classes":4,
    "missile_threshold":0.65,
    "fc":10e9,
    "prf":1000,
    "c":3e8,
    "range_res":1.0,
    "dt":0.1,
    "pred_steps":40,
    "interceptor_speed":650.0,
    "interceptor_origin":[0.0,0.0],
    "log_path":BASE+r"\logs",
    "detections_db":BASE+r"\logs\detections.jsonl",
}
LABELS={0:"Car",1:"Drone",2:"Person",3:"Missile"}
os.makedirs(CONFIG["log_path"],exist_ok=True)

# ── MODEL ────────────────────────────────────────────────────────
class RadarCNN(nn.Module):
    def __init__(self,sl,nc):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv1d(1,32,7,padding=3),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),nn.Dropout(0.2),
            nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),nn.Dropout(0.2),
            nn.Conv1d(64,128,3,padding=1),nn.BatchNorm1d(128),nn.ReLU(),nn.AdaptiveAvgPool1d(16),nn.Dropout(0.3),
        )
        self.classifier=nn.Sequential(
            nn.Flatten(),nn.Linear(128*16,256),nn.ReLU(),nn.Dropout(0.4),
            nn.Linear(256,64),nn.ReLU(),nn.Linear(64,nc),
        )
    def forward(self,x):return self.classifier(self.features(x))

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model,scaler=None,None

def load_model():
    global model,scaler
    try:
        model=RadarCNN(CONFIG["signal_length"],CONFIG["num_classes"]).to(device)
        model.load_state_dict(torch.load(CONFIG["model_path"],map_location=device))
        model.eval()
        scaler=joblib.load(CONFIG["scaler_path"])
        log.info(f"Model ready on {device}")
    except Exception as e:
        log.error(f"Model load failed: {e}")

# ── PHYSICS ANALYSIS ─────────────────────────────────────────────
def analyse_signal(radar_matrix):
    fc=CONFIG["fc"]; prf=CONFIG["prf"]; c=CONFIG["c"]; rr=CONFIG["range_res"]
    rows,cols=radar_matrix.shape
    N=cols

    freqs=fftfreq(N,d=1.0/prf)[:N//2]
    all_spec=np.array([np.abs(fft(row*np.hanning(N)))[:N//2] for row in radar_matrix])
    mean_spec=np.mean(all_spec,axis=0); mean_spec[0]=0

    peaks,_=find_peaks(mean_spec,height=np.max(mean_spec)*0.08,distance=2)
    top=peaks[np.argmax(mean_spec[peaks])] if len(peaks) else np.argmax(mean_spec)
    peak_fd=float(freqs[top])
    peak_pwr=float(mean_spec[top])
    noise=float(np.percentile(mean_spec,15))+1e-12
    snr_db=round(10*math.log10(peak_pwr/noise),2)

    # Energy-weighted spectral centroid — varies per file's unique spectral shape
    valid_bins = freqs > 2.0                       # exclude near-DC
    if np.any(valid_bins):
        wf  = freqs[valid_bins]
        wp  = mean_spec[valid_bins] ** 2           # energy weighting
        centroid_fd = float(np.sum(wf * wp) / (np.sum(wp) + 1e-12))
        # Blend: peak gives dominant tone, centroid captures file-specific spread
        blended_fd = np.sign(peak_fd if peak_fd != 0 else centroid_fd) * \
                     (0.65 * abs(peak_fd) + 0.35 * abs(centroid_fd))
    else:
        blended_fd = peak_fd
    radial_v=(blended_fd*c)/(2.0*fc)
    speed_ms=round(abs(radial_v),3)
    speed_kmh=round(speed_ms*3.6,2)
    speed_knots=round(speed_ms*1.944,2)

    row_e=np.sum(np.abs(radar_matrix)**2,axis=1)
    peak_bin=int(np.argmax(row_e))
    range_m=round(peak_bin*rr,2)

    peak_rcs=round(float(np.max(row_e))*(max(range_m,1.0)**4)*1e-10,4)

    h=rows//2
    if h>2:
        se=np.abs(fft(np.mean(radar_matrix[:h],axis=0)*np.hanning(N)))[:N//2]; se[0]=0
        sl_=np.abs(fft(np.mean(radar_matrix[h:],axis=0)*np.hanning(N)))[:N//2]; sl_[0]=0
        fde=float(freqs[np.argmax(se)]); fdl=float(freqs[np.argmax(sl_)])
        ve=(fde*c)/(2.0*fc); vl=(fdl*c)/(2.0*fc)
        tspan=max((h/prf),0.001)
        accel=round((vl-ve)/tspan,3)
        ve_ms=round(abs(ve),3); vl_ms=round(abs(vl),3)
    else:
        accel=0.0; ve_ms=vl_ms=speed_ms

    bw_bins=int(np.sum(mean_spec>peak_pwr*0.5))
    bw_hz=round(float(bw_bins*(prf/N)),3)

    if N>1:
        ph=float(np.angle(np.sum(radar_matrix[:,0].astype(complex))/
                          (np.sum(radar_matrix[:,-1].astype(complex))+1e-9)))
        az=round(math.degrees(ph)%360,2)
    else:
        az=45.0

    elev=round(math.degrees(math.atan2(float(np.std(row_e))*rr,max(range_m,1))),2)

    az_r=math.radians(az)
    # use blended radial_v so components also reflect per-file spectral character
    vx=round(radial_v*math.cos(az_r),3)
    vy=round(radial_v*math.sin(az_r),3)
    # also expose blended_fd so narrative can reference it
    peak_fd=round(blended_fd,3)

    ds=max(1,len(freqs)//64)
    spectrum={
        "freqs":[round(float(f),3) for f in freqs[::ds]],
        "power":[round(float(p),5) for p in mean_spec[::ds]],
        "peak_freq":round(peak_fd,3),
        "peak_power":round(peak_pwr,5),
        "all_peaks":[{"freq":round(float(freqs[pk]),3),"power":round(float(mean_spec[pk]),5)} for pk in peaks[:8]] if len(peaks)>0 else [],
    }

    # Micro-Doppler signature (per-row peak frequency variation)
    micro_doppler=[round(float(freqs[np.argmax(row_spec)]),3) for row_spec in all_spec]

    return {
        "speed_ms":speed_ms,"speed_kmh":speed_kmh,"speed_knots":speed_knots,
        "radial_v_ms":round(float(radial_v),3),
        "vx":vx,"vy":vy,
        "peak_doppler_hz":round(peak_fd,3),
        "bandwidth_hz":bw_hz,"snr_db":snr_db,
        "range_m":range_m,"rcs_m2":peak_rcs,
        "acceleration_ms2":accel,"v_early_ms":ve_ms,"v_late_ms":vl_ms,
        "azimuth_deg":az,"elevation_deg":elev,
        "spectrum":spectrum,
        "micro_doppler":micro_doppler[:64],
        "num_rows":rows,"num_cols":cols,
    }

# ── TRAJECTORY PREDICTION ────────────────────────────────────────
def predict_trajectories(x0, y0, vx0, vy0, accel, az_deg):
    """
    Physics-based trajectory prediction using measured kinematics.
    7 trajectories generated from real signal parameters — no randomness.
    Each represents a distinct, physically plausible manoeuvre envelope.
    """
    dt = CONFIG["dt"]
    steps = CONFIG["pred_steps"]
    g = 9.81

    # Measured speed and heading
    speed = math.sqrt(vx0**2 + vy0**2) or 1.0
    hdg = math.radians(az_deg)           # heading direction (radians)
    # Longitudinal acceleration from signal (clamped to reasonable range)
    a_long = max(min(abs(accel), 200.0), 0.0)

    # ── Define 7 physically-grounded manoeuvre profiles ──────────
    # Each profile defines:
    #   a_l  : longitudinal (along-track) acceleration, m/s²
    #   a_n  : normal (lateral/vertical) acceleration, m/s²
    #   label: manoeuvre name
    profiles = [
        # 1. Straight cruise — measured acceleration, zero lateral
        {"name": "Straight",    "a_l":  a_long,      "a_n":  0.0},
        # 2. Ballistic — thrust cuts off, gravity pulls down (negative normal)
        {"name": "Ballistic",   "a_l":  0.0,          "a_n": -g * 0.5},
        # 3. Left bank — 2g lateral pull left
        {"name": "Left Bank",   "a_l":  a_long * 0.6, "a_n":  2.0 * g},
        # 4. Right bank — 2g lateral pull right
        {"name": "Right Bank",  "a_l":  a_long * 0.6, "a_n": -2.0 * g},
        # 5. Pull-up — climb with upward normal acceleration
        {"name": "Pull-Up",     "a_l":  a_long * 0.4, "a_n":  3.0 * g},
        # 6. Dive — nose-down, increasing speed
        {"name": "Dive",        "a_l":  a_long + g * 0.4, "a_n": -3.0 * g},
        # 7. Evasive weave — reduced speed, oscillating lateral (sinusoidal)
        {"name": "Evasive",     "a_l":  a_long * 0.3, "a_n":  0.0, "sinusoidal": True},
    ]

    # Unit vectors: along-track and normal (perpendicular, left of heading)
    ux =  math.cos(hdg)   # along-track X
    uy =  math.sin(hdg)   # along-track Y
    nx = -math.sin(hdg)   # normal X (left of heading)
    ny =  math.cos(hdg)   # normal Y

    out = []
    for p in profiles:
        a_l = p["a_l"]
        a_n = p["a_n"]
        sinusoidal = p.get("sinusoidal", False)

        traj = []
        x, y = x0, y0
        vx, vy = vx0, vy0

        for s in range(steps):
            t = (s + 1) * dt

            # Sinusoidal lateral for evasive manoeuvre (4 s period)
            if sinusoidal:
                a_n_eff = 2.0 * g * math.sin(2 * math.pi * t / 4.0)
            else:
                a_n_eff = a_n

            # World-frame accelerations
            ax_w = a_l * ux + a_n_eff * nx
            ay_w = a_l * uy + a_n_eff * ny

            # Kinematic integration
            x  += vx * dt + 0.5 * ax_w * dt**2
            y  += vy * dt + 0.5 * ay_w * dt**2
            vx += ax_w * dt
            vy += ay_w * dt

            spd = math.sqrt(vx**2 + vy**2)
            traj.append({"x": round(x, 2), "y": round(y, 2),
                          "spd": round(spd, 2), "t": round(t, 2)})

        # Score: straight and ballistic are most probable for missiles;
        # score = 1 / (1 + lateral_cost)
        lateral_cost = abs(a_n) / (g + 1e-6) * 0.1
        score = round(1.0 / (1.0 + lateral_cost), 4)

        out.append({"name": p["name"], "pts": traj, "score": score})

    # Best = highest score (lowest lateral demand)
    out.sort(key=lambda t: t["score"], reverse=True)
    return out


def find_intercept(best):
    ox,oy = CONFIG["interceptor_origin"]
    spd = CONFIG["interceptor_speed"]; dt = CONFIG["dt"]
    for pt in best["pts"]:
        d = math.sqrt((pt["x"]-ox)**2 + (pt["y"]-oy)**2)
        if d/spd <= pt["t"]:
            return {"found":True, "x":pt["x"], "y":pt["y"],
                    "time_s":pt["t"], "dist_m":round(d,2),
                    "missile_spd":pt["spd"]}
    return {"found":False}

def extract_positions(rm):
    return [[float(i), float(np.argmax(np.abs(row)))] for i,row in enumerate(rm)]

# ── FASTAPI ──────────────────────────────────────────────────────
app = FastAPI(title="Radar Detection")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
def startup(): load_model()

@app.get("/health")
def health(): return {"status":"ok", "model_loaded": model is not None, "device":str(device)}

@app.post("/detect")
async def detect(file:UploadFile=File(...)):
    if model is None or scaler is None:
        raise HTTPException(503, "Model not loaded")
    try:
        contents = await file.read()
        rm = pd.read_csv(io.BytesIO(contents), header=None).values.astype(np.float32)
    except Exception as e:
        raise HTTPException(400, f"CSV error: {e}")

    sig = rm.flatten(); L = CONFIG["signal_length"]
    sig = np.pad(sig, (0, max(0, L-len(sig))))[:L]
    tensor = torch.tensor(scaler.transform(sig.reshape(1,-1)), dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]

    cid = int(np.argmax(probs)); conf = float(probs[cid])
    ap = {LABELS[i]: round(float(probs[i]),4) for i in range(4)}
    is_m = cid==3 and conf >= CONFIG["missile_threshold"]
    alert = "clear"
    if is_m:
        alert = "critical" if conf >= 0.90 else "warning" if conf >= 0.75 else "caution"

    sig_data = analyse_signal(rm)
    pos = extract_positions(rm)

    trajs, best, ic = [], {}, {"found":False}
    if is_m:
        vx0 = sig_data["vx"] or 20.0; vy0 = sig_data["vy"] or 20.0
        x0 = pos[-1][0] if pos else 10.0; y0 = pos[-1][1] if pos else 10.0

        trajs = predict_trajectories(
            x0, y0, vx0, vy0,
            sig_data["acceleration_ms2"],
            sig_data["azimuth_deg"],
        )
        best = trajs[0]; ic = find_intercept(best)

    hmap = rm[:60,:60].tolist() if rm.shape[0] >= 60 else rm.tolist()

    result = {
        "timestamp": datetime.now().isoformat(),
        "filename": file.filename,
        "predicted_class": LABELS[cid],
        "class_id": cid,
        "confidence": round(conf,4),
        "all_probabilities": ap,
        "is_missile": is_m,
        "alert_level": alert,
        "signal": sig_data,
        "track_positions": pos[-30:],
        "trajectories": [{"name":t["name"], "pts":[{"x":p["x"],"y":p["y"]} for p in t["pts"]], "score":t["score"]} for t in trajs],
        "best_trajectory": {"name":best.get("name",""), "pts":best.get("pts",[]), "score":best.get("score",0)},
        "interception": ic,
        "heatmap_data": hmap,
    }
    entry = {k:v for k,v in result.items() if k not in ["heatmap_data","trajectories","best_trajectory","track_positions","signal"]}
    entry.update({"speed_ms":sig_data["speed_ms"], "range_m":sig_data["range_m"], "snr_db":sig_data["snr_db"]})
    with open(CONFIG["detections_db"], "a") as f:
        f.write(json.dumps(entry) + "\n")
    log.info(f"{LABELS[cid]} ({conf*100:.1f}%) spd={sig_data['speed_ms']}m/s rng={sig_data['range_m']}m snr={sig_data['snr_db']}dB")
    return result

# ── DASHBOARD ─────────────────────────────────────────────────────
HTML=r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Missile Threat Detection</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Orbitron:wght@400;600;700;900&family=Exo+2:wght@300;400;600;700&display=swap');
*{margin:0;padding:0;box-sizing:border-box;}
:root{
  --bg:#020b14;--surface:#040f1e;--surface2:#071525;--surface3:#0a1e35;
  --border:#0d3050;--border2:#1a4a70;
  --text:#c8dff0;--muted:#4a7a9b;--subtle:#1a3a55;
  --accent:#00cfff;--accent2:#0087cc;--accent-glow:rgba(0,207,255,0.15);
  --red:#ff2244;--red2:#cc1133;--red-glow:rgba(255,34,68,0.2);--red-l:rgba(255,34,68,0.08);
  --green:#00ff88;--green2:#00cc66;--green-glow:rgba(0,255,136,0.15);--green-l:rgba(0,255,136,0.07);
  --orange:#ff8800;--orange-l:rgba(255,136,0,0.1);
  --yellow:#ffcc00;--yellow-l:rgba(255,204,0,0.1);
  --purple:#aa44ff;--cyan:#00ffee;
  --mono:'Share Tech Mono',monospace;--head:'Orbitron',sans-serif;--body:'Exo 2',sans-serif;
  --r:4px;--r2:6px;--glow-sm:0 0 8px;--glow-md:0 0 16px;--glow-lg:0 0 32px;
}
html,body{height:100%;overflow:hidden;background:var(--bg);}
body{font-family:var(--mono);color:var(--text);display:flex;flex-direction:column;
  background-image:
    radial-gradient(ellipse at 20% 50%,rgba(0,60,120,0.08) 0%,transparent 60%),
    radial-gradient(ellipse at 80% 20%,rgba(0,180,255,0.04) 0%,transparent 50%);
}

/* ═══ SCANLINE OVERLAY ═══ */
body::before{content:'';position:fixed;inset:0;z-index:9999;pointer-events:none;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,0.03) 2px,rgba(0,0,0,0.03) 4px);
  animation:scanlines 8s linear infinite;}
@keyframes scanlines{0%{background-position:0 0;}100%{background-position:0 80px;}}

/* ═══ TOPBAR ═══ */
.topbar{height:58px;display:flex;align-items:center;justify-content:space-between;
  padding:0 20px;background:linear-gradient(90deg,rgba(0,15,30,0.98),rgba(0,25,50,0.98));
  border-bottom:1px solid var(--border2);flex-shrink:0;
  box-shadow:0 2px 20px rgba(0,0,0,0.6),0 1px 0 rgba(0,207,255,0.1);}
.logo-wrap{display:flex;align-items:center;gap:14px;}
.logo-icon{width:36px;height:36px;position:relative;}
.logo-icon svg{width:100%;height:100%;}
.logo-text{display:flex;flex-direction:column;}
.logo-main{font-family:var(--head);font-size:18px;font-weight:900;color:var(--accent);
  letter-spacing:4px;text-shadow:0 0 20px var(--accent),0 0 40px rgba(0,207,255,0.4);}
.logo-sub{font-size:9px;color:var(--muted);letter-spacing:3px;text-transform:uppercase;margin-top:-2px;}
.top-center{display:flex;align-items:center;gap:20px;}
.sys-badge{display:flex;align-items:center;gap:8px;padding:5px 14px;
  border:1px solid var(--border2);border-radius:2px;background:var(--surface2);
  font-size:9px;letter-spacing:2px;color:var(--muted);font-family:var(--head);}
.sys-badge.armed{border-color:rgba(255,34,68,0.4);color:var(--red);
  box-shadow:0 0 10px rgba(255,34,68,0.2);animation:armPulse 1.5s infinite;}
@keyframes armPulse{0%,100%{box-shadow:0 0 10px rgba(255,34,68,0.2);}50%{box-shadow:0 0 20px rgba(255,34,68,0.5);}}
.tr{display:flex;align-items:center;gap:14px;}
.api-pill{display:flex;align-items:center;gap:6px;padding:5px 12px;border-radius:2px;font-size:9px;
  font-family:var(--head);letter-spacing:1.5px;border:1px solid;transition:all 0.3s;}
.api-pill.on{background:var(--green-l);color:var(--green);border-color:rgba(0,255,136,0.3);
  box-shadow:0 0 8px rgba(0,255,136,0.2);}
.api-pill.off{background:var(--red-l);color:var(--red);border-color:rgba(255,34,68,0.3);}
.api-dot{width:5px;height:5px;border-radius:50%;}
.api-pill.on .api-dot{background:var(--green);box-shadow:0 0 6px var(--green);animation:blink 1.5s infinite;}
.api-pill.off .api-dot{background:var(--red);}
@keyframes blink{0%,100%{opacity:1;}50%{opacity:0.3;}}
.clk{font-family:var(--head);font-size:13px;color:var(--accent);letter-spacing:2px;
  text-shadow:0 0 10px rgba(0,207,255,0.5);font-variant-numeric:tabular-nums;}
.scan-count{font-size:9px;color:var(--muted);letter-spacing:1px;}
.scan-count strong{color:var(--cyan);}

/* ═══ ALERT BANNER ═══ */
.ab{height:44px;display:flex;align-items:center;justify-content:space-between;
  padding:0 20px;border-bottom:1px solid var(--border);flex-shrink:0;transition:all 0.4s;
  position:relative;overflow:hidden;}
.ab::before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;}
.ab.clear{background:rgba(0,255,136,0.04);border-bottom-color:rgba(0,255,136,0.15);}
.ab.clear::before{background:var(--green);box-shadow:0 0 10px var(--green);}
.ab.caution{background:rgba(255,204,0,0.06);border-bottom-color:rgba(255,204,0,0.2);}
.ab.caution::before{background:var(--yellow);box-shadow:0 0 10px var(--yellow);}
.ab.warning{background:rgba(255,136,0,0.07);border-bottom-color:rgba(255,136,0,0.25);}
.ab.warning::before{background:var(--orange);box-shadow:0 0 10px var(--orange);}
.ab.critical{background:rgba(255,34,68,0.08);border-bottom-color:rgba(255,34,68,0.3);
  animation:critbg 0.7s infinite;}
.ab.critical::before{background:var(--red);box-shadow:0 0 15px var(--red);}
@keyframes critbg{0%,100%{background:rgba(255,34,68,0.08);}50%{background:rgba(255,34,68,0.16);}}
.at{font-family:var(--head);font-size:12px;font-weight:700;letter-spacing:1px;display:flex;align-items:center;gap:10px;}
.at.clear{color:var(--green);}.at.caution{color:var(--yellow);}.at.warning{color:var(--orange);}.at.critical{color:var(--red);}
.at-icon{font-size:14px;}
.ameta{display:flex;gap:18px;font-size:10px;color:var(--muted);}
.ameta span{display:flex;align-items:center;gap:5px;}
.ameta .k{color:var(--subtle);letter-spacing:1px;}
.ameta strong{color:var(--accent);font-weight:400;}

/* ═══ LAYOUT ═══ */
.body{display:grid;grid-template-columns:240px 1fr 250px;flex:1;min-height:0;gap:1px;background:rgba(0,30,60,0.3);}
.panel{background:var(--surface);display:flex;flex-direction:column;overflow:hidden;position:relative;}
.panel::after{content:'';position:absolute;top:0;left:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,var(--border2),transparent);}
.ph{height:36px;border-bottom:1px solid var(--border);display:flex;align-items:center;
  padding:0 14px;gap:8px;flex-shrink:0;background:rgba(0,20,40,0.8);}
.ph h3{font-family:var(--head);font-size:9px;font-weight:700;color:var(--muted);
  letter-spacing:2.5px;text-transform:uppercase;}
.ph-dot{width:5px;height:5px;border-radius:50%;background:var(--accent);
  box-shadow:0 0 6px var(--accent);animation:blink 2s infinite;}
.phbadge{padding:2px 8px;border-radius:2px;font-size:8px;font-family:var(--head);
  font-weight:700;letter-spacing:1px;}
.phbadge.red{background:var(--red-l);color:var(--red);border:1px solid rgba(255,34,68,0.3);
  box-shadow:0 0 8px rgba(255,34,68,0.3);animation:blink 0.8s infinite;}
.pb{flex:1;overflow-y:auto;padding:10px;}
::-webkit-scrollbar{width:2px;}::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:var(--border2);border-radius:1px;}

/* ═══ UPLOAD ZONE ═══ */
.uz{border:1px solid var(--border2);border-radius:var(--r);padding:18px 12px;
  text-align:center;cursor:pointer;transition:all 0.25s;margin-bottom:10px;
  background:var(--surface2);position:relative;overflow:hidden;}
.uz::before{content:'';position:absolute;inset:0;background:linear-gradient(135deg,
  transparent 0%,rgba(0,207,255,0.02) 50%,transparent 100%);transition:opacity 0.3s;}
.uz:hover,.uz.drag{border-color:var(--accent);background:rgba(0,207,255,0.05);
  box-shadow:0 0 15px rgba(0,207,255,0.1),inset 0 0 20px rgba(0,207,255,0.03);}
.uz:hover::before,.uz.drag::before{opacity:1;}
.uz.proc{border-color:var(--orange);border-style:solid;background:var(--orange-l);
  box-shadow:0 0 15px rgba(255,136,0,0.15);}
.uz.done{border-color:var(--green);background:var(--green-l);
  box-shadow:0 0 15px rgba(0,255,136,0.15);}
.uicon{font-size:22px;margin-bottom:5px;transition:all 0.2s;}
.uz:hover .uicon,.uz.drag .uicon{color:var(--accent);text-shadow:0 0 15px var(--accent);}
.uz.done .uicon{color:var(--green);}
.uz.proc .uicon{color:var(--orange);}
.utitle{font-size:10px;font-weight:600;color:var(--text);margin-bottom:2px;font-family:var(--body);}
.usub{font-size:9px;color:var(--muted);}
input[type=file]{display:none;}

/* MULTI-FILE */
.multi-info{font-size:9px;color:var(--muted);text-align:center;padding:4px 0 8px;
  border-bottom:1px solid var(--border);margin-bottom:8px;}
.multi-info strong{color:var(--accent);}

/* ═══ DETECTION LOG ═══ */
.log-lbl{font-size:8px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;
  margin-bottom:6px;display:flex;align-items:center;gap:6px;}
.log-lbl::after{content:'';flex:1;height:1px;background:var(--border);}
.det{padding:8px 10px;border:1px solid var(--border);border-radius:var(--r);
  margin-bottom:4px;cursor:pointer;transition:all 0.15s;position:relative;overflow:hidden;
  background:var(--surface2);}
.det::before{content:'';position:absolute;left:0;top:0;bottom:0;width:2px;}
.det.missile::before{background:var(--red);box-shadow:0 0 8px var(--red);}
.det.drone::before{background:var(--green);}
.det.car::before{background:var(--accent);}
.det.person::before{background:var(--orange);}
.det:hover{border-color:var(--border2);background:var(--surface3);}
.det-h{display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;}
.det-cls{font-family:var(--head);font-size:9px;font-weight:700;letter-spacing:1px;}
.det-cls.missile{color:var(--red);text-shadow:0 0 8px rgba(255,34,68,0.5);}
.det-cls.car{color:var(--accent);}.det-cls.drone{color:var(--green);}.det-cls.person{color:var(--orange);}
.det-conf{font-size:9px;color:var(--muted);}
.det-m{font-size:8px;color:var(--subtle);}
.empty{color:var(--subtle);font-size:9px;text-align:center;padding:24px 0;letter-spacing:1px;}

/* ═══ CENTER PANEL ═══ */
.cp{grid-column:2;display:flex;flex-direction:column;}

/* ═══ TABS ═══ */
.tabs{display:flex;border-bottom:1px solid var(--border);background:rgba(0,15,30,0.9);flex-shrink:0;}
.tab{flex:1;height:38px;display:flex;align-items:center;justify-content:center;
  cursor:pointer;font-family:var(--head);font-size:8px;font-weight:700;
  letter-spacing:1.5px;color:var(--muted);text-transform:uppercase;
  border-right:1px solid var(--border);transition:all 0.2s;position:relative;}
.tab:last-child{border-right:none;}
.tab:hover{color:var(--text);background:rgba(0,207,255,0.04);}
.tab.active{color:var(--accent);background:rgba(0,207,255,0.06);
  text-shadow:0 0 10px rgba(0,207,255,0.5);}
.tab.active::after{content:'';position:absolute;bottom:0;left:10%;right:10%;height:1.5px;
  background:var(--accent);box-shadow:0 0 8px var(--accent);border-radius:1px;}
.tbadge{display:inline-flex;align-items:center;justify-content:center;
  width:12px;height:12px;border-radius:50%;background:var(--red);
  color:#fff;font-size:7px;margin-left:4px;display:none;
  box-shadow:0 0 8px var(--red);}
.tbadge.show{display:inline-flex;animation:blink 0.8s infinite;}

/* ═══ TAB PANELS ═══ */
.tab-panels{flex:1;overflow:hidden;position:relative;}
.tp{position:absolute;inset:0;display:none;flex-direction:column;}
.tp.active{display:flex;}

/* ══ RADAR TAB ══ */
.radar-wrap{flex:1;position:relative;background:#000810;overflow:hidden;}
#radarC{position:absolute;inset:0;width:100%;height:100%;}
.radar-ui-overlay{position:absolute;inset:0;pointer-events:none;}
.rmode{position:absolute;top:10px;right:12px;font-family:var(--head);font-size:8px;
  color:var(--accent);letter-spacing:3px;text-shadow:0 0 10px var(--accent);}
.rmode.tracking{color:var(--yellow);text-shadow:0 0 10px var(--yellow);}
.rmode.danger{color:var(--red);text-shadow:0 0 10px var(--red);animation:blink 0.5s infinite;}
.radar-coords{position:absolute;bottom:10px;left:12px;font-size:8px;color:var(--muted);letter-spacing:1px;}
.radar-freq{position:absolute;bottom:10px;right:12px;font-size:8px;color:var(--muted);letter-spacing:1px;}
.nosig{position:absolute;inset:0;display:flex;flex-direction:column;
  align-items:center;justify-content:center;color:var(--subtle);font-size:10px;gap:10px;
  background:radial-gradient(ellipse,rgba(0,30,60,0.5),transparent);}
.nosig-ring{width:64px;height:64px;border:1px solid var(--border2);border-radius:50%;
  display:flex;align-items:center;justify-content:center;
  box-shadow:0 0 20px rgba(0,207,255,0.1);animation:spin 4s linear infinite;}
@keyframes spin{to{transform:rotate(360deg);}}
.nosig-txt{letter-spacing:2px;font-family:var(--head);font-size:9px;}

/* MISSILE LAUNCH ANIMATION OVERLAY */
#launchOverlay{position:fixed;inset:0;z-index:9000;pointer-events:none;display:none;
  background:rgba(0,0,0,0.7);}
#launchOverlay.show{display:flex;align-items:center;justify-content:center;}
.launch-frame{width:600px;height:400px;border:2px solid var(--red);border-radius:8px;
  background:rgba(0,0,0,0.95);position:relative;overflow:hidden;
  box-shadow:0 0 60px rgba(255,34,68,0.5),0 0 120px rgba(255,34,68,0.2);}
.launch-frame canvas{width:100%;height:100%;}
.launch-close{position:absolute;top:10px;right:14px;color:var(--red);font-size:14px;
  cursor:pointer;font-family:var(--head);pointer-events:all;}
.launch-title{position:absolute;top:10px;left:14px;color:var(--red);
  font-family:var(--head);font-size:10px;letter-spacing:3px;
  text-shadow:0 0 15px var(--red);}

/* ══ DOPPLER TAB ══ */
.dop-panel{flex:1;display:flex;flex-direction:column;padding:12px;gap:8px;background:var(--surface);overflow:hidden;}
.dop-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;}
.dc{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r);padding:9px 10px;}
.dc-lbl{font-size:8px;letter-spacing:1.5px;color:var(--muted);text-transform:uppercase;margin-bottom:4px;font-family:var(--head);}
.dc-val{font-family:var(--head);font-size:14px;font-weight:700;color:var(--accent);
  text-shadow:0 0 10px rgba(0,207,255,0.3);}
.dc-unit{font-size:8px;color:var(--muted);margin-left:2px;}
.spec-wrap{flex:1;position:relative;border:1px solid var(--border);border-radius:var(--r);
  overflow:hidden;background:#000c1a;min-height:0;}
#specC{position:absolute;inset:0;width:100%;height:100%;}
.spec-tag{position:absolute;top:7px;left:10px;font-size:8px;color:var(--muted);letter-spacing:2px;font-family:var(--head);}
.micro-wrap{height:50px;border:1px solid var(--border);border-radius:var(--r);overflow:hidden;background:#000c1a;flex-shrink:0;}
#microC{width:100%;height:100%;}
.micro-tag{position:absolute;font-size:8px;color:var(--muted);letter-spacing:1px;}

/* ══ TRAJECTORY TAB ══ */
.traj-panel{flex:1;position:relative;background:#000810;min-height:0;}
#trajC{position:absolute;inset:0;width:100%;height:100%;background:#f7f9fc;}
.tov{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;
  justify-content:center;color:var(--subtle);font-size:10px;gap:10px;letter-spacing:1px;font-family:var(--head);}
.tleg{position:absolute;bottom:10px;right:10px;background:rgba(255,255,255,0.95);
  border:1px solid rgba(180,195,215,0.8);border-radius:var(--r);padding:8px 10px;font-size:9px;
  box-shadow:0 2px 8px rgba(0,0,0,0.08);}
.tleg-row{display:flex;align-items:center;gap:8px;margin-bottom:3px;}
.tleg-row:last-child{margin-bottom:0;}
.tleg-line{width:18px;height:2px;border-radius:1px;}
.tleg-txt{color:#7a8fa8;font-size:8px;letter-spacing:0.5px;}
.narr-wrap{flex-shrink:0;padding:10px 12px;border-top:1px solid var(--border);
  background:rgba(0,10,20,0.95);overflow-y:auto;max-height:170px;}
.narr{border:1px solid rgba(255,34,68,0.2);border-radius:var(--r);padding:12px 14px;
  background:rgba(255,34,68,0.04);}
.narr-title{font-family:var(--head);font-size:9px;font-weight:700;color:var(--red);
  letter-spacing:2px;text-transform:uppercase;margin-bottom:10px;display:flex;align-items:center;gap:8px;}
.narr-title-dot{width:6px;height:6px;border-radius:50%;background:var(--red);
  box-shadow:0 0 8px var(--red);animation:blink 0.8s infinite;}
.narr-lines{display:flex;flex-direction:column;gap:6px;}
.narr-line{font-size:10px;color:var(--text);line-height:1.5;display:flex;gap:8px;
  align-items:flex-start;font-family:var(--body);}
.narr-bullet{width:4px;height:4px;border-radius:50%;background:var(--red);flex-shrink:0;margin-top:6px;}
.narr-line:first-child{color:var(--red);font-weight:600;font-family:var(--head);font-size:9px;}

/* ══ HEATMAP TAB ══ */
.heat-panel{flex:1;display:flex;flex-direction:column;padding:12px;gap:8px;background:var(--surface);overflow:hidden;}
.heat-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;}
.hbox{flex:1;position:relative;border:1px solid var(--border);border-radius:var(--r);
  overflow:hidden;background:#000c1a;min-height:0;}
#heatC{position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated;}
.heat-tag{position:absolute;top:7px;left:10px;font-size:8px;color:var(--muted);letter-spacing:2px;font-family:var(--head);}
.heat-legend{position:absolute;bottom:8px;right:8px;display:flex;align-items:center;gap:4px;}
.heat-grad{width:60px;height:8px;border-radius:2px;background:linear-gradient(90deg,#440154,#31688e,#35b779,#fde725);}
.heat-min,.heat-max{font-size:7px;color:var(--muted);}

/* ══ RIGHT PANEL ══ */
.metric{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r);
  padding:9px 11px;margin-bottom:6px;position:relative;overflow:hidden;}
.metric::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,var(--border2),transparent);}
.ml{font-size:8px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;
  margin-bottom:4px;font-family:var(--head);}
.mv{font-family:var(--head);font-size:17px;font-weight:700;color:var(--accent);
  text-shadow:0 0 12px rgba(0,207,255,0.3);}
.mv.danger{color:var(--red);text-shadow:0 0 12px rgba(255,34,68,0.4);}
.mu{font-size:8px;color:var(--muted);margin-left:2px;}
.msub{font-size:9px;color:var(--muted);margin-top:2px;font-family:var(--body);}
.sec-lbl{font-size:8px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;
  margin-bottom:6px;font-family:var(--head);display:flex;align-items:center;gap:6px;}
.sec-lbl::after{content:'';flex:1;height:1px;background:var(--border);}
.prow{display:flex;align-items:center;gap:6px;margin-bottom:6px;}
.pname{font-size:9px;color:var(--muted);width:40px;flex-shrink:0;font-family:var(--head);letter-spacing:0.5px;}
.ptrack{flex:1;height:4px;background:var(--surface3);border-radius:2px;overflow:hidden;border:1px solid var(--border);}
.pfill{height:100%;border-radius:2px;transition:width 0.8s cubic-bezier(0.4,0,0.2,1);}
.ppct{font-size:9px;color:var(--text);font-weight:500;width:34px;text-align:right;font-family:var(--head);}
.ic-card{border:1px solid rgba(0,255,136,0.2);border-radius:var(--r);
  padding:9px 11px;background:rgba(0,255,136,0.04);
  box-shadow:0 0 15px rgba(0,255,136,0.08);}
.ic-card.no{border-color:var(--border);background:var(--surface2);box-shadow:none;}
.iclbl{font-size:8px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;
  margin-bottom:4px;font-family:var(--head);}
.icval{font-family:var(--head);font-size:15px;font-weight:700;color:var(--green);
  text-shadow:0 0 12px rgba(0,255,136,0.4);}
.icval.no{color:var(--muted);text-shadow:none;}
.icd{font-size:9px;color:var(--muted);margin-top:3px;font-family:var(--body);}
.divider{height:1px;background:var(--border);margin:7px 0;}
.threat-indicator{margin-bottom:6px;padding:8px 11px;border-radius:var(--r);
  background:rgba(255,34,68,0.06);border:1px solid rgba(255,34,68,0.2);
  display:none;}
.threat-indicator.show{display:block;animation:critbg 1s infinite;}
.ti-label{font-family:var(--head);font-size:9px;color:var(--red);letter-spacing:2px;
  text-align:center;text-shadow:0 0 10px var(--red);}

/* ═══ CORNER BRACKETS ═══ */
.corner-tl,.corner-tr,.corner-bl,.corner-br{position:absolute;width:10px;height:10px;z-index:10;}
.corner-tl{top:0;left:0;border-top:1px solid var(--accent);border-left:1px solid var(--accent);}
.corner-tr{top:0;right:0;border-top:1px solid var(--accent);border-right:1px solid var(--accent);}
.corner-bl{bottom:0;left:0;border-bottom:1px solid var(--accent);border-left:1px solid var(--accent);}
.corner-br{bottom:0;right:0;border-bottom:1px solid var(--accent);border-right:1px solid var(--accent);}

/* ═══ OBJECT DESCRIPTION BOX ═══ */
.obj-card{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r);
  padding:9px 11px;margin-bottom:6px;overflow:hidden;}
.obj-icon-row{display:flex;align-items:center;gap:10px;margin-bottom:6px;}
.obj-icon{width:32px;height:32px;border-radius:var(--r);display:flex;align-items:center;
  justify-content:center;font-size:16px;flex-shrink:0;border:1px solid;}
.obj-icon.missile{background:var(--red-l);border-color:rgba(255,34,68,0.3);}
.obj-icon.drone{background:var(--green-l);border-color:rgba(0,255,136,0.3);}
.obj-icon.car{background:rgba(0,207,255,0.08);border-color:rgba(0,207,255,0.3);}
.obj-icon.person{background:var(--orange-l);border-color:rgba(255,136,0,0.3);}
.obj-info h4{font-family:var(--head);font-size:11px;font-weight:700;}
.obj-info h4.missile{color:var(--red);}
.obj-info h4.drone{color:var(--green);}
.obj-info h4.car{color:var(--accent);}
.obj-info h4.person{color:var(--orange);}
.obj-info p{font-size:9px;color:var(--muted);margin-top:1px;font-family:var(--body);line-height:1.4;}
.conf-bar-wrap{margin-top:5px;}
.conf-bar{height:3px;background:var(--border);border-radius:1px;overflow:hidden;}
.conf-bar-fill{height:100%;border-radius:1px;transition:width 0.8s;}
.conf-pct{font-size:8px;color:var(--muted);margin-top:2px;font-family:var(--head);}

/* ═══ ANIMATIONS ═══ */
@keyframes fadeIn{from{opacity:0;transform:translateY(4px);}to{opacity:1;transform:none;}}
.fadeIn{animation:fadeIn 0.4s ease;}

/* ═══ THREAT LEVEL INDICATOR ═══ */
.tl-row{display:flex;gap:4px;margin-bottom:6px;}
.tl-seg{flex:1;height:6px;border-radius:1px;background:var(--surface3);transition:all 0.5s;}
.tl-seg.active-green{background:var(--green);box-shadow:0 0 6px var(--green);}
.tl-seg.active-yellow{background:var(--yellow);box-shadow:0 0 6px var(--yellow);}
.tl-seg.active-orange{background:var(--orange);box-shadow:0 0 6px var(--orange);}
.tl-seg.active-red{background:var(--red);box-shadow:0 0 6px var(--red);}

/* ═══ RESPONSIVE ═══ */
@media(max-width:1100px){
  .body{grid-template-columns:200px 1fr 210px;}
}
</style>
</head>
<body>

<!-- MISSILE LAUNCH OVERLAY -->
<div id="launchOverlay">
  <div class="launch-frame">
    <div class="corner-tl"></div><div class="corner-tr"></div>
    <div class="corner-bl"></div><div class="corner-br"></div>
    <div class="launch-title">⚠ MISSILE LAUNCH SEQUENCE DETECTED</div>
    <span class="launch-close" onclick="closeLaunchOverlay()">✕ DISMISS</span>
    <canvas id="launchC" width="600" height="400"></canvas>
  </div>
</div>

<!-- TOPBAR -->
<div class="topbar">
  <div class="logo-wrap">
    <div class="logo-icon">
      <svg viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="18" cy="18" r="17" stroke="#00cfff" stroke-width="0.8" opacity="0.4"/>
        <circle cx="18" cy="18" r="12" stroke="#00cfff" stroke-width="0.5" opacity="0.6"/>
        <circle cx="18" cy="18" r="6" stroke="#00cfff" stroke-width="0.8" opacity="0.8"/>
        <circle cx="18" cy="18" r="2" fill="#00cfff"/>
        <line x1="1" y1="18" x2="35" y2="18" stroke="#00cfff" stroke-width="0.4" opacity="0.4"/>
        <line x1="18" y1="1" x2="18" y2="35" stroke="#00cfff" stroke-width="0.4" opacity="0.4"/>
        <line x1="18" y1="18" x2="32" y2="8" stroke="#00cfff" stroke-width="1" stroke-linecap="round" opacity="0.9"/>
      </svg>
    </div>
    <div class="logo-text">
      <div class="logo-main">Missile Threat Detection</div>
      <div class="logo-sub">Missile Threat Detection v2.0</div>
    </div>
  </div>
  <div class="top-center">
    <div class="sys-badge" id="sysBadge">STANDBY</div>
    <div class="sys-badge" id="modeBadge">X-BAND · 10 GHz</div>
    <div class="sys-badge" id="deviceBadge">CPU</div>
  </div>
  <div class="tr">
    <div class="scan-count">SCANS: <strong id="sc">0</strong></div>
    <div class="api-pill off" id="apipill">
      <div class="api-dot" id="apidot"></div>
      <span id="apistat">OFFLINE</span>
    </div>
    <span class="clk" id="clk">--:--:--</span>
  </div>
</div>

<!-- ALERT BANNER -->
<div class="ab clear" id="ab">
  <div class="at clear" id="at">
    <span class="at-icon">◈</span>
    <span id="at-text">SYSTEM READY — Upload radar CSV to begin detection</span>
  </div>
  <div class="ameta" id="ameta">
    <span><span class="k">FILE</span> <strong id="lf">—</strong></span>
    <span><span class="k">RANGE</span> <strong id="lrng">—</strong></span>
    <span><span class="k">SNR</span> <strong id="lsnr">—</strong></span>
    <span><span class="k">CLASS</span> <strong id="lcls">—</strong></span>
  </div>
</div>

<!-- BODY -->
<div class="body">

<!-- LEFT: UPLOAD + LOG -->
<div class="panel">
  <div class="ph"><div class="ph-dot"></div><h3>Signal Input</h3></div>
  <div class="pb">
    <div class="uz" id="uz" onclick="document.getElementById('fi').click()">
      <div class="corner-tl"></div><div class="corner-tr"></div>
      <div class="corner-bl"></div><div class="corner-br"></div>
      <div class="uicon" id="ui">⬆</div>
      <div class="utitle" id="ut">Drop CSV or click to upload</div>
      <div class="usub" id="us">Radar Doppler signal file (.csv)</div>
    </div>
    <input type="file" id="fi" accept=".csv" multiple onchange="handleFiles(this.files)">
    <div class="multi-info" id="multiInfo" style="display:none">
      Processing <strong id="multiIdx">0</strong>/<strong id="multiTotal">0</strong> files
    </div>
    <div class="log-lbl">Detection History</div>
    <div id="dl"><div class="empty">◌ No detections yet</div></div>
  </div>
</div>

<!-- CENTER -->
<div class="panel cp">
  <div class="tabs">
    <div class="tab active" onclick="switchTab('radar')" id="tab-radar">⬡ Radar</div>
    <div class="tab" onclick="switchTab('doppler')" id="tab-doppler">≋ Doppler</div>
    <div class="tab" onclick="switchTab('traj')" id="tab-traj">
      ⊕ Trajectory<span class="tbadge" id="tbadge">!</span>
    </div>
    <div class="tab" onclick="switchTab('heat')" id="tab-heat">▦ Heatmap</div>
  </div>

  <div class="tab-panels">

    <!-- RADAR -->
    <div class="tp active" id="panel-radar">
      <div class="radar-wrap">
        <canvas id="radarC"></canvas>
        <div class="radar-ui-overlay">
          <div class="rmode" id="rmode">STANDBY</div>
          <div class="radar-coords" id="radarCoords">LAT 0.000 · LON 0.000</div>
          <div class="radar-freq">PRF 1000Hz · FC 10GHz</div>
        </div>
        <div class="nosig" id="ns">
          <div class="nosig-ring">◎</div>
          <div class="nosig-txt">AWAITING SIGNAL INPUT</div>
        </div>
      </div>
    </div>

    <!-- DOPPLER -->
    <div class="tp" id="panel-doppler">
      <div class="dop-panel">
        <div class="dop-cards">
          <div class="dc"><div class="dc-lbl">Peak Doppler</div><div class="dc-val" id="dd-fd">—<span class="dc-unit">Hz</span></div></div>
          <div class="dc"><div class="dc-lbl">Bandwidth</div><div class="dc-val" id="dd-bw">—<span class="dc-unit">Hz</span></div></div>
          <div class="dc"><div class="dc-lbl">SNR</div><div class="dc-val" id="dd-snr">—<span class="dc-unit">dB</span></div></div>
          <div class="dc"><div class="dc-lbl">RCS</div><div class="dc-val" id="dd-rcs">—<span class="dc-unit">m²</span></div></div>
        </div>
        <div style="position:relative;flex-shrink:0;height:38px;">
          <canvas id="microC" style="position:absolute;inset:0;width:100%;height:100%;"></canvas>
          <div class="micro-tag" style="top:4px;left:8px;">MICRO-DOPPLER SIGNATURE</div>
        </div>
        <div class="spec-wrap" style="flex:1;min-height:0;">
          <canvas id="specC"></canvas>
          <div class="spec-tag">DOPPLER FREQUENCY SPECTRUM</div>
        </div>
      </div>
    </div>

    <!-- TRAJECTORY -->
    <div class="tp" id="panel-traj">
      <div style="display:flex;flex-direction:column;height:100%;overflow:hidden;">
        <div class="traj-panel" style="flex:1;min-height:0;position:relative;">
          <canvas id="trajC"></canvas>
          <div class="tov" id="tov">
            <div style="font-size:30px;color:var(--border2);">⊕</div>
            <div>Trajectory analysis — missile detection only</div>
          </div>
          <div class="tleg" id="tleg" style="display:none;">
            <div class="tleg-row"><div class="tleg-line" style="background:#0057ff;"></div><span class="tleg-txt">Observed track</span></div>
            <div class="tleg-row"><div class="tleg-line" style="background:#e8192c;height:3px;"></div><span class="tleg-txt">Best trajectory</span></div>
            <div class="tleg-row"><div class="tleg-line" style="background:#dde3eb;"></div><span class="tleg-txt">Candidates</span></div>
            <div class="tleg-row"><div class="tleg-line" style="background:#00a854;"></div><span class="tleg-txt">Intercept point</span></div>
          </div>
        </div>
        <div class="narr-wrap" id="narr-wrap" style="display:none;">
          <div class="narr" id="narr-box" style="display:none;">
            <div class="narr-title">
              <div class="narr-title-dot"></div>
              THREAT ANALYSIS REPORT
            </div>
            <div class="narr-lines" id="narr-lines"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- HEATMAP -->
    <div class="tp" id="panel-heat">
      <div class="heat-panel">
        <div class="heat-cards">
          <div class="dc"><div class="dc-lbl">Matrix Size</div><div class="dc-val" id="hm-sz">—</div></div>
          <div class="dc"><div class="dc-lbl">Peak Intensity</div><div class="dc-val" id="hm-pk">—</div></div>
          <div class="dc"><div class="dc-lbl">Rows</div><div class="dc-val" id="hm-rows">—</div></div>
          <div class="dc"><div class="dc-lbl">Columns</div><div class="dc-val" id="hm-cols">—</div></div>
        </div>
        <div class="hbox" style="flex:1;min-height:0;">
          <canvas id="heatC"></canvas>
          <div class="heat-tag">RANGE-DOPPLER MAP</div>
          <div class="heat-legend">
            <span class="heat-min">LOW</span>
            <div class="heat-grad"></div>
            <span class="heat-max">HIGH</span>
          </div>
        </div>
      </div>
    </div>

  </div>
</div>

<!-- RIGHT: METRICS -->
<div class="panel">
  <div class="ph"><div class="ph-dot"></div><h3>Target Metrics</h3><span class="phbadge red" id="threatbadge" style="display:none;">⚠ THREAT</span></div>
  <div class="pb">

    <!-- THREAT INDICATOR -->
    <div class="threat-indicator" id="threatIndicator">
      <div class="ti-label" id="tiLabel">⚠ MISSILE DETECTED</div>
    </div>

    <!-- THREAT LEVEL BAR -->
    <div class="tl-row" id="tlRow">
      <div class="tl-seg" id="tls1"></div>
      <div class="tl-seg" id="tls2"></div>
      <div class="tl-seg" id="tls3"></div>
      <div class="tl-seg" id="tls4"></div>
      <div class="tl-seg" id="tls5"></div>
    </div>

    <!-- OBJECT DESCRIPTION CARD -->
    <div class="obj-card" id="objCard">
      <div class="obj-icon-row">
        <div class="obj-icon" id="objIcon" style="border-color:var(--border);">◌</div>
        <div class="obj-info">
          <h4 id="objName" style="color:var(--muted);">Awaiting detection</h4>
          <p id="objDesc">Upload a radar CSV file to classify the detected object.</p>
        </div>
      </div>
      <div class="conf-bar-wrap">
        <div class="conf-bar"><div class="conf-bar-fill" id="confBarFill" style="width:0%;background:var(--accent);"></div></div>
        <div class="conf-pct" id="confPct">—</div>
      </div>
    </div>

    <div class="metric">
      <div class="ml">Range</div>
      <div class="mv" id="mr">—<span class="mu">m</span></div>
    </div>
    <div class="metric">
      <div class="ml">SNR</div>
      <div class="mv" id="msnr">—<span class="mu">dB</span></div>
    </div>
    <div class="metric">
      <div class="ml">Doppler Shift</div>
      <div class="mv" id="mfd">—<span class="mu">Hz</span></div>
    </div>
    <div class="metric">
      <div class="ml">Azimuth</div>
      <div class="mv" id="maz">—<span class="mu">°</span></div>
    </div>

    <div class="divider"></div>
    <div class="sec-lbl">AI Classification</div>
    <div class="prow"><div class="pname">MISSILE</div><div class="ptrack"><div class="pfill" id="pb-m" style="width:0%;background:var(--red);box-shadow:0 0 6px rgba(255,34,68,0.5);"></div></div><div class="ppct" id="pv-m">—</div></div>
    <div class="prow"><div class="pname">DRONE</div><div class="ptrack"><div class="pfill" id="pb-d" style="width:0%;background:var(--green);"></div></div><div class="ppct" id="pv-d">—</div></div>
    <div class="prow"><div class="pname">CAR</div><div class="ptrack"><div class="pfill" id="pb-c" style="width:0%;background:var(--accent);"></div></div><div class="ppct" id="pv-c">—</div></div>
    <div class="prow"><div class="pname">PERSON</div><div class="ptrack"><div class="pfill" id="pb-p" style="width:0%;background:var(--orange);"></div></div><div class="ppct" id="pv-p">—</div></div>

    <div class="divider"></div>
    <div class="ic-card no" id="icc">
      <div class="iclbl">Intercept Solution</div>
      <div class="icval no" id="icv">Not applicable</div>
      <div class="icd" id="icd">No missile detected</div>
    </div>

  </div>
</div>

</div><!-- /body -->

<script>
const API='http://localhost:8000';
let scans=0,sweepA=0,blips=[],lastData=null,launchAnimFrame=null;

// ── CLOCK ────────────────────────────────────────────────────────
function tick(){
  const d=new Date();
  const t=d.toUTCString().split(' ')[4];
  document.getElementById('clk').textContent=t;
  document.getElementById('radarCoords').textContent=
    'LAT '+d.getSeconds().toString().padStart(2,'0')+'.'+d.getMilliseconds().toString().padStart(3,'0')+
    ' · LON '+d.getMinutes().toString().padStart(2,'0')+'.'+d.getSeconds().toString().padStart(2,'0');
}
setInterval(tick,1000);tick();

// ── API CHECK ────────────────────────────────────────────────────
async function checkAPI(){
  const pill=document.getElementById('apipill'),dot=document.getElementById('apidot'),stat=document.getElementById('apistat');
  try{
    const r=await fetch(API+'/health',{signal:AbortSignal.timeout(2000)});
    const d=await r.json();
    pill.className='api-pill on';dot.className='api-dot';stat.textContent='ONLINE';
    document.getElementById('deviceBadge').textContent=d.device?d.device.toUpperCase():'CPU';
  }catch{
    pill.className='api-pill off';dot.className='api-dot';stat.textContent='OFFLINE';
  }
}
checkAPI();setInterval(checkAPI,4000);

// ── TABS ─────────────────────────────────────────────────────────
function switchTab(name){
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.querySelectorAll('.tp').forEach(p=>p.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
  document.getElementById('panel-'+name).classList.add('active');
  if(name==='radar')resizeRadar();
  if(name==='traj'&&lastData&&lastData.is_missile){resizeTraj();drawTrajectory(lastData);}
  if(name==='doppler'&&lastData){drawSpectrum(lastData.signal.spectrum);drawMicroDoppler(lastData.signal.micro_doppler);}
  if(name==='heat'&&lastData)drawHeatmap(lastData.heatmap_data);
}

// ── FILE UPLOAD ──────────────────────────────────────────────────
const uz=document.getElementById('uz');
uz.addEventListener('dragover',e=>{e.preventDefault();uz.classList.add('drag');});
uz.addEventListener('dragleave',()=>uz.classList.remove('drag'));
uz.addEventListener('drop',e=>{e.preventDefault();uz.classList.remove('drag');
  const files=e.dataTransfer.files;if(files.length)handleFiles(files);});

async function handleFiles(files){
  if(!files||!files.length)return;
  if(files.length===1){await handleFile(files[0]);return;}
  const mi=document.getElementById('multiInfo');
  const midx=document.getElementById('multiIdx');
  const mtot=document.getElementById('multiTotal');
  mi.style.display='block';
  mtot.textContent=files.length;
  for(let i=0;i<files.length;i++){
    midx.textContent=i+1;
    await handleFile(files[i]);
    await new Promise(r=>setTimeout(r,600));
  }
  mi.style.display='none';
}

async function handleFile(file){
  if(!file)return;
  uz.className='uz proc';
  document.getElementById('ui').textContent='⟳';
  document.getElementById('ut').textContent='Processing: '+file.name;
  document.getElementById('us').textContent='Analysing Doppler signal...';
  document.getElementById('rmode').textContent='PROCESSING';
  document.getElementById('rmode').className='rmode';
  setAlert('caution','Processing: '+file.name,'◐');
  const fd=new FormData();fd.append('file',file);
  try{
    const res=await fetch(API+'/detect',{method:'POST',body:fd});
    if(!res.ok){const e=await res.json();throw new Error(e.detail||'Failed');}
    const data=await res.json();lastData=data;
    showResult(data);
    uz.className='uz done';
    document.getElementById('ui').textContent='✓';
    document.getElementById('ut').textContent='Detection complete';
    document.getElementById('us').textContent=file.name;
    setTimeout(()=>{
      if(!document.getElementById('fi').files.length||document.getElementById('multiInfo').style.display==='none'){
        uz.className='uz';document.getElementById('ui').textContent='⬆';
        document.getElementById('ut').textContent='Drop CSV or click to upload';
        document.getElementById('us').textContent='Radar Doppler signal file (.csv)';
      }
    },3000);
  }catch(e){
    uz.className='uz';document.getElementById('ui').textContent='⬆';
    document.getElementById('ut').textContent='Error: '+e.message;
    document.getElementById('us').textContent='Try again';
    setAlert('warning','Error — '+e.message,'⚠');
    document.getElementById('rmode').textContent='ERROR';
  }
}

// ── SHOW RESULT ──────────────────────────────────────────────────
const OBJ_DATA={
  Missile:{icon:'🚀',cls:'missile',
    desc:'Ballistic or cruise missile detected. High velocity with characteristic Doppler profile. Immediate threat assessment required.'},
  Drone:{icon:'🛸',cls:'drone',
    desc:'Unmanned aerial vehicle detected. Low RCS with variable flight pattern. Monitor for hostile intent.'},
  Car:{icon:'🚗',cls:'car',
    desc:'Ground vehicle detected. Low altitude, road-speed Doppler signature. Non-aerial threat profile.'},
  Person:{icon:'🚶',cls:'person',
    desc:'Human on foot detected. Characteristic micro-Doppler gait signature. Very low speed profile.'},
};

function showResult(d){
  scans++;
  document.getElementById('sc').textContent=scans;
  document.getElementById('lf').textContent=d.filename;
  document.getElementById('lrng').textContent=d.signal.range_m+' m';
  document.getElementById('lsnr').textContent=d.signal.snr_db+' dB';
  document.getElementById('lcls').textContent=d.predicted_class;

  const rmode=document.getElementById('rmode');
  if(d.is_missile){
    rmode.textContent='⚠ MISSILE';rmode.className='rmode danger';
    document.getElementById('sysBadge').textContent='⚠ ARMED';
    document.getElementById('sysBadge').classList.add('armed');
    showLaunchOverlay(d);
  } else {
    rmode.textContent='TRACKING';rmode.className='rmode tracking';
    document.getElementById('sysBadge').textContent='TRACKING';
    document.getElementById('sysBadge').classList.remove('armed');
  }
  document.getElementById('ns').style.display='none';

  const am={
    clear:'NON-THREAT — '+d.predicted_class+' classified ('+((d.confidence*100).toFixed(1))+'% confidence)',
    caution:'CAUTION — Possible missile signature ('+((d.confidence*100).toFixed(1))+'%)',
    warning:'WARNING — Missile inbound at '+d.signal.range_m+' m range ('+((d.confidence*100).toFixed(1))+'%)',
    critical:'⚠ CRITICAL — Missile threat CONFIRMED ('+((d.confidence*100).toFixed(1))+'%) · INTERCEPT REQUIRED',
  };
  const icons={clear:'◈',caution:'◉',warning:'⚠',critical:'⚠'};
  setAlert(d.alert_level,am[d.alert_level]||'Detection complete',icons[d.alert_level]);

  // Threat level bar
  updateThreatBar(d.alert_level,d.confidence);

  // Object card
  const od=OBJ_DATA[d.predicted_class]||OBJ_DATA.Car;
  const oi=document.getElementById('objIcon');
  oi.textContent=od.icon;oi.className='obj-icon '+od.cls;
  const on_=document.getElementById('objName');
  on_.textContent=d.predicted_class.toUpperCase();on_.className=od.cls;
  document.getElementById('objDesc').textContent=od.desc;
  const pct=(d.confidence*100).toFixed(1);
  document.getElementById('confBarFill').style.width=pct+'%';
  document.getElementById('confBarFill').style.background=
    d.is_missile?'var(--red)':d.predicted_class==='Drone'?'var(--green)':
    d.predicted_class==='Car'?'var(--accent)':'var(--orange)';
  document.getElementById('confPct').textContent='AI Confidence: '+pct+'%';

  // Threat indicator
  const ti=document.getElementById('threatIndicator');
  const tiL=document.getElementById('tiLabel');
  if(d.is_missile){
    ti.classList.add('show');
    const lvl=d.alert_level==='critical'?'CRITICAL':d.alert_level==='warning'?'HIGH':'MODERATE';
    tiL.textContent='⚠ MISSILE DETECTED — THREAT LEVEL '+lvl;
  } else {
    ti.classList.remove('show');
  }

  document.getElementById('mr').innerHTML=d.signal.range_m+'<span class="mu">m</span>';
  document.getElementById('msnr').innerHTML=d.signal.snr_db+'<span class="mu">dB</span>';
  document.getElementById('mfd').innerHTML=d.signal.peak_doppler_hz+'<span class="mu">Hz</span>';
  document.getElementById('maz').innerHTML=d.signal.azimuth_deg+'<span class="mu">°</span>';

  const pr=d.all_probabilities;
  [{k:'m',v:pr.Missile},{k:'d',v:pr.Drone},{k:'c',v:pr.Car},{k:'p',v:pr.Person}].forEach(({k,v})=>{
    const p=(v*100).toFixed(1);
    document.getElementById('pb-'+k).style.width=p+'%';
    document.getElementById('pv-'+k).textContent=p+'%';
  });

  const icc=document.getElementById('icc'),icv=document.getElementById('icv'),icd=document.getElementById('icd');
  const ic=d.interception;
  if(d.is_missile&&ic&&ic.found){
    icc.className='ic-card';icv.className='icval';
    icv.textContent='T + '+ic.time_s+' s';
    icd.textContent='Pos ('+ic.x.toFixed(0)+', '+ic.y.toFixed(0)+') · '+ic.dist_m+' m range';
  } else if(d.is_missile){
    icc.className='ic-card no';icv.className='icval no';
    icv.textContent='No window';icd.textContent='Increase interceptor speed or reposition';
  } else {
    icc.className='ic-card no';icv.className='icval no';
    icv.textContent='N/A';icd.textContent='Non-missile object';
  }

  document.getElementById('threatbadge').style.display=d.is_missile?'inline-flex':'none';

  // Doppler tab
  document.getElementById('dd-fd').innerHTML=d.signal.peak_doppler_hz+'<span class="dc-unit">Hz</span>';
  document.getElementById('dd-bw').innerHTML=d.signal.bandwidth_hz+'<span class="dc-unit">Hz</span>';
  document.getElementById('dd-snr').innerHTML=d.signal.snr_db+'<span class="dc-unit">dB</span>';
  document.getElementById('dd-rcs').innerHTML=d.signal.rcs_m2+'<span class="dc-unit">m²</span>';

  // Heatmap
  const rows=d.heatmap_data.length,cols=(d.heatmap_data[0]||[]).length;
  document.getElementById('hm-sz').textContent=rows+'×'+cols;
  document.getElementById('hm-rows').textContent=d.signal.num_rows||rows;
  document.getElementById('hm-cols').textContent=d.signal.num_cols||cols;
  let mx2=-Infinity;d.heatmap_data.forEach(r=>r.forEach(v=>{if(v>mx2)mx2=v;}));
  document.getElementById('hm-pk').textContent=mx2.toFixed(4);

  // Trajectory
  if(d.is_missile){
    document.getElementById('tbadge').classList.add('show');
    document.getElementById('tov').style.display='none';
    document.getElementById('tleg').style.display='block';
    const nw=document.getElementById('narr-wrap');
    const nb=document.getElementById('narr-box');
    const nl=document.getElementById('narr-lines');
    if(d.narrative&&d.narrative.length){
      nw.style.display='block';nb.style.display='block';nl.innerHTML='';
      d.narrative.forEach((line,i)=>{
        const row=document.createElement('div');row.className='narr-line fadeIn';
        row.style.animationDelay=(i*0.08)+'s';
        row.innerHTML='<div class="narr-bullet"></div><span>'+line+'</span>';
        nl.appendChild(row);
      });
    }
    switchTab('traj');
    setTimeout(()=>{resizeTraj();drawTrajectory(d);},80);
  } else {
    document.getElementById('tbadge').classList.remove('show');
    document.getElementById('tov').style.display='flex';
    document.getElementById('tleg').style.display='none';
    document.getElementById('narr-wrap').style.display='none';
    document.getElementById('narr-box').style.display='none';
    const tc=document.getElementById('trajC');if(tc)tc.getContext('2d').clearRect(0,0,tc.width,tc.height);
    switchTab('radar');
  }

  addBlip(d);addLog(d);
  if(document.getElementById('panel-doppler').classList.contains('active')){
    drawSpectrum(d.signal.spectrum);drawMicroDoppler(d.signal.micro_doppler);
  }
  if(document.getElementById('panel-heat').classList.contains('active'))drawHeatmap(d.heatmap_data);
}

function setAlert(l,t,icon='◈'){
  document.getElementById('ab').className='ab '+l;
  const el=document.getElementById('at');el.className='at '+l;
  document.getElementById('at-text').textContent=t;
  el.querySelector('.at-icon').textContent=icon;
}

function updateThreatBar(level,conf){
  const segs=[1,2,3,4,5];
  const fill={clear:1,caution:2,warning:3,critical:5}[level]||0;
  const cls={clear:'active-green',caution:'active-yellow',warning:'active-orange',critical:'active-red'}[level]||'';
  segs.forEach(i=>{
    const el=document.getElementById('tls'+i);
    el.className='tl-seg'+(i<=fill?' '+cls:'');
  });
}

// ── MISSILE LAUNCH ANIMATION ─────────────────────────────────────
function showLaunchOverlay(d){
  const ov=document.getElementById('launchOverlay');
  ov.classList.add('show');
  const c=document.getElementById('launchC');
  c.width=600;c.height=400;
  const ctx=c.getContext('2d');
  let frame=0;
  const trail=[];
  const mx=300,my=350;
  const tx=300+Math.cos(Math.PI/4)*200,ty=50;

  function anim(){
    ctx.fillStyle='rgba(0,0,0,0.85)';ctx.fillRect(0,0,600,400);
    ctx.fillStyle='#0a1e10';ctx.fillRect(0,360,600,40);
    ctx.fillStyle='#1a3020';
    for(let x=0;x<600;x+=40){ctx.fillRect(x,360,2,40);}
    if(frame===0){c._stars=Array.from({length:80},()=>({x:Math.random()*600,y:Math.random()*360,r:Math.random()*1.5}));}
    (c._stars||[]).forEach(s=>{
      ctx.beginPath();ctx.arc(s.x,s.y,s.r,0,Math.PI*2);
      ctx.fillStyle='rgba(200,230,255,'+(0.3+Math.random()*0.2)+')';ctx.fill();
    });
    const prog=Math.min(frame/120,1);
    ctx.setLineDash([6,4]);ctx.beginPath();ctx.moveTo(mx,my);
    ctx.lineTo(mx+(tx-mx)*prog,my+(ty-my)*prog);
    ctx.strokeStyle='rgba(255,34,68,0.3)';ctx.lineWidth=1;ctx.stroke();ctx.setLineDash([]);
    const cx2=mx+(tx-mx)*prog,cy2=my+(ty-my)*prog;
    trail.push({x:cx2,y:cy2,a:1});
    if(trail.length>30)trail.shift();
    trail.forEach((pt,i)=>{
      const a=(i/trail.length)*0.8;
      const r=3*(i/trail.length);
      ctx.beginPath();ctx.arc(pt.x,pt.y,r,0,Math.PI*2);
      ctx.fillStyle=`rgba(255,${80+i*5},0,${a})`;ctx.fill();
    });
    const eg=ctx.createRadialGradient(cx2,cy2+8,0,cx2,cy2+8,14);
    eg.addColorStop(0,'rgba(255,200,0,0.9)');eg.addColorStop(0.4,'rgba(255,80,0,0.5)');
    eg.addColorStop(1,'rgba(255,30,0,0)');
    ctx.beginPath();ctx.arc(cx2,cy2+8,14,0,Math.PI*2);ctx.fillStyle=eg;ctx.fill();
    const ang=Math.atan2(ty-my,tx-mx);
    ctx.save();ctx.translate(cx2,cy2);ctx.rotate(ang+Math.PI/2);
    ctx.fillStyle='#c8d8e8';
    ctx.beginPath();ctx.moveTo(0,-14);ctx.lineTo(4,8);ctx.lineTo(-4,8);ctx.closePath();ctx.fill();
    ctx.fillStyle='var(--red,#ff2244)';
    ctx.beginPath();ctx.moveTo(0,-14);ctx.lineTo(3,-6);ctx.lineTo(-3,-6);ctx.closePath();ctx.fill();
    ctx.fillStyle='#8ab0c8';
    ctx.beginPath();ctx.moveTo(-4,2);ctx.lineTo(-10,10);ctx.lineTo(-4,8);ctx.closePath();ctx.fill();
    ctx.beginPath();ctx.moveTo(4,2);ctx.lineTo(10,10);ctx.lineTo(4,8);ctx.closePath();ctx.fill();
    ctx.restore();
    if(frame<20){
      const ef=1-(frame/20);
      const xg=ctx.createRadialGradient(mx,my,0,mx,my,30*ef+frame*2);
      xg.addColorStop(0,'rgba(255,220,0,'+ef*0.9+')');
      xg.addColorStop(0.5,'rgba(255,80,0,'+ef*0.5+')');
      xg.addColorStop(1,'rgba(255,30,0,0)');
      ctx.beginPath();ctx.arc(mx,my,30*ef+frame*2,0,Math.PI*2);ctx.fillStyle=xg;ctx.fill();
    }
    if(frame%2===0)c._smoke=(c._smoke||[]).concat([{x:cx2+(Math.random()-0.5)*4,y:cy2+10,vx:(Math.random()-0.5)*0.5,vy:Math.random()*2,r:2+Math.random()*3,a:0.4}]);
    (c._smoke||[]).forEach(s=>{s.x+=s.vx;s.y+=s.vy;s.r+=0.15;s.a-=0.01;
      ctx.beginPath();ctx.arc(s.x,s.y,s.r,0,Math.PI*2);
      ctx.fillStyle='rgba(160,160,160,'+Math.max(0,s.a)+')';ctx.fill();
    });
    c._smoke=(c._smoke||[]).filter(s=>s.a>0);
    ctx.fillStyle='rgba(255,34,68,0.8)';ctx.font='bold 11px "Orbitron",monospace';
    ctx.textAlign='left';
    ctx.fillText('RANGE: '+d.signal.range_m+' m',12,20);
    ctx.fillText('SNR: '+d.signal.snr_db+' dB',12,36);
    ctx.fillText('AZ: '+d.signal.azimuth_deg+'°',12,52);
    ctx.textAlign='right';
    ctx.fillStyle='rgba(0,207,255,0.8)';
    ctx.fillText('T + '+(frame*0.033).toFixed(1)+'s',588,20);
    ctx.fillText('CONF: '+(d.confidence*100).toFixed(1)+'%',588,36);
    ctx.textAlign='left';
    frame++;
    if(frame<150)launchAnimFrame=requestAnimationFrame(anim);
    else closeLaunchOverlay();
  }
  if(launchAnimFrame)cancelAnimationFrame(launchAnimFrame);
  c._stars=null;c._smoke=[];
  anim();
}

function closeLaunchOverlay(){
  document.getElementById('launchOverlay').classList.remove('show');
  if(launchAnimFrame)cancelAnimationFrame(launchAnimFrame);
}

// ── RADAR DISPLAY ─────────────────────────────────────────────────
const rc=document.getElementById('radarC');
const rctx=rc.getContext('2d');
function resizeRadar(){rc.width=rc.parentElement.clientWidth;rc.height=rc.parentElement.clientHeight;}
window.addEventListener('resize',()=>{resizeRadar();resizeTraj();});

function drawRadar(){
  const W=rc.width,H=rc.height,cx=W/2,cy=H/2,R=Math.min(W,H)/2-24;
  rctx.clearRect(0,0,W,H);
  const bg=rctx.createRadialGradient(cx,cy,0,cx,cy,R);
  bg.addColorStop(0,'#001828');bg.addColorStop(0.6,'#000c18');bg.addColorStop(1,'#000408');
  rctx.fillStyle=bg;rctx.fillRect(0,0,W,H);
  for(let i=1;i<=4;i++){
    rctx.beginPath();rctx.arc(cx,cy,R*i/4,0,Math.PI*2);
    const a=i===4?0.4:0.15;
    rctx.strokeStyle=`rgba(0,150,200,${a})`;
    rctx.lineWidth=i===4?1:0.5;rctx.stroke();
    if(i<4){
      rctx.fillStyle='rgba(0,150,200,0.4)';rctx.font='8px "Share Tech Mono",monospace';
      rctx.textAlign='left';rctx.fillText((i*25)+'km',cx+3,cy-R*i/4+10);
    }
  }
  rctx.strokeStyle='rgba(0,100,160,0.2)';rctx.lineWidth=0.4;
  [[cx-R,cy,cx+R,cy],[cx,cy-R,cx,cy+R],
   [cx-R*.71,cy-R*.71,cx+R*.71,cy+R*.71],
   [cx+R*.71,cy-R*.71,cx-R*.71,cy+R*.71]].forEach(([x1,y1,x2,y2])=>{
    rctx.beginPath();rctx.moveTo(x1,y1);rctx.lineTo(x2,y2);rctx.stroke();
  });
  const dirs=[['N',cx,cy-R-8],['E',cx+R+8,cy],['S',cx,cy+R+12],['W',cx-R-14,cy]];
  rctx.fillStyle='rgba(0,207,255,0.3)';rctx.font='9px "Orbitron",monospace';
  dirs.forEach(([t,x,y])=>{rctx.textAlign='center';rctx.fillText(t,x,y);});
  rctx.save();rctx.translate(cx,cy);rctx.rotate(sweepA);
  rctx.beginPath();rctx.moveTo(0,0);rctx.arc(0,0,R,-0.5,0.02);rctx.closePath();
  const sgg=rctx.createLinearGradient(0,0,R,0);
  sgg.addColorStop(0,'rgba(0,207,255,0)');
  sgg.addColorStop(0.5,'rgba(0,207,255,0.04)');
  sgg.addColorStop(1,'rgba(0,207,255,0.15)');
  rctx.fillStyle=sgg;rctx.fill();
  rctx.beginPath();rctx.moveTo(0,0);rctx.lineTo(R,0);
  const sl=rctx.createLinearGradient(0,0,R,0);
  sl.addColorStop(0,'rgba(0,207,255,0.8)');sl.addColorStop(1,'rgba(0,207,255,0.2)');
  rctx.strokeStyle=sl;rctx.lineWidth=1.5;rctx.stroke();
  rctx.restore();
  rctx.save();rctx.translate(cx,cy);rctx.rotate(sweepA-0.4);
  rctx.beginPath();rctx.moveTo(0,0);rctx.arc(0,0,R,-0.4,0);rctx.closePath();
  const ag=rctx.createLinearGradient(0,0,R,0);
  ag.addColorStop(0,'rgba(0,207,255,0)');ag.addColorStop(1,'rgba(0,207,255,0.03)');
  rctx.fillStyle=ag;rctx.fill();rctx.restore();
  const now=Date.now();
  blips=blips.filter(b=>now-b.born<7000);
  blips.forEach(b=>{
    const bx=cx+b.nx*R,by=cy+b.ny*R;
    const age=(now-b.born)/7000;
    const alpha=Math.max(0,1-age);
    const pulse=Math.abs(Math.sin((now-b.born)/300));
    rctx.globalAlpha=alpha;
    rctx.beginPath();rctx.arc(bx,by,12+pulse*8,0,Math.PI*2);
    rctx.strokeStyle=b.col+'44';rctx.lineWidth=1;rctx.stroke();
    rctx.beginPath();rctx.arc(bx,by,6+pulse*3,0,Math.PI*2);
    rctx.strokeStyle=b.col+'88';rctx.lineWidth=1;rctx.stroke();
    const bg2=rctx.createRadialGradient(bx,by,0,bx,by,5);
    bg2.addColorStop(0,b.col);bg2.addColorStop(1,b.col+'44');
    rctx.beginPath();rctx.arc(bx,by,5,0,Math.PI*2);rctx.fillStyle=bg2;rctx.fill();
    rctx.fillStyle=b.col;rctx.font='bold 8px "Orbitron",monospace';rctx.textAlign='left';
    rctx.fillText(b.lbl,bx+10,by-4);
    if(b.lbl==='MISSILE'){
      const ar=Math.atan2(b.vy||0,b.vx||1);
      rctx.strokeStyle=b.col+'aa';rctx.lineWidth=1;rctx.setLineDash([3,3]);
      rctx.beginPath();rctx.moveTo(bx,by);
      rctx.lineTo(bx+Math.cos(ar)*30,by+Math.sin(ar)*30);rctx.stroke();
      rctx.setLineDash([]);
    }
    rctx.globalAlpha=1;
  });
  const cg=rctx.createRadialGradient(cx,cy,0,cx,cy,7);
  cg.addColorStop(0,'rgba(0,207,255,1)');cg.addColorStop(0.4,'rgba(0,207,255,0.6)');cg.addColorStop(1,'rgba(0,207,255,0)');
  rctx.beginPath();rctx.arc(cx,cy,7,0,Math.PI*2);rctx.fillStyle=cg;rctx.fill();
  sweepA+=0.016;requestAnimationFrame(drawRadar);
}

function addBlip(d){
  const a=Math.random()*Math.PI*2,dist=0.25+Math.random()*0.5;
  const cc={Missile:'#ff2244',Drone:'#00ff88',Car:'#00cfff',Person:'#ff8800'};
  blips.push({
    nx:Math.cos(a)*dist,ny:Math.sin(a)*dist,
    col:cc[d.predicted_class]||'#00cfff',
    lbl:d.predicted_class.toUpperCase(),
    vx:d.signal.vx||0,vy:d.signal.vy||0,
    born:Date.now()
  });
}

// ── DOPPLER SPECTRUM ──────────────────────────────────────────────
function drawSpectrum(spec){
  if(!spec||!spec.freqs||!spec.freqs.length)return;
  const c=document.getElementById('specC'),ctx=c.getContext('2d');
  c.width=c.parentElement.clientWidth;c.height=c.parentElement.clientHeight;
  const W=c.width,H=c.height,pad={t:28,b:30,l:36,r:16};
  const pw=W-pad.l-pad.r,ph=H-pad.t-pad.b;
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle='#000c1a';ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='rgba(0,80,130,0.3)';ctx.lineWidth=0.5;
  for(let i=0;i<=5;i++){const y=pad.t+ph*i/5;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(pad.l+pw,y);ctx.stroke();}
  for(let i=0;i<=8;i++){const x=pad.l+pw*i/8;ctx.beginPath();ctx.moveTo(x,pad.t);ctx.lineTo(x,pad.t+ph);ctx.stroke();}
  const maxP=Math.max(...spec.power)||1;
  const n=spec.freqs.length,dx=pw/n;
  const fillGrad=ctx.createLinearGradient(0,pad.t,0,pad.t+ph);
  fillGrad.addColorStop(0,'rgba(0,207,255,0.25)');
  fillGrad.addColorStop(0.4,'rgba(0,150,200,0.12)');
  fillGrad.addColorStop(1,'rgba(0,100,160,0.02)');
  ctx.beginPath();
  spec.power.forEach((p,i)=>{
    const x=pad.l+i*dx,y=pad.t+ph-(p/maxP)*ph;
    i===0?ctx.moveTo(x,pad.t+ph):ctx.lineTo(x,y);
  });
  ctx.lineTo(pad.l+(n-1)*dx,pad.t+ph);ctx.closePath();
  ctx.fillStyle=fillGrad;ctx.fill();
  ctx.shadowBlur=6;ctx.shadowColor='rgba(0,207,255,0.5)';
  ctx.beginPath();
  spec.power.forEach((p,i)=>{
    const x=pad.l+i*dx,y=pad.t+ph-(p/maxP)*ph;
    i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
  });
  ctx.strokeStyle='#00cfff';ctx.lineWidth=1.5;ctx.stroke();ctx.shadowBlur=0;
  (spec.all_peaks||[]).forEach((pk,idx)=>{
    if(idx===0)return;
    const fi=spec.freqs.findIndex(f=>Math.abs(f-pk.freq)<0.5*(spec.freqs[1]-spec.freqs[0]+0.001));
    if(fi<0)return;
    const px=pad.l+fi*dx,py=pad.t+ph-(spec.power[fi]||0)/maxP*ph;
    ctx.beginPath();ctx.arc(px,py,3,0,Math.PI*2);
    ctx.fillStyle='rgba(0,207,255,0.5)';ctx.fill();
  });
  const pi2=spec.power.indexOf(Math.max(...spec.power));
  if(pi2>=0){
    const px=pad.l+pi2*dx,py=pad.t+ph-(spec.power[pi2]/maxP)*ph;
    ctx.shadowBlur=12;ctx.shadowColor='rgba(255,34,68,0.8)';
    ctx.beginPath();ctx.arc(px,py,5,0,Math.PI*2);ctx.fillStyle='#ff2244';ctx.fill();ctx.shadowBlur=0;
    ctx.beginPath();ctx.moveTo(px,py+5);ctx.lineTo(px,pad.t+ph);
    ctx.strokeStyle='rgba(255,34,68,0.2)';ctx.lineWidth=1;ctx.setLineDash([3,3]);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle='#ff2244';ctx.font='bold 9px "Share Tech Mono",monospace';ctx.textAlign='center';
    ctx.fillText(spec.peak_freq+'Hz',px,py-10);
    ctx.beginPath();ctx.moveTo(px,pad.t);ctx.lineTo(px,pad.t+ph);
    ctx.strokeStyle='rgba(255,34,68,0.15)';ctx.lineWidth=0.5;ctx.setLineDash([2,4]);ctx.stroke();ctx.setLineDash([]);
  }
  ctx.fillStyle='rgba(0,150,200,0.5)';ctx.font='8px "Share Tech Mono",monospace';
  ctx.textAlign='center';
  ctx.fillText(spec.freqs[0]+'Hz',pad.l,pad.t+ph+18);
  ctx.fillText(spec.freqs[Math.floor(spec.freqs.length/2)]+'Hz',pad.l+pw/2,pad.t+ph+18);
  ctx.fillText(spec.freqs[spec.freqs.length-1]+'Hz',pad.l+pw,pad.t+ph+18);
  ctx.textAlign='left';ctx.fillText('POWER',pad.l,pad.t-8);
}

// ── MICRO DOPPLER ────────────────────────────────────────────────
function drawMicroDoppler(md){
  if(!md||!md.length)return;
  const c=document.getElementById('microC'),ctx=c.getContext('2d');
  c.width=c.parentElement.clientWidth;c.height=c.parentElement.clientHeight;
  const W=c.width,H=c.height;
  ctx.clearRect(0,0,W,H);ctx.fillStyle='#000c1a';ctx.fillRect(0,0,W,H);
  const mn=Math.min(...md),mx=Math.max(...md)||1,rng=mx-mn||1;
  const dx=W/md.length;
  const grad=ctx.createLinearGradient(0,0,W,0);
  grad.addColorStop(0,'#0044aa');grad.addColorStop(0.5,'#00cfff');grad.addColorStop(1,'#aa00ff');
  ctx.beginPath();
  md.forEach((v,i)=>{
    const x=i*dx,y=H-(((v-mn)/rng)*(H-4)+2);
    i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
  });
  ctx.strokeStyle=grad;ctx.lineWidth=1.5;ctx.shadowBlur=4;ctx.shadowColor='#00cfff';ctx.stroke();ctx.shadowBlur=0;
}

// ── TRAJECTORY ───────────────────────────────────────────────────
function resizeTraj(){
  const c=document.getElementById('trajC');
  if(!c.parentElement)return;
  c.width=c.parentElement.clientWidth;c.height=c.parentElement.clientHeight;
}

function drawTrajectory(d){
  const c=document.getElementById('trajC'),ctx=c.getContext('2d');
  resizeTraj();
  const W=c.width,H=c.height;
  ctx.clearRect(0,0,W,H);

  ctx.fillStyle='#f7f9fc';ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='#dde3eb';ctx.lineWidth=0.5;
  for(let x=0;x<W;x+=30){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();}
  for(let y=0;y<H;y+=30){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke();}

  let allX=[0],allY=[0];
  (d.track_positions||[]).forEach(p=>{allX.push(p[0]);allY.push(p[1]);});
  const bp=d.best_trajectory&&d.best_trajectory.pts;
  if(bp&&bp.length){bp.forEach(p=>{allX.push(p.x);allY.push(p.y);});}
  const ic=d.interception;
  if(ic&&ic.found){allX.push(ic.x);allY.push(ic.y);}
  const pad2=50;
  const mnX=Math.min(...allX)-20,mxX=Math.max(...allX)+20;
  const mnY=Math.min(...allY)-20,mxY=Math.max(...allY)+20;
  const scX=(W-2*pad2)/(mxX-mnX||1),scY=(H-2*pad2)/(mxY-mnY||1);
  const sc=Math.min(scX,scY);
  const tx=x=>pad2+(x-mnX)*sc,ty=y=>H-pad2-(y-mnY)*sc;

  ctx.fillStyle='#b8c5d4';ctx.font='9px "Share Tech Mono",monospace';ctx.textAlign='center';
  ctx.fillText('X (m)',W/2,H-8);
  ctx.save();ctx.translate(12,H/2);ctx.rotate(-Math.PI/2);ctx.fillText('Y (m)',0,0);ctx.restore();

  // Candidate trajectories — faint dashed
  const pal=['#dde3eb','#c8d4e0','#b8c5d4','#a8b8cc','#98aabb','#889aaa','#788899'];
  (d.trajectories||[]).forEach((t,i)=>{
    const pts=t.pts;if(!pts||!pts.length)return;
    ctx.beginPath();ctx.moveTo(tx(pts[0].x),ty(pts[0].y));
    pts.forEach(p=>ctx.lineTo(tx(p.x),ty(p.y)));
    ctx.strokeStyle=pal[i%pal.length];ctx.lineWidth=1;
    ctx.setLineDash([4,5]);ctx.stroke();ctx.setLineDash([]);
    const ep=pts[pts.length-1];
    ctx.fillStyle='#b8c5d4';ctx.font='7px "Share Tech Mono",monospace';ctx.textAlign='left';
    ctx.fillText(t.name,tx(ep.x)+4,ty(ep.y));
  });

  // Best trajectory — bold red
  if(bp&&bp.length){
    ctx.beginPath();ctx.moveTo(tx(bp[0].x),ty(bp[0].y));
    bp.forEach(p=>ctx.lineTo(tx(p.x),ty(p.y)));
    ctx.strokeStyle='rgba(232,25,44,0.15)';ctx.lineWidth=6;ctx.stroke();
    ctx.beginPath();ctx.moveTo(tx(bp[0].x),ty(bp[0].y));
    bp.forEach(p=>ctx.lineTo(tx(p.x),ty(p.y)));
    ctx.strokeStyle='#e8192c';ctx.lineWidth=2.5;ctx.stroke();
    const m=Math.floor(bp.length*0.6);
    if(m>0){
      const ang=Math.atan2(ty(bp[m].y)-ty(bp[m-1].y),tx(bp[m].x)-tx(bp[m-1].x));
      ctx.beginPath();ctx.moveTo(tx(bp[m].x),ty(bp[m].y));
      ctx.lineTo(tx(bp[m].x)-14*Math.cos(ang-0.45),ty(bp[m].y)-14*Math.sin(ang-0.45));
      ctx.lineTo(tx(bp[m].x)-14*Math.cos(ang+0.45),ty(bp[m].y)-14*Math.sin(ang+0.45));
      ctx.closePath();ctx.fillStyle='#e8192c';ctx.fill();
    }
    [0.25,0.5,0.75].forEach(frac=>{
      const idx=Math.floor(bp.length*frac);
      const pt=bp[idx];
      if(pt&&pt.spd!==undefined){
        ctx.fillStyle='rgba(232,25,44,0.7)';ctx.font='9px "Share Tech Mono",monospace';ctx.textAlign='left';
        ctx.fillText(pt.spd.toFixed(0)+'m/s',tx(pt.x)+5,ty(pt.y)-5);
      }
    });
    const ep2=bp[bp.length-1];
    ctx.fillStyle='#e8192c';ctx.font='bold 10px "Orbitron",sans-serif';ctx.textAlign='left';
    ctx.fillText(d.best_trajectory.name,tx(ep2.x)+6,ty(ep2.y));
  }

  // Observed track — blue
  const tr=d.track_positions;
  if(tr&&tr.length){
    ctx.beginPath();ctx.moveTo(tx(tr[0][0]),ty(tr[0][1]));
    tr.forEach(p=>ctx.lineTo(tx(p[0]),ty(p[1])));
    ctx.strokeStyle='rgba(0,87,255,0.15)';ctx.lineWidth=5;ctx.stroke();
    ctx.beginPath();ctx.moveTo(tx(tr[0][0]),ty(tr[0][1]));
    tr.forEach(p=>ctx.lineTo(tx(p[0]),ty(p[1])));
    ctx.strokeStyle='#0057ff';ctx.lineWidth=2;ctx.stroke();
    tr.forEach((p,i)=>{
      if(i%3!==0)return;
      ctx.beginPath();ctx.arc(tx(p[0]),ty(p[1]),2.5,0,Math.PI*2);
      ctx.fillStyle='#0057ff';ctx.fill();
    });
    const l=tr[tr.length-1];
    ctx.beginPath();ctx.arc(tx(l[0]),ty(l[1]),7,0,Math.PI*2);ctx.fillStyle='rgba(232,25,44,0.15)';ctx.fill();
    ctx.beginPath();ctx.arc(tx(l[0]),ty(l[1]),4,0,Math.PI*2);ctx.fillStyle='#e8192c';ctx.fill();
    ctx.font='13px sans-serif';ctx.textAlign='center';
    ctx.fillText('🚀',tx(l[0]),ty(l[1])-14);
  }

  // Interceptor base
  const bx=tx(0),by2=ty(0);
  ctx.beginPath();ctx.moveTo(bx,by2+11);ctx.lineTo(bx-8,by2+11);ctx.lineTo(bx,by2-5);ctx.lineTo(bx+8,by2+11);
  ctx.closePath();ctx.fillStyle='rgba(0,87,255,0.8)';ctx.fill();
  ctx.strokeStyle='#0057ff';ctx.lineWidth=1.5;ctx.stroke();
  ctx.fillStyle='#7a8fa8';ctx.font='9px "Share Tech Mono",monospace';ctx.textAlign='left';
  ctx.fillText('Interceptor base',bx+12,by2+5);
  ctx.beginPath();ctx.arc(bx,by2,50*sc,0,Math.PI*2);
  ctx.strokeStyle='rgba(0,87,255,0.15)';ctx.lineWidth=1;ctx.setLineDash([4,4]);ctx.stroke();ctx.setLineDash([]);

  // Intercept point
  if(ic&&ic.found){
    const ix=tx(ic.x),iy=ty(ic.y);
    [18,11,5].forEach((r,i)=>{
      ctx.beginPath();ctx.arc(ix,iy,r,0,Math.PI*2);
      ctx.strokeStyle=`rgba(0,168,84,${0.12+i*0.35})`;ctx.lineWidth=i===2?2.5:1;ctx.stroke();
    });
    ctx.beginPath();ctx.arc(ix,iy,5,0,Math.PI*2);ctx.fillStyle='#00a854';ctx.fill();
    [[-12,0],[12,0],[0,-12],[0,12]].forEach(([dx2,dy2])=>{
      ctx.beginPath();ctx.moveTo(ix+dx2*0.4,iy+dy2*0.4);ctx.lineTo(ix+dx2,iy+dy2);
      ctx.strokeStyle='#00a854';ctx.lineWidth=2;ctx.stroke();
    });
    ctx.fillStyle='rgba(255,255,255,0.95)';
    ctx.strokeStyle='rgba(0,168,84,0.3)';ctx.lineWidth=1;
    const bw2=128,bh2=38;const tx3=ix+14,ty3=iy-30;
    if(ctx.roundRect)ctx.roundRect(tx3,ty3,bw2,bh2,4);
    else{ctx.beginPath();ctx.rect(tx3,ty3,bw2,bh2);}
    ctx.fill();ctx.stroke();
    ctx.fillStyle='#00a854';ctx.font='bold 10px "Orbitron",sans-serif';ctx.textAlign='left';
    ctx.fillText('Intercept T+'+ic.time_s+'s',tx3+7,ty3+14);
    ctx.fillStyle='#7a8fa8';ctx.font='9px "Share Tech Mono",monospace';
    ctx.fillText(ic.dist_m+'m · '+ic.missile_spd.toFixed(0)+'m/s',tx3+7,ty3+28);
    ctx.beginPath();ctx.moveTo(bx,by2);ctx.lineTo(ix,iy);
    ctx.strokeStyle='rgba(0,87,255,0.25)';ctx.lineWidth=1;ctx.setLineDash([5,4]);ctx.stroke();ctx.setLineDash([]);

    // Interceptor launch arc
    const dist_px=Math.sqrt((ix-bx)*(ix-bx)+(iy-by2)*(iy-by2))||1;
    const c1x=bx,c1y=by2-dist_px*0.60;
    const sideOff=(ix>=bx)?Math.max(dist_px*0.35,50):-Math.max(dist_px*0.35,50);
    const c2x=ix+sideOff,c2y=iy;

    function cbPt(t,x0,y0,x1,y1,x2,y2,x3,y3){
      const u=1-t;
      return{x:u*u*u*x0+3*u*u*t*x1+3*u*t*t*x2+t*t*t*x3,
             y:u*u*u*y0+3*u*u*t*y1+3*u*t*t*y2+t*t*t*y3};
    }
    function cbTan(t,x0,y0,x1,y1,x2,y2,x3,y3){
      const u=1-t;
      return{dx:3*(u*u*(x1-x0)+2*u*t*(x2-x1)+t*t*(x3-x2)),
             dy:3*(u*u*(y1-y0)+2*u*t*(y2-y1)+t*t*(y3-y2))};
    }

    ctx.beginPath();ctx.moveTo(bx,by2);
    ctx.bezierCurveTo(c1x,c1y,c2x,c2y,ix,iy);
    ctx.shadowBlur=24;ctx.shadowColor='rgba(0,255,136,0.5)';
    ctx.strokeStyle='rgba(0,255,136,0.15)';ctx.lineWidth=14;ctx.stroke();ctx.shadowBlur=0;
    ctx.beginPath();ctx.moveTo(bx,by2);
    ctx.bezierCurveTo(c1x,c1y,c2x,c2y,ix,iy);
    ctx.shadowBlur=12;ctx.shadowColor='rgba(0,255,136,0.7)';
    ctx.strokeStyle='rgba(0,255,136,0.35)';ctx.lineWidth=6;ctx.stroke();ctx.shadowBlur=0;
    ctx.beginPath();ctx.moveTo(bx,by2);
    ctx.bezierCurveTo(c1x,c1y,c2x,c2y,ix,iy);
    ctx.shadowBlur=8;ctx.shadowColor='rgba(0,255,136,0.9)';
    ctx.strokeStyle='#00ff88';ctx.lineWidth=2.5;
    ctx.setLineDash([10,5]);ctx.stroke();ctx.setLineDash([]);ctx.shadowBlur=0;

    [0.25,0.5,0.75].forEach((t,ti)=>{
      const pt=cbPt(t,bx,by2,c1x,c1y,c2x,c2y,ix,iy);
      if(ti===1){
        const tn=cbTan(t,bx,by2,c1x,c1y,c2x,c2y,ix,iy);
        const ang=Math.atan2(tn.dy,tn.dx);
        ctx.save();ctx.translate(pt.x,pt.y);ctx.rotate(ang+Math.PI/2);
        ctx.shadowBlur=16;ctx.shadowColor='#00ff88';
        ctx.fillStyle='#00ff88';
        ctx.beginPath();ctx.moveTo(0,-13);ctx.lineTo(5,8);ctx.lineTo(-5,8);ctx.closePath();ctx.fill();
        ctx.fillStyle='#00aa55';
        ctx.beginPath();ctx.moveTo(-5,4);ctx.lineTo(-12,12);ctx.lineTo(-5,8);ctx.closePath();ctx.fill();
        ctx.beginPath();ctx.moveTo(5,4);ctx.lineTo(12,12);ctx.lineTo(5,8);ctx.closePath();ctx.fill();
        const eg=ctx.createRadialGradient(0,10,0,0,10,10);
        eg.addColorStop(0,'rgba(0,255,136,0.9)');eg.addColorStop(1,'rgba(0,255,136,0)');
        ctx.beginPath();ctx.arc(0,10,10,0,Math.PI*2);ctx.fillStyle=eg;ctx.fill();
        ctx.shadowBlur=0;ctx.restore();
      } else {
        ctx.beginPath();ctx.arc(pt.x,pt.y,3.5,0,Math.PI*2);
        ctx.fillStyle=ti===0?'rgba(0,255,136,0.5)':'rgba(0,255,136,0.8)';ctx.fill();
      }
    });

    const launchAng=Math.atan2(c1y-by2,c1x-bx);
    const arrowLen=Math.min(55,dist_px*0.25);
    const axE=bx+Math.cos(launchAng)*arrowLen,ayE=by2+Math.sin(launchAng)*arrowLen;
    const wBrg=ic.bearing_deg!==undefined?ic.bearing_deg:((Math.atan2(ic.y,ic.x)*180/Math.PI+360)%360);
    const wCard=ic.bearing_card||['N','NE','E','SE','S','SW','W','NW'][Math.round(wBrg/45)%8];
    ctx.shadowBlur=20;ctx.shadowColor='#00ff88';
    ctx.beginPath();ctx.moveTo(bx,by2);ctx.lineTo(axE,ayE);
    ctx.strokeStyle='#00ff88';ctx.lineWidth=3;ctx.stroke();
    ctx.beginPath();ctx.moveTo(axE,ayE);
    ctx.lineTo(axE-14*Math.cos(launchAng-0.42),ayE-14*Math.sin(launchAng-0.42));
    ctx.lineTo(axE-14*Math.cos(launchAng+0.42),ayE-14*Math.sin(launchAng+0.42));
    ctx.closePath();ctx.fillStyle='#00ff88';ctx.fill();ctx.shadowBlur=0;
    const lblX=axE+Math.cos(launchAng+Math.PI/2)*22,lblY=ayE+Math.sin(launchAng+Math.PI/2)*22;
    ctx.shadowBlur=8;ctx.shadowColor='#00ff88';
    ctx.fillStyle='#00ff88';ctx.font='bold 10px "Orbitron",monospace';ctx.textAlign='center';
    ctx.fillText('FIRE',lblX,lblY);
    ctx.fillStyle='rgba(0,230,150,0.85)';ctx.font='bold 8px "Share Tech Mono",monospace';
    ctx.fillText(wBrg.toFixed(1)+'° ('+wCard+')',lblX,lblY+13);
    ctx.shadowBlur=0;

    // Launch panel
    const pW=220,pH=106,pX=12,pY=H-pH-12;
    ctx.fillStyle='rgba(0,5,14,0.95)';ctx.lineWidth=1;
    ctx.shadowBlur=18;ctx.shadowColor='rgba(0,255,136,0.3)';
    ctx.beginPath();ctx.rect(pX,pY,pW,pH);ctx.fill();
    ctx.strokeStyle='rgba(0,255,136,0.5)';ctx.beginPath();ctx.rect(pX,pY,pW,pH);ctx.stroke();
    ctx.shadowBlur=0;
    ctx.fillStyle='#00ff88';ctx.fillRect(pX,pY,3,pH);
    ctx.fillStyle='rgba(0,255,136,0.3)';ctx.fillRect(pX+3,pY,pW-3,1);
    ctx.fillStyle='#00ff88';ctx.font='bold 8px "Orbitron",monospace';ctx.textAlign='left';
    ctx.shadowBlur=8;ctx.shadowColor='rgba(0,255,136,0.6)';
    ctx.fillText('🚀  INTERCEPTOR LAUNCH ORDER',pX+10,pY+16);ctx.shadowBlur=0;
    ctx.beginPath();ctx.moveTo(pX+10,pY+22);ctx.lineTo(pX+pW-10,pY+22);
    ctx.strokeStyle='rgba(0,255,136,0.18)';ctx.lineWidth=0.5;ctx.stroke();
    const pRows=[
      ['FIRE BEARING',  wBrg.toFixed(1)+'°   ('+wCard+')'],
      ['TIME TO KILL',  'T + '+ic.time_s+' s'],
      ['INTERCEPT DIST',ic.dist_m+' m'],
      ['ENEMY SPEED',   ic.missile_spd.toFixed(0)+' m/s'],
    ];
    pRows.forEach(([k,v],i)=>{
      const ry=pY+37+i*18;
      ctx.fillStyle='rgba(0,170,110,0.6)';ctx.font='7px "Share Tech Mono",monospace';
      ctx.fillText(k,pX+10,ry);
      ctx.fillStyle='rgba(80,255,180,1)';ctx.font='bold 10px "Share Tech Mono",monospace';
      ctx.fillText(v,pX+110,ry);
    });
  }
  ctx.textAlign='left';
}

// ── HEATMAP ──────────────────────────────────────────────────────
function drawHeatmap(data){
  if(!data||!data.length)return;
  const c=document.getElementById('heatC'),ctx=c.getContext('2d');
  const rows=data.length,cols=(data[0]||[]).length;
  c.width=cols;c.height=rows;
  const img=ctx.createImageData(cols,rows);
  let mn=Infinity,mx=-Infinity;
  data.forEach(r=>r.forEach(v=>{if(v<mn)mn=v;if(v>mx)mx=v;}));
  const rng=mx-mn||1;
  data.forEach((row,ri)=>row.forEach((v,ci)=>{
    const t=(v-mn)/rng;
    let r2,g2,b2;
    if(t<0.25){r2=68;g2=Math.round(1+t*4*60);b2=84;}
    else if(t<0.5){r2=Math.round(68+(t-0.25)*4*130);g2=Math.round(61+(t-0.25)*4*120);b2=Math.round(84-(t-0.25)*4*50);}
    else if(t<0.75){r2=Math.round(198+(t-0.5)*4*57);g2=Math.round(181+(t-0.5)*4*30);b2=Math.round(34-(t-0.5)*4*34);}
    else{r2=Math.round(255-(t-0.75)*4*10);g2=Math.round(211+(t-0.75)*4*44);b2=Math.round(0);}
    const idx=(ri*cols+ci)*4;
    img.data[idx]=r2;img.data[idx+1]=g2;img.data[idx+2]=b2;img.data[idx+3]=255;
  }));
  ctx.putImageData(img,0,0);
}

// ── DETECTION LOG ─────────────────────────────────────────────────
function addLog(d){
  const list=document.getElementById('dl'),emp=list.querySelector('.empty');if(emp)emp.remove();
  const ck=d.predicted_class.toLowerCase();
  const div=document.createElement('div');div.className='det '+ck+' fadeIn';
  const t=d.timestamp.split('T')[1].split('.')[0];
  div.innerHTML=`
    <div class="det-h">
      <div class="det-cls ${ck}">${d.predicted_class.toUpperCase()}</div>
      <div class="det-conf">${(d.confidence*100).toFixed(1)}%</div>
    </div>
    <div class="det-m">${t} · ${d.signal.range_m}m · SNR ${d.signal.snr_db}dB</div>
    <div class="det-m">${d.filename}</div>`;
  div.onclick=()=>{lastData=d;showResult(d);};
  list.insertBefore(div,list.firstChild);
  while(list.children.length>30)list.removeChild(list.lastChild);
}

// ── INIT ──────────────────────────────────────────────────────────
window.addEventListener('load',()=>{resizeRadar();drawRadar();resizeTraj();});
</script>
</body></html>"""

@app.get("/",response_class=HTMLResponse)
def dashboard():return HTMLResponse(content=HTML)

if __name__=="__main__":
    def ob():
        import time;time.sleep(1.5);webbrowser.open("http://localhost:8000")
    threading.Thread(target=ob,daemon=True).start()
    log.info("Starting detection at http://localhost:8000")
    uvicorn.run(app,host="0.0.0.0",port=8000,log_level="warning")
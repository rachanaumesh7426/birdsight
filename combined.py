import os, re, subprocess, tempfile
import imageio_ffmpeg
from image_model import names
from video_model import video_avg_probs
from audio_model import predict_audio

MIN_AUDIO = 0.50     # ignore audio detections below 50% confidence
MIN_IMAGE = 0.10     # ignore image groups below 10% total probability
SYN = {"raven": "crow", "rook": "crow", "jackdaw": "crow"}

def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[-_']", " ", s.lower())).strip()

def group_of(name):
    """Group birds by the last word of the name: American Crow, House Crow -> crow."""
    w = norm(name).split()[-1]
    return SYN.get(w, w)

def extract_audio(video_path):
    out = os.path.join(tempfile.mkdtemp(), "audio.wav")
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([exe, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "48000", out],
                   capture_output=True)
    return out if os.path.exists(out) and os.path.getsize(out) > 1000 else None

def predict_combined(video_path):
    if video_path is None:
        return [], "Upload a video first."

    # image side: total probability per group, plus the best species in it
    probs, _ = video_avg_probs(video_path)
    img = {}
    if probs is not None:
        for i, n in enumerate(names):
            g, p = group_of(n), float(probs[i])
            e = img.setdefault(g, [0.0, n, 0.0])
            e[0] += p
            if p > e[2]:
                e[1], e[2] = n, p

    # audio side: best detection per group
    aud = {}
    wav = extract_audio(video_path)
    if wav:
        aud_top, _ = predict_audio(wav)
        for sp, conf in aud_top.items():
            if conf < MIN_AUDIO:
                continue
            g = group_of(sp)
            if g not in aud or conf > aud[g][1]:
                aud[g] = (sp, conf)

    img_hits = {g for g, e in img.items() if e[0] >= MIN_IMAGE}
    rows = []
    for g in img_hits | set(aud):
        i_tot = img[g][0] if g in img_hits else 0.0
        a_conf = aud[g][1] if g in aud else 0.0
        img_txt = f"{img[g][1]} ({i_tot:.0%})" if g in img_hits else ("n/a" if g not in img else "-")
        aud_txt = f"{aud[g][0]} ({a_conf:.0%})" if g in aud else "-"
        score = (i_tot + a_conf) / 2 if (g in img_hits and g in aud) else max(i_tot, a_conf)
        rows.append([g.title(), img_txt, aud_txt, f"{score:.0%}", score])
    rows.sort(key=lambda r: r[4], reverse=True)
    table = [r[:4] for r in rows]

    shared = [g for g in aud if g in img_hits]
    if shared:
        g = max(shared, key=lambda x: img[x][0] + aud[x][1])
        verdict = (f"Image and audio agree on a {g}: image says {img[g][1]}, "
                   f"audio says {aud[g][0]}.")
        others = [f"{aud[x][0]} ({aud[x][1]:.0%})" for x in aud if x != g]
        if others:
            verdict += " Audio also detected: " + ", ".join(others) + "."
    elif aud and img_hits:
        top_i = max(img_hits, key=lambda x: img[x][0])
        top_a = max(aud, key=lambda x: aud[x][1])
        verdict = (f"No overlap. Image says {img[top_i][1]}, audio says {aud[top_a][0]}.")
    elif aud:
        top_a = max(aud, key=lambda x: aud[x][1])
        verdict = f"Audio identifies {aud[top_a][0]}. The image model found no confident match."
    elif img_hits:
        top_i = max(img_hits, key=lambda x: img[x][0])
        verdict = (f"Image says {img[top_i][1]}. No confident bird sound was found, "
                   f"so this is image only.")
    else:
        verdict = "Could not identify a bird in this video."
    return table, verdict
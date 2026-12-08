import os, re, subprocess, tempfile
import imageio_ffmpeg
from image_model import names
from video_model import video_avg_probs
from audio_model import predict_audio

def norm(s):
    """Match names across the two models: 'Red-bellied' == 'Red bellied'."""
    return re.sub(r"\s+", " ", re.sub(r"[-_']", " ", s.lower())).strip()

def extract_audio(video_path):
    out = os.path.join(tempfile.mkdtemp(), "audio.wav")
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([exe, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "48000", out],
                   capture_output=True)
    return out if os.path.exists(out) and os.path.getsize(out) > 1000 else None

def predict_combined(video_path):
    if video_path is None:
        return [], "Upload a video first."

    probs, _ = video_avg_probs(video_path)
    img_all = {norm(names[i]): float(probs[i]) for i in range(200)} if probs is not None else {}
    img_top = sorted(img_all.items(), key=lambda kv: kv[1], reverse=True)[:5]

    wav = extract_audio(video_path)
    aud = {}
    if wav:
        aud_top, _ = predict_audio(wav)
        aud = {norm(k): (k, v) for k, v in aud_top.items()}

    display = {norm(n): n for n in names}
    keys = [k for k, _ in img_top] + [k for k in aud if k not in dict(img_top)]

    rows = []
    for k in keys:
        a = aud[k][1] if k in aud else 0.0
        label = display.get(k) or (aud[k][0] if k in aud else k)
        if k in img_all:                      # both models know this species
            i = img_all[k]
            comb = (i + a) / 2
            img_txt = f"{i:.0%}"
        else:                                 # only audio knows it
            comb = a
            img_txt = "n/a"
        rows.append([label, img_txt, f"{a:.0%}", f"{comb:.0%}", comb])
    rows.sort(key=lambda r: r[4], reverse=True)
    table = [r[:4] for r in rows]

    if img_top and aud:
        top_img = img_top[0][0]
        top_aud = max(aud, key=lambda k: aud[k][1])
        if top_img == top_aud:
            verdict = f"Image and audio agree: {display[top_img]}"
        elif top_aud not in img_all:
            verdict = (f"Audio identifies {aud[top_aud][0]}, which is outside the image "
                       f"model's 200 species. Image model's best guess: {display[top_img]}.")
        else:
            verdict = (f"Image says {display[top_img]}, audio says {aud[top_aud][0]} "
                       f"(they disagree)")
    elif img_top:
        verdict = "No usable audio found in this video, so this is image only."
    else:
        verdict = "Could not read this video."
    return table, verdict
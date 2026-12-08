import cv2, torch
from PIL import Image
from image_model import predict_probs, names

def video_avg_probs(path, max_frames=30):
    """Returns (average probabilities over 200 species, log lines) or (None, message)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(int(fps), 1)              # one frame per second
    total, n, i, log = torch.zeros(200), 0, 0, []
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            p = predict_probs(img)
            total += p
            n += 1
            log.append(f"{i // step}s: {names[p.argmax()]} ({p.max():.0%})")
        i += 1
    cap.release()
    if n == 0:
        return None, ["Could not read this video."]
    return total / n, log

def predict_video(path, max_frames=30):
    if path is None:
        return {}, "Upload a video first."
    avg, log = video_avg_probs(path, max_frames)
    if avg is None:
        return {}, log[0]
    top = avg.topk(5)
    return {names[j]: float(v) for v, j in zip(top.values, top.indices)}, "\n".join(log)
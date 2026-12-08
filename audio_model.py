import csv, os, tempfile
import birdnet

_model = None

def _get_model():
    global _model
    if _model is None:
        _model = birdnet.load("acoustic", "3.0", "onnx")
    return _model

def predict_audio(path):
    if path is None:
        return {}, "Upload a sound clip first."
    preds = _get_model().predict(path)

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "p.csv")
        preds.to_csv(out)
        with open(out, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    if not rows:
        return {}, "No bird sound detected with enough confidence."

    best, log = {}, []
    for r in rows:
        common = r["species_name"].split("_", 1)[-1]
        conf = float(r["confidence"])
        best[common] = max(best.get(common, 0), conf)
        log.append(f'{r["start_time"][3:8]}-{r["end_time"][3:8]}: {common} ({conf:.0%})')

    top = dict(sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:5])
    return top, "\n".join(log)
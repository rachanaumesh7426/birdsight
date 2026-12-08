import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models, transforms

names = [l.strip().split(' ', 1)[1].split('.', 1)[1].replace('_', ' ')
         for l in open('models/classes.txt')]

model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(1280, 200)
model.load_state_dict(torch.load('models/best.pt', map_location='cpu'))
model.eval()

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def predict_probs(img):
    """Takes a PIL image, returns probabilities for all 200 species."""
    x = tf(img.convert('RGB')).unsqueeze(0)
    with torch.no_grad():
        return F.softmax(model(x), 1)[0]

def predict_image(img):
    """Takes a PIL image, returns {species: probability} for the top 5."""
    p = predict_probs(img)
    top = p.topk(5)
    return {names[i]: float(v) for v, i in zip(top.values, top.indices)}
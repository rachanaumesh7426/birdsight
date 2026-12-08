import sys, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

names = [l.strip().split(' ',1)[1].split('.',1)[1].replace('_',' ')
         for l in open('models/classes.txt')]

model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(1280, 200)
model.load_state_dict(torch.load('models/best.pt', map_location='cpu'))
model.eval()

tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

img = Image.open(sys.argv[1]).convert('RGB')
with torch.no_grad():
    p = F.softmax(model(tf(img).unsqueeze(0)), 1)[0]
for v, i in zip(*p.topk(5)):
    print(f'{names[i]}: {v:.1%}')
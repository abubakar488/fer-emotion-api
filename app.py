import os, io, gdown, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

EMOTIONS   = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
GDRIVE_ID  = os.environ.get('GDRIVE_FILE_ID', '')
MODEL_PATH = 'best_model.pth'
device     = torch.device('cpu')

class EmotionRecognizer(nn.Module):
    def __init__(self, num_classes=7, dropout=0.4):
        super().__init__()
        backbone = models.mobilenet_v2(weights=None)
        self.features   = backbone.features
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.BatchNorm1d(1280), nn.Dropout(dropout),
            nn.Linear(1280, 512), nn.ReLU(),
            nn.BatchNorm1d(512),  nn.Dropout(dropout * 0.5),
            nn.Linear(512, 128),  nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def load_model():
    if not os.path.exists(MODEL_PATH):
        print('Downloading model from Google Drive...')
        gdown.download(f'https://drive.google.com/uc?id={GDRIVE_ID}', MODEL_PATH, quiet=False)
    m  = EmotionRecognizer()
    ck = torch.load(MODEL_PATH, map_location=device)
    m.load_state_dict(ck['model_state_dict'])
    m.eval()
    print(f"Model loaded! Val Acc: {ck.get('val_acc', 0):.2f}%")
    return m

model = load_model()
app   = Flask(__name__)
CORS(app)

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model': 'MobileNetV2-FER2013'})

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image'}), 400
    try:
        img  = Image.open(io.BytesIO(request.files['image'].read())).convert('RGB')
        inp  = val_transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = F.softmax(model(inp), dim=1).squeeze().cpu().numpy().tolist()
        idx = int(np.argmax(probs))
        return jsonify({'predicted_emotion': EMOTIONS[idx],
                        'confidence': round(probs[idx], 4),
                        'probs': [round(p, 4) for p in probs],
                        'all_emotions': EMOTIONS})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))

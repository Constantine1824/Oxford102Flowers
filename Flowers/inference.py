import torch
import torch.nn as nn
from torchvision import transforms
from .transformer import test_transform
from .trainer import FlowersCNN
from PIL import Image
import json


class FlowersPredictor:
    def __init__(self, model_path, device='cpu'):
        self.device = device
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = FlowersCNN()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        self.num_classes = checkpoint.get('num_classes', 102)
        self.class_names = checkpoint.get('class_names', [f'Class_{i}' for i in range(self.num_classes)])
        self.transform = test_transform

    def _preprocess_image(self, img):
        if isinstance(img, str):
            image = Image.open(img).convert('RGB')
        else:
            image = img.convert('RGB')
        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze(0)
        return image_tensor

    def predict(self, image, top_k=5):
        image_tensor = self._preprocess_image(image)
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        top_probs, top_indices = torch.topk(probabilities, top_k)
        top_probs = top_probs.cpu().numpy()[0]
        top_indices = top_indices.cpu().numpy()[0]

        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            predictions.append({
                'class' : self.class_names[idx],
                'probability' : float(prob),
                'confidence' : float(prob * 100)
            }
        )
        return {
            'top_prediction' : predictions[0],
            'all_predictions' : predictions
        }
    
    def predict_json(self, image, top_k):
        return json.dumps(self.predict(image, top_k), indent=2)
import torch
from torchvision import transforms
from PIL import Image
from model import ChestXrayModel
from dataset import CLASSES
import os

class XrayPredictor:
    def __init__(self, model_path='xray_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load the model
        self.model = ChestXrayModel(num_classes=len(CLASSES)).to(self.device)
        
        # If model exists, load weights
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
            print(f"Loaded trained weights from {model_path}")
        else:
            print(f"Warning: {model_path} not found. Using untrained weights.")
            
        self.model.eval()
        
        # Same transform as validation
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def predict(self, image_path, threshold=0.5, fallback_top_k=3, return_scores=False):
        """
        Takes an image path and returns a list of predicted diseases.
        If probabilities of all diseases are below threshold, returns top-k probable diseases.
        When return_scores is True, returns (disease, probability) pairs instead of names only.
        """
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error opening image: {e}")
            return [("Error loading image", 0.0)] if return_scores else ["Error loading image"]
            
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.sigmoid(outputs).cpu().numpy()[0]
            
        predicted_classes = []
        for i, prob in enumerate(probs):
            if prob > threshold:
                predicted_classes.append((CLASSES[i], float(prob)))
                
        if len(predicted_classes) == 0:
            # Fallback: still return likely disease names even with low confidence.
            top_indices = probs.argsort()[::-1][:fallback_top_k]
            top_predictions = [(CLASSES[i], float(probs[i])) for i in top_indices]
            return top_predictions if return_scores else [label for label, _ in top_predictions]
            
        return predicted_classes if return_scores else [label for label, _ in predicted_classes]

if __name__ == '__main__':
    # Test on a dummy image if exists
    test_image = "images/00000001_000.png"
    if os.path.exists(test_image):
        predictor = XrayPredictor()
        predictions = predictor.predict(test_image)
        print(f"Predictions for {test_image}: {predictions}")

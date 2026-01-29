import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os
import sys

def get_model(num_classes):
    """
    Rebuilds the EfficientNet_V2_S architecture.
    The number of classes will automatically be 115 based on .npy file.
    """
    model = models.efficientnet_v2_s()
    
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def predict_arabic(image_path, model_path, classes_path):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
    if not os.path.exists(classes_path):
        print(f"Error: Classes file '{classes_path}' not found.")
        return
    
    
    classes = np.load(classes_path, allow_pickle=True)
    num_classes = len(classes)

    
    model = get_model(num_classes)
    
    if not os.path.exists(model_path):
        print(f"Error: Model weights '{model_path}' not found.")
        return

    
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3), 
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return

    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)
    except Exception as e:
        print(f"Error processing image: {e}")
        return

    
    with torch.no_grad():
        outputs = model(input_tensor)
        
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        conf, predicted = torch.max(probabilities, 0)
        
    final_char = classes[predicted.item()]
    return final_char, conf.item()

if __name__ == "__main__":
    
    MODEL_PATH = 'Models/best_arabic_model.pth'
    CLASSES_PATH = 'arabic_classes.npy'

    if len(sys.argv) > 1:
        img_to_test = sys.argv[1]
    else:
        
        img_to_test = 'Tests/image5.png' 

    print(f"Analyzing Arabic Character: {img_to_test}")
    
    result, confidence = predict_arabic(img_to_test, MODEL_PATH, CLASSES_PATH)
    
    if result:
        print(f"\n" + "="*40)
        print(f" PREDICTED FORM: {result}")
        print(f" CONFIDENCE:     {confidence*100:.2f}%")
        print("="*40)
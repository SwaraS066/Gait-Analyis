import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import filedialog
import tkinter as tk

# ============================================
# STEP 1: DEFINE THE SAME MODEL ARCHITECTURE
# ============================================

class GaitCNN(nn.Module):
    def __init__(self):
        super(GaitCNN, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 16 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 9)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# ============================================
# STEP 2: LOAD THE TRAINED MODEL
# ============================================

print("=" * 50)
print("GAIT ANALYSIS - PREDICTION WITH CORRECTIVE ARROWS")
print("=" * 50)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🔧 Using device: {device}")

# Load model
model = GaitCNN().to(device)
model.load_state_dict(torch.load("gait_analysis_model.pth", map_location=device))
model.eval()
print("✅ Model loaded successfully!")

# Class names
class_names = [
    "Normal foot",
    "Left foot forward leaned",
    "Right foot forward leaned",
    "Left foot backward leaned",
    "Right foot backward leaned",
    "Left sided lean",
    "Right sided lean",
    "Left foot twisted",
    "Right foot twisted"
]

# ============================================
# STEP 3: FUNCTION TO DRAW CORRECTIVE ARROWS
# ============================================

def draw_corrective_arrows(image, predicted_class):
    """Draw arrows on the image showing how to correct gait"""
    
    img_with_arrows = image.copy()
    height, width = img_with_arrows.shape[:2]
    
    # Different arrows for different problems
    if predicted_class == 0:  # Normal foot
        cv2.putText(img_with_arrows, "✓ GOOD GAIT - Keep walking normally!", 
                   (width//6, height//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    elif predicted_class == 1:  # Left foot forward leaned
        start = (width//4, height//2)
        end = (width//4, height//2 + 100)
        cv2.arrowedLine(img_with_arrows, start, end, (255, 0, 0), 5, tipLength=0.3)
        cv2.putText(img_with_arrows, "Shift left foot backward", 
                   (width//8, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    elif predicted_class == 2:  # Right foot forward leaned
        start = (3*width//4, height//2)
        end = (3*width//4, height//2 + 100)
        cv2.arrowedLine(img_with_arrows, start, end, (255, 0, 0), 5, tipLength=0.3)
        cv2.putText(img_with_arrows, "Shift right foot backward", 
                   (width//2, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    elif predicted_class == 3:  # Left foot backward leaned
        start = (width//4, height//2 + 100)
        end = (width//4, height//2)
        cv2.arrowedLine(img_with_arrows, start, end, (0, 0, 255), 5, tipLength=0.3)
        cv2.putText(img_with_arrows, "Shift left foot forward", 
                   (width//8, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    elif predicted_class == 4:  # Right foot backward leaned
        start = (3*width//4, height//2 + 100)
        end = (3*width//4, height//2)
        cv2.arrowedLine(img_with_arrows, start, end, (0, 0, 255), 5, tipLength=0.3)
        cv2.putText(img_with_arrows, "Shift right foot forward", 
                   (width//2, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    elif predicted_class == 5:  # Left sided lean
        start = (width//4, height//2)
        end = (width//2, height//2)
        cv2.arrowedLine(img_with_arrows, start, end, (255, 165, 0), 5, tipLength=0.3)
        cv2.putText(img_with_arrows, "Shift weight to right side", 
                   (width//3, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
    
    elif predicted_class == 6:  # Right sided lean
        start = (3*width//4, height//2)
        end = (width//2, height//2)
        cv2.arrowedLine(img_with_arrows, start, end, (255, 165, 0), 5, tipLength=0.3)
        cv2.putText(img_with_arrows, "Shift weight to left side", 
                   (width//3, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
    
    elif predicted_class == 7:  # Left foot twisted
        center = (width//4, height//2 + 50)
        cv2.ellipse(img_with_arrows, center, (50, 30), 0, 0, 270, (0, 255, 255), 3)
        cv2.putText(img_with_arrows, "Straighten left foot alignment", 
                   (width//8, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    elif predicted_class == 8:  # Right foot twisted
        center = (3*width//4, height//2 + 50)
        cv2.ellipse(img_with_arrows, center, (50, 30), 0, 0, 270, (0, 255, 255), 3)
        cv2.putText(img_with_arrows, "Straighten right foot alignment", 
                   (width//2, height//4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return img_with_arrows

# ============================================
# STEP 4: FUNCTION TO PREDICT ON AN IMAGE
# ============================================

def predict_image(image_path):
    """Load image, predict, and show with corrective arrows"""
    
    print(f"\n📂 Loading image...")
    
    # Load and preprocess image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Error: Could not load image")
        return
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    original_img = img_rgb.copy()
    
    # Preprocess for model
    img_resized = cv2.resize(img_rgb, (128, 256))
    img_normalized = img_resized / 255.0
    img_tensor = torch.tensor(img_normalized, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        probabilities = torch.softmax(outputs, 1)[0]
        confidence = probabilities[predicted].item() * 100
    
    predicted_class = predicted.item()
    class_name = class_names[predicted_class]
    
    print(f"✅ Prediction: {class_name}")
    print(f"📊 Confidence: {confidence:.2f}%")
    
    # Draw corrective arrows
    result_img = draw_corrective_arrows(original_img, predicted_class)
    
    # Show the result
    plt.figure(figsize=(10, 12))
    
    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.title("Original Pressure Map")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(result_img)
    plt.title(f"Corrective Feedback: {class_name}\nConfidence: {confidence:.1f}%")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return predicted_class, class_name, confidence

# ============================================
# STEP 5: SELECT IMAGE BY CLICKING
# ============================================

print("\n" + "=" * 50)
print("📸 GAIT ANALYSIS SYSTEM - READY")
print("=" * 50)

# Open file dialog to select image
print("\n🔍 A file window will open. Select your pressure map image...")
print("   (If window doesn't open, look behind this window)")

root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)  # Bring window to front

image_path = filedialog.askopenfilename(
    title="Select a pressure map image",
    filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
)

root.destroy()

if image_path:
    print(f"📂 Selected: {image_path}")
    predict_image(image_path)
else:
    print("❌ No image selected.")
    print("💡 Tip: Make sure you have a pressure map image saved on your computer")

print("\n" + "=" * 50)
print("✅ Analysis complete!")
print("=" * 50)
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

print("=" * 50)
print("GAIT ANALYSIS AI MODEL - TRAINING (PyTorch)")
print("=" * 50)

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🔧 Using device: {device}")

# ============================================
# STEP 1: LOAD ALL IMAGES
# ============================================

print("\n📂 Loading images...")

X = []  # Images
y = []  # Labels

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

# Load images from each class folder
for class_num in range(9):
    folder = f"converted_images/class_{class_num}"
    images = os.listdir(folder)
    
    print(f"   Loading class {class_num}: {class_names[class_num]} ({len(images)} images)")
    
    for img_name in images:
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 256))  # Resize to standard size
        img = img / 255.0  # Normalize pixel values
        
        X.append(img)
        y.append(class_num)

# Convert to numpy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y)

print(f"\n✅ Loaded {len(X)} images")
print(f"📐 Image shape: {X[0].shape}")
print(f"🏷️ Labels: {np.unique(y)}")

# ============================================
# STEP 2: SPLIT DATA INTO TRAIN AND TEST
# ============================================

print("\n📊 Splitting data into training and testing sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train).permute(0, 3, 1, 2)  # Change shape to (batch, channels, height, width)
X_test = torch.tensor(X_test).permute(0, 3, 1, 2)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

print(f"   Training: {len(X_train)} images")
print(f"   Testing: {len(X_test)} images")

# ============================================
# STEP 3: CREATE DATALOADERS
# ============================================

class GaitDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

train_dataset = GaitDataset(X_train, y_train)
test_dataset = GaitDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ============================================
# STEP 4: BUILD THE CNN MODEL
# ============================================

print("\n🏗️ Building CNN model...")

class GaitCNN(nn.Module):
    def __init__(self):
        super(GaitCNN, self).__init__()
        
        self.conv_layers = nn.Sequential(
            # First convolutional block
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Second convolutional block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Third convolutional block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Fourth convolutional block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 16 * 8, 512),  # 256 * (256/16) * (128/16) = 256 * 16 * 8
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 9)  # 9 classes
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

model = GaitCNN().to(device)
print(model)

# ============================================
# STEP 5: TRAIN THE MODEL
# ============================================

print("\n🚀 Training model...")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 30
train_losses = []
train_accs = []
test_losses = []
test_accs = []

for epoch in range(num_epochs):
    # Training phase
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct / total
    
    # Testing phase
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_loss = running_loss / len(test_loader)
    test_acc = 100 * correct / total
    
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_losses.append(test_loss)
    test_accs.append(test_acc)
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")

# ============================================
# STEP 6: SAVE THE MODEL
# ============================================

torch.save(model.state_dict(), "gait_analysis_model.pth")
print("\n✅ Model saved as 'gait_analysis_model.pth'")

# ============================================
# STEP 7: SHOW TRAINING RESULTS
# ============================================

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_accs, label='Training Accuracy')
plt.plot(test_accs, label='Testing Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_losses, label='Training Loss')
plt.plot(test_losses, label='Testing Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

print(f"\n📊 Final Test Accuracy: {test_accs[-1]:.2f}%")

print("\n" + "=" * 50)
print("✅ TRAINING COMPLETE!")
print("=" * 50)
import pickle
import numpy as np
import cv2
import os

# Load the pickle files
X = pickle.load(open("X_9_RGB.pickle", "rb"))
y = pickle.load(open("y_9_RGB.pickle", "rb"))

print("✅ Loading successful!")
print(f"📊 Total images: {len(X)}")
print(f"📐 Image shape: {X[0].shape}")
print(f"🏷️ Unique labels: {set(y)}")

# Create output folder
output_folder = "converted_images"
os.makedirs(output_folder, exist_ok=True)

# Create folder for each label
unique_labels = set(y)
for label in unique_labels:
    os.makedirs(f"{output_folder}/class_{label}", exist_ok=True)

# Save images
print("\n🔄 Converting images...")
for i, (img_array, label) in enumerate(zip(X, y)):
    # Convert to proper format
    if img_array.max() <= 1.0:
        img_array = (img_array * 255).astype(np.uint8)
    else:
        img_array = img_array.astype(np.uint8)
    
    # Save as PNG
    filename = f"{output_folder}/class_{label}/image_{i}.png"
    cv2.imwrite(filename, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    
    if (i + 1) % 100 == 0:
        print(f"   Saved {i+1} images...")

print(f"\n✅ Done! Saved {len(X)} images to '{output_folder}' folder")
print("\n📁 Folder structure:")
print(f"{output_folder}/")
for label in sorted(unique_labels):
    print(f"  └── class_{label}/")
    print(f"      └── image_0.png, image_1.png, ...")
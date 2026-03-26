import matplotlib.pyplot as plt
import cv2
import os

# Class names based on dataset description
class_names = [
    "0: Normal foot",
    "1: Left foot forward leaned",
    "2: Right foot forward leaned", 
    "3: Left foot backward leaned",
    "4: Right foot backward leaned",
    "5: Left sided lean",
    "6: Right sided lean",
    "7: Left foot twisted",
    "8: Right foot twisted"
]

print("📂 Loading images from converted_images folder...")
print("=" * 50)

# Create a figure to show one image from each class
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.ravel()

# Count how many images in each class
class_counts = {}

for class_num in range(9):
    class_folder = f"converted_images/class_{class_num}"
    
    # Check if folder exists
    if not os.path.exists(class_folder):
        print(f"⚠️ Warning: Folder class_{class_num} not found!")
        continue
    
    # Get all images in this folder
    images = os.listdir(class_folder)
    class_counts[class_num] = len(images)
    
    print(f"Class {class_num} ({class_names[class_num]}): {len(images)} images")
    
    # Show first image from this class
    if images:
        img_path = os.path.join(class_folder, images[0])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        axes[class_num].imshow(img)
        axes[class_num].set_title(class_names[class_num], fontsize=10)
        axes[class_num].axis('off')

print("=" * 50)
print(f"\n✅ Total images: {sum(class_counts.values())}")
print("\n📊 Class distribution:")
for class_num, count in class_counts.items():
    bar = "█" * (count // 20)  # Simple bar chart
    print(f"   Class {class_num}: {bar} ({count} images)")

plt.tight_layout()
plt.suptitle("Pressure Sensor Heatmap - All 9 Classes", fontsize=14, y=1.02)
plt.show()
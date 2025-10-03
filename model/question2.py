import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torchvision import transforms as T

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from PIL import Image
import re
import json

# Set device
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f"Using device: {device}")

# 1. DATASET PREPARATION FOR YOUR FOLDER STRUCTURE
class PedestrianDataset(Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        
        # Check if paths exist - using your actual folder names
        if not os.path.exists(os.path.join(root, "PNGImages")):
            raise ValueError(f"PNGImages folder not found in {root}")
        if not os.path.exists(os.path.join(root, "Annotation")):
            raise ValueError(f"Annotation folder not found in {root}")
        
        self.imgs = list(sorted(os.listdir(os.path.join(root, "PNGImages"))))
        self.annotations = [os.path.join(root, "Annotation", f.replace(".png", ".txt")) 
                           for f in self.imgs]
        
    def __getitem__(self, idx):
        # Load image
        img_path = os.path.join(self.root, "PNGImages", self.imgs[idx])
        img = Image.open(img_path).convert("RGB")
        img_width, img_height = img.size
        
        # Load Penn-Fudan format annotations from .txt file
        annot_path = self.annotations[idx]
        
        boxes = []
        labels = []
        areas = []
        iscrowd = []
        
        if os.path.exists(annot_path):
            try:
                with open(annot_path, 'r') as f:
                    content = f.read()
                
                # Parse the annotation file
                # Find all bounding boxes using regex
                bbox_pattern = r"Bounding box for object \d+ .*? \(Xmin, Ymin\) - \(Xmax, Ymax\) : \((\d+), (\d+)\) - \((\d+), (\d+)\)"
                matches = re.findall(bbox_pattern, content)
                
                for match in matches:
                    xmin, ymin, xmax, ymax = map(int, match)
                    
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(1)  # 1 for pedestrian class
                    areas.append((xmax - xmin) * (ymax - ymin))
                    iscrowd.append(0)
                    
            except Exception as e:
                print(f"Error parsing {annot_path}: {e}")
        
        # Convert to tensors
        if boxes:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        else:
            # Create empty tensors if no objects
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)
            areas = torch.zeros(0, dtype=torch.float32)
            iscrowd = torch.zeros(0, dtype=torch.int64)
            
        image_id = torch.tensor([idx])
        
        # Target dictionary
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = image_id
        target["area"] = areas
        target["iscrowd"] = iscrowd
        
        # Apply transformations
        if self.transforms is not None:
            img = self.transforms(img)
            
        return img, target
    
    def __len__(self):
        return len(self.imgs)

# 2. DATA TRANSFORMS
def get_transform(train):
    transforms = []
    transforms.append(T.ToTensor())
    
    if train:
        transforms.append(T.RandomHorizontalFlip(0.5))
    
    return T.Compose(transforms)

# 3. MODEL PREPARATION
def create_model(num_classes):
    # Load pre-trained model for fine-tuning
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    
    # Replace the classifier with a new one
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
    
    return model

# 4. TRAINING FUNCTION
def train_model(model, train_loader, optimizer, num_epochs=10):
    model.train()
    model.to(device)
    
    train_losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        for i, (images, targets) in enumerate(train_loader):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            # Backward pass
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            epoch_loss += losses.item()
            
            if i % 10 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {i}, Loss: {losses.item():.4f}")
        
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")
    
    return train_losses

# 5. EVALUATION FUNCTION
def evaluate_model(model, data_loader):
    model.eval()
    model.to(device)
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in data_loader:
            images = list(img.to(device) for img in images)
            outputs = model(images)
            
            outputs = [{k: v.cpu() for k, v in t.items()} for t in outputs]
            targets = [{k: v.cpu() for k, v in t.items()} for t in targets]
            
            all_predictions.extend(outputs)
            all_targets.extend(targets)
    
    return all_predictions, all_targets

# 6. METRICS CALCULATION
def calculate_metrics(predictions, targets, iou_threshold=0.5):
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    all_ious = []
    
    for pred, target in zip(predictions, targets):
        pred_boxes = pred['boxes']
        pred_scores = pred['scores']
        target_boxes = target['boxes']
        
        # If no predictions but targets exist
        if len(pred_boxes) == 0 and len(target_boxes) > 0:
            false_negatives += len(target_boxes)
            continue
            
        # If no targets but predictions exist
        if len(target_boxes) == 0 and len(pred_boxes) > 0:
            false_positives += len(pred_boxes)
            continue
            
        # If both predictions and targets exist
        if len(pred_boxes) > 0 and len(target_boxes) > 0:
            ious = torchvision.ops.box_iou(pred_boxes, target_boxes)
            
            # For each target, find best matching prediction
            for t_idx in range(len(target_boxes)):
                best_iou = 0
                for p_idx in range(len(pred_boxes)):
                    if ious[p_idx, t_idx] > best_iou:
                        best_iou = ious[p_idx, t_idx]
                
                if best_iou >= iou_threshold:
                    true_positives += 1
                    all_ious.append(best_iou.item())
                else:
                    false_negatives += 1
            
            # Count false positives
            for p_idx in range(len(pred_boxes)):
                matched = False
                for t_idx in range(len(target_boxes)):
                    if ious[p_idx, t_idx] >= iou_threshold:
                        matched = True
                        break
                if not matched:
                    false_positives += 1
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    mean_iou = np.mean(all_ious) if all_ious else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'mean_iou': mean_iou,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }

# 7. VISUALIZATION FUNCTIONS
def visualize_detections(model, dataset, num_images=5):
    model.eval()
    model.to(device)
    
    indices = np.random.choice(len(dataset), min(num_images, len(dataset)), replace=False)
    
    fig, axes = plt.subplots(1, len(indices), figsize=(20, 5))
    if len(indices) == 1:
        axes = [axes]
    
    for i, idx in enumerate(indices):
        image, target = dataset[idx]
        
        with torch.no_grad():
            prediction = model([image.to(device)])[0]
        
        image = image.permute(1, 2, 0).cpu().numpy()
        image = (image * 255).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Draw ground truth (green)
        for box in target['boxes']:
            x1, y1, x2, y2 = box.int().numpy()
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, 'GT', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Draw predictions (red)
        for box, score in zip(prediction['boxes'], prediction['scores']):
            if score > 0.75:  # Confidence threshold
                x1, y1, x2, y2 = box.int().cpu().numpy()
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(image, f'{score:.2f}', (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        axes[i].imshow(image)
        axes[i].axis('off')
        axes[i].set_title(f'Image {idx}')
    
    plt.tight_layout()
    plt.savefig('detection_visualizations.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_training_loss(losses):
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Training Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig('training_loss.png', dpi=300, bbox_inches='tight')
    plt.close()

# 8. MAIN EXECUTION
def main():
    # Set your dataset path here - point to the folder that contains PNGImages, Annotation, etc.
    data_path = "./dataset"  # Change this to your dataset path
    
    # Create datasets
    try:
        # For your dataset structure
        full_dataset = PedestrianDataset(data_path, get_transform(train=True))
        
        # Split dataset (80% train, 20% test)
        train_size = int(0.8 * len(full_dataset))
        test_size = len(full_dataset) - train_size
        train_dataset, test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, test_size])
        
        print(f"Total samples: {len(full_dataset)}")
        print(f"Training samples: {len(train_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
        
        # Show sample file names to verify
        print("\nSample image files:")
        for i in range(min(3, len(full_dataset.imgs))):
            print(f"  {full_dataset.imgs[i]}")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Current directory structure:")
        for item in os.listdir('.'):
            if os.path.isdir(item):
                print(f"{item}/")
                for subitem in os.listdir(item):
                    print(f"   ├── {subitem}")
        return
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=2, shuffle=True, num_workers=0,
        collate_fn=lambda x: tuple(zip(*x)))
    
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=lambda x: tuple(zip(*x)))
    
    # Create model
    num_classes = 2  # Background + pedestrian
    model = create_model(num_classes)
    
    # Define optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    # Train the model
    print("Starting training...")
    train_losses = train_model(model, train_loader, optimizer, num_epochs=10)
    
    # Plot training loss
    plot_training_loss(train_losses)
    
    # Evaluate the model
    print("Evaluating model...")
    predictions, targets = evaluate_model(model, test_loader)
    
    # Calculate metrics
    metrics = calculate_metrics(predictions, targets)
    print("\nPerformance Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Visualize detections
    visualize_detections(model, test_dataset, num_images=5)
    
    # Save model
    torch.save(model.state_dict(), 'pedestrian_detection_model.pth')
    print("Model saved as 'pedestrian_detection_model.pth'")
    
    # Save metrics
    with open('performance_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print("Evaluation complete. Results saved to files.")

if __name__ == "__main__":
    main()
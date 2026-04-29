import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image
import cv2

from config import IMAGE_SIZE, CLASSES, CLASS_NAMES, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE, MODEL_DIR


class FaceDataset(Dataset):
    def __init__(self, image_paths: List[Path], labels: List[int], 
                 transform=None, augmenter=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.augmenter = augmenter
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        image = cv2.imread(str(img_path))
        if image is None:
            image = np.zeros((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.augmenter:
            image = self.augmenter.apply_random_augmentation(image)
        
        image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)


class ResNet50Model:
    def __init__(self, num_classes: int = 4, pretrained: bool = True, 
                 device: str = None):
        self.num_classes = num_classes
        self.pretrained = pretrained
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = self._build_model()
        self.model.to(self.device)
        
        self.transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
    
    def _build_model(self) -> nn.Module:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if self.pretrained else None)
        
        num_ftrs = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, self.num_classes)
        )
        
        return model
    
    def freeze_backbone(self, freeze: bool = True):
        for param in self.model.parameters():
            param.requires_grad = not freeze
        
        for param in self.model.fc.parameters():
            param.requires_grad = True
    
    def unfreeze_layers(self, num_layers: int = 3):
        layers_to_unfreeze = list(self.model.children())[-num_layers:]
        for layer in layers_to_unfreeze:
            for param in layer.parameters():
                param.requires_grad = True
    
    def train_model(self, train_loader: DataLoader, val_loader: DataLoader = None,
                    num_epochs: int = NUM_EPOCHS, learning_rate: float = LEARNING_RATE,
                    callback=None) -> Dict:
        criterion = nn.CrossEntropyLoss()
        
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3
        )
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        for epoch in range(num_epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, labels in train_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            epoch_loss = running_loss / len(train_loader.dataset)
            epoch_acc = correct / total
            
            history['train_loss'].append(epoch_loss)
            history['train_acc'].append(epoch_acc)
            
            val_loss = None
            val_acc = None
            
            if val_loader:
                val_loss, val_acc = self.evaluate(val_loader, criterion)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                scheduler.step(val_loss)
            
            if callback:
                callback(epoch, num_epochs, epoch_loss, epoch_acc, val_loss, val_acc)
        
        return history
    
    def evaluate(self, data_loader: DataLoader, criterion: nn.Module = None) -> Tuple[float, float]:
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = running_loss / len(data_loader.dataset)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def predict(self, image: np.ndarray) -> Dict:
        self.model.eval()
        
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        image = Image.fromarray(image)
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            
            predicted_class = predicted.item()
            confidence = probabilities[0][predicted_class].item()
            
            all_probabilities = probabilities[0].cpu().numpy()
        
        class_probabilities = {}
        for idx, prob in enumerate(all_probabilities):
            class_name = CLASS_NAMES.get(idx, str(idx))
            class_probabilities[class_name] = float(prob)
        
        return {
            'predicted_class': predicted_class,
            'predicted_role': CLASS_NAMES.get(predicted_class, "未知"),
            'confidence': confidence,
            'class_probabilities': class_probabilities
        }
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Dict]:
        return [self.predict(img) for img in images]
    
    def save_model(self, path: str):
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes,
            'pretrained': self.pretrained
        }, str(model_path))
    
    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        
        self.num_classes = checkpoint.get('num_classes', self.num_classes)
        self.model = self._build_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
    
    def get_model_summary(self) -> str:
        from torchinfo import summary
        try:
            summary_str = str(summary(self.model, input_size=(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1])))
            return summary_str
        except ImportError:
            return str(self.model)


def create_model(num_classes: int = 4, pretrained: bool = True) -> ResNet50Model:
    return ResNet50Model(num_classes=num_classes, pretrained=pretrained)


def get_default_model_path() -> Path:
    return MODEL_DIR / "resnet50_lianpu.pth"

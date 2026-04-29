import torch
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from typing import Dict, List, Tuple
import sys

from config import DATASET_DIR, CLASSES, IMAGE_SIZE, BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, MODEL_DIR
from model import ResNet50Model, FaceDataset, get_default_model_path
from data_augmentation import DataAugmentation, create_augmentation_pipeline
from config import DATA_AUGMENTATION


def load_dataset(dataset_dir: Path = DATASET_DIR, 
                 train_ratio: float = 0.8) -> Tuple[DataLoader, DataLoader, Dict]:
    image_paths = []
    labels = []
    
    class_to_idx = {cls: idx for idx, cls in enumerate(CLASSES)}
    
    for class_name in CLASSES:
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            continue
        
        for img_path in class_dir.glob("*.png"):
            image_paths.append(img_path)
            labels.append(class_to_idx[class_name])
        for img_path in class_dir.glob("*.jpg"):
            image_paths.append(img_path)
            labels.append(class_to_idx[class_name])
        for img_path in class_dir.glob("*.jpeg"):
            image_paths.append(img_path)
            labels.append(class_to_idx[class_name])
    
    if not image_paths:
        raise ValueError(f"未在 {dataset_dir} 中找到任何图片")
    
    from torchvision import transforms
    
    base_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    augmenter = create_augmentation_pipeline(DATA_AUGMENTATION)
    
    dataset_size = len(image_paths)
    train_size = int(train_ratio * dataset_size)
    val_size = dataset_size - train_size
    
    indices = list(range(dataset_size))
    import random
    random.shuffle(indices)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    train_paths = [image_paths[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    
    val_paths = [image_paths[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    
    train_dataset = FaceDataset(train_paths, train_labels, 
                                 transform=base_transform,
                                 augmenter=augmenter)
    val_dataset = FaceDataset(val_paths, val_labels, 
                               transform=base_transform,
                               augmenter=None)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                            shuffle=False, num_workers=0)
    
    class_counts = {cls: labels.count(class_to_idx[cls]) for cls in CLASSES}
    
    return train_loader, val_loader, {
        "total_size": dataset_size,
        "train_size": train_size,
        "val_size": val_size,
        "class_counts": class_counts,
        "class_to_idx": class_to_idx
    }


def train_model(output_path: Path = None, 
                num_epochs: int = NUM_EPOCHS,
                learning_rate: float = LEARNING_RATE,
                freeze_epochs: int = 5,
                callback=None) -> Tuple[ResNet50Model, Dict]:
    if output_path is None:
        output_path = get_default_model_path()
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("加载数据集...")
    train_loader, val_loader, dataset_info = load_dataset()
    print(f"数据集信息: {dataset_info}")
    
    print("构建模型...")
    model = ResNet50Model(num_classes=len(CLASSES), pretrained=True)
    
    print("冻结骨干网络...")
    model.freeze_backbone(True)
    
    print(f"开始训练（前 {freeze_epochs} 轮冻结骨干网络）...")
    
    def combined_callback(epoch, total_epochs, train_loss, train_acc, val_loss, val_acc):
        print(f"Epoch {epoch+1}/{total_epochs}")
        print(f"  训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f}")
        if val_loss is not None:
            print(f"  验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.4f}")
        
        if callback:
            callback(epoch, total_epochs, train_loss, train_acc, val_loss, val_acc)
    
    if freeze_epochs > 0:
        history1 = model.train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=freeze_epochs,
            learning_rate=learning_rate,
            callback=combined_callback
        )
    else:
        history1 = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print("解冻部分网络层，进行微调...")
    model.unfreeze_layers(5)
    
    history2 = model.train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs - freeze_epochs,
        learning_rate=learning_rate * 0.1,
        callback=combined_callback
    )
    
    full_history = {
        'train_loss': history1['train_loss'] + history2['train_loss'],
        'train_acc': history1['train_acc'] + history2['train_acc'],
        'val_loss': history1['val_loss'] + history2['val_loss'],
        'val_acc': history1['val_acc'] + history2['val_acc']
    }
    
    print(f"保存模型到: {output_path}")
    model.save_model(str(output_path))
    
    return model, full_history


def evaluate_model(model: ResNet50Model = None, 
                    model_path: Path = None) -> Dict:
    if model is None:
        if model_path is None:
            model_path = get_default_model_path()
        
        model = ResNet50Model(num_classes=len(CLASSES))
        model.load_model(str(model_path))
    
    _, val_loader, dataset_info = load_dataset(train_ratio=0.8)
    
    print("评估模型...")
    val_loss, val_acc = model.evaluate(val_loader)
    
    print(f"验证损失: {val_loss:.4f}")
    print(f"验证准确率: {val_acc:.4f}")
    
    return {
        'val_loss': val_loss,
        'val_acc': val_acc,
        'dataset_info': dataset_info
    }


def quick_train():
    from dataset_generator import generate_default_dataset
    
    print("=" * 50)
    print("京剧脸谱识别系统 - 快速训练模式")
    print("=" * 50)
    
    print("\n1. 生成模拟数据集...")
    generate_default_dataset(50)
    
    print("\n2. 训练模型...")
    model, history = train_model(num_epochs=10, freeze_epochs=3)
    
    print("\n3. 评估模型...")
    eval_result = evaluate_model(model)
    
    print("\n" + "=" * 50)
    print("训练完成！")
    print(f"最终准确率: {eval_result['val_acc']:.4f}")
    print("=" * 50)
    
    return model, eval_result


if __name__ == "__main__":
    quick_train()

import cv2
import numpy as np
import random
from typing import Tuple, Optional


class DataAugmentation:
    def __init__(self, config: dict):
        self.rotation_range = config.get("rotation_range", 15)
        self.brightness_range = config.get("brightness_range", (0.8, 1.2))
        self.horizontal_flip = config.get("horizontal_flip", True)
        self.zoom_range = config.get("zoom_range", 0.1)
    
    def random_rotate(self, image: np.ndarray) -> np.ndarray:
        angle = random.uniform(-self.rotation_range, self.rotation_range)
        if abs(angle) < 1:
            return image
        
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        cos = np.abs(matrix[0, 0])
        sin = np.abs(matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        matrix[0, 2] += (new_w / 2) - center[0]
        matrix[1, 2] += (new_h / 2) - center[1]
        
        rotated = cv2.warpAffine(image, matrix, (new_w, new_h), 
                                  flags=cv2.INTER_LINEAR, 
                                  borderMode=cv2.BORDER_REPLICATE)
        
        if rotated.shape[0] != h or rotated.shape[1] != w:
            rotated = cv2.resize(rotated, (w, h), interpolation=cv2.INTER_LINEAR)
        
        return rotated
    
    def adjust_brightness(self, image: np.ndarray) -> np.ndarray:
        factor = random.uniform(self.brightness_range[0], self.brightness_range[1])
        if abs(factor - 1.0) < 0.05:
            return image
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = hsv[:, :, 2] * factor
        hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
        hsv = hsv.astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    def random_flip(self, image: np.ndarray) -> np.ndarray:
        if self.horizontal_flip and random.random() > 0.5:
            return cv2.flip(image, 1)
        return image
    
    def random_zoom(self, image: np.ndarray) -> np.ndarray:
        if self.zoom_range <= 0:
            return image
        
        h, w = image.shape[:2]
        zoom_factor = random.uniform(1.0 - self.zoom_range, 1.0 + self.zoom_range)
        
        if abs(zoom_factor - 1.0) < 0.05:
            return image
        
        new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
        
        if zoom_factor > 1.0:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            return resized[start_h:start_h+h, start_w:start_w+w]
        else:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded = cv2.copyMakeBorder(resized, pad_h, h - new_h - pad_h,
                                         pad_w, w - new_w - pad_w,
                                         cv2.BORDER_REPLICATE)
            return padded
    
    def apply_random_augmentation(self, image: np.ndarray) -> np.ndarray:
        aug_image = image.copy()
        
        aug_image = self.random_rotate(aug_image)
        aug_image = self.adjust_brightness(aug_image)
        aug_image = self.random_flip(aug_image)
        aug_image = self.random_zoom(aug_image)
        
        return aug_image
    
    def augment_image(self, image: np.ndarray, num_augments: int = 1) -> list:
        augmented_images = []
        for _ in range(num_augments):
            augmented = self.apply_random_augmentation(image)
            augmented_images.append(augmented)
        return augmented_images


def create_augmentation_pipeline(config: dict) -> DataAugmentation:
    return DataAugmentation(config)

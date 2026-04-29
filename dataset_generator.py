import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random

from config import DATASET_DIR, CLASSES, IMAGE_SIZE


class SyntheticFaceGenerator:
    COLOR_PALETTES = {
        "生": [
            {"name": "红脸武将", "face": (0, 0, 200), "outline": (0, 0, 0), "background": (240, 240, 240)},
            {"name": "老生", "face": (200, 200, 200), "outline": (0, 0, 0), "background": (240, 240, 240)},
        ],
        "旦": [
            {"name": "青衣", "face": (220, 200, 200), "outline": (0, 0, 0), "background": (250, 240, 240)},
            {"name": "花旦", "face": (240, 220, 220), "outline": (50, 50, 50), "background": (255, 250, 250)},
        ],
        "净": [
            {"name": "红脸", "face": (0, 0, 220), "outline": (0, 0, 0), "background": (240, 240, 240)},
            {"name": "黑脸", "face": (20, 20, 20), "outline": (255, 255, 255), "background": (240, 240, 240)},
            {"name": "白脸", "face": (240, 240, 240), "outline": (0, 0, 0), "background": (240, 240, 240)},
            {"name": "蓝脸", "face": (220, 100, 0), "outline": (0, 0, 0), "background": (240, 240, 240)},
            {"name": "绿脸", "face": (0, 180, 0), "outline": (0, 0, 0), "background": (240, 240, 240)},
            {"name": "黄脸", "face": (0, 200, 200), "outline": (0, 0, 0), "background": (240, 240, 240)},
        ],
        "丑": [
            {"name": "文丑", "face": (220, 220, 220), "outline": (0, 0, 0), "background": (240, 240, 240), "has_patch": True},
            {"name": "武丑", "face": (210, 210, 210), "outline": (0, 0, 0), "background": (240, 240, 240), "has_patch": True},
        ]
    }
    
    def __init__(self, output_dir: Path = DATASET_DIR, image_size: Tuple[int, int] = IMAGE_SIZE):
        self.output_dir = output_dir
        self.image_size = image_size
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        for cls in CLASSES:
            cls_dir = self.output_dir / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
    
    def _draw_face_base(self, image: np.ndarray, palette: Dict, variation: float = 0.0) -> np.ndarray:
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        face_color = palette["face"]
        outline_color = palette["outline"]
        background_color = palette["background"]
        
        image[:] = background_color
        
        face_radius = int(min(w, h) * 0.38)
        face_center = (center_x + int(variation * 10), center_y + int(variation * 8))
        
        cv2.ellipse(image, face_center, (face_radius, int(face_radius * 1.25)), 
                    0, 0, 360, face_color, -1)
        
        cv2.ellipse(image, face_center, (face_radius, int(face_radius * 1.25)), 
                    0, 0, 360, outline_color, 3)
        
        return image
    
    def _draw_eyes(self, image: np.ndarray, palette: Dict, style: str = "normal") -> np.ndarray:
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        eye_y = center_y - int(h * 0.12)
        eye_spacing = int(w * 0.15)
        
        left_eye_center = (center_x - eye_spacing, eye_y)
        right_eye_center = (center_x + eye_spacing, eye_y)
        
        if style == "sharp":
            cv2.ellipse(image, left_eye_center, (18, 10), 0, 0, 360, palette["outline"], -1)
            cv2.ellipse(image, right_eye_center, (18, 10), 0, 0, 360, palette["outline"], -1)
            cv2.line(image, (left_eye_center[0] - 30, left_eye_center[1] - 10),
                     (left_eye_center[0] + 10, left_eye_center[1] - 15), palette["outline"], 4)
            cv2.line(image, (right_eye_center[0] - 10, right_eye_center[1] - 15),
                     (right_eye_center[0] + 30, right_eye_center[1] - 10), palette["outline"], 4)
        elif style == "gentle":
            cv2.ellipse(image, left_eye_center, (12, 8), 0, 0, 360, palette["outline"], -1)
            cv2.ellipse(image, right_eye_center, (12, 8), 0, 0, 360, palette["outline"], -1)
            cv2.ellipse(image, (left_eye_center[0], left_eye_center[1] - 10), (20, 5), 0, 0, 360, (80, 60, 60), 2)
            cv2.ellipse(image, (right_eye_center[0], right_eye_center[1] - 10), (20, 5), 0, 0, 360, (80, 60, 60), 2)
        else:
            cv2.ellipse(image, left_eye_center, (15, 9), 0, 0, 360, palette["outline"], -1)
            cv2.ellipse(image, right_eye_center, (15, 9), 0, 0, 360, palette["outline"], -1)
        
        return image
    
    def _draw_eyebrows(self, image: np.ndarray, palette: Dict, style: str = "normal") -> np.ndarray:
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        brow_y = center_y - int(h * 0.20)
        brow_spacing = int(w * 0.15)
        
        if style == "bold":
            left_brow_points = np.array([
                [center_x - brow_spacing - 20, brow_y + 15],
                [center_x - brow_spacing - 10, brow_y - 20],
                [center_x - brow_spacing + 20, brow_y - 25],
                [center_x - brow_spacing + 30, brow_y + 10]
            ], np.int32)
            right_brow_points = np.array([
                [center_x + brow_spacing - 30, brow_y + 10],
                [center_x + brow_spacing - 20, brow_y - 25],
                [center_x + brow_spacing + 10, brow_y - 20],
                [center_x + brow_spacing + 20, brow_y + 15]
            ], np.int32)
            cv2.fillPoly(image, [left_brow_points, right_brow_points], palette["outline"])
        else:
            cv2.ellipse(image, (center_x - brow_spacing, brow_y), (25, 8), 10, 0, 360, palette["outline"], 3)
            cv2.ellipse(image, (center_x + brow_spacing, brow_y), (25, 8), -10, 0, 360, palette["outline"], 3)
        
        return image
    
    def _draw_nose(self, image: np.ndarray, palette: Dict) -> np.ndarray:
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        nose_top_y = center_y - int(h * 0.05)
        nose_bottom_y = center_y + int(h * 0.05)
        
        cv2.line(image, (center_x, nose_top_y), (center_x, nose_bottom_y), 
                 palette["outline"], 2)
        
        cv2.ellipse(image, (center_x - 8, nose_bottom_y), (6, 4), 0, 0, 360, 
                    palette["outline"], 2)
        cv2.ellipse(image, (center_x + 8, nose_bottom_y), (6, 4), 0, 0, 360, 
                    palette["outline"], 2)
        
        return image
    
    def _draw_mouth(self, image: np.ndarray, palette: Dict, style: str = "normal") -> np.ndarray:
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        mouth_y = center_y + int(h * 0.15)
        
        if style == "wide":
            cv2.ellipse(image, (center_x, mouth_y), (35, 12), 0, 0, 180, palette["outline"], 4)
        elif style == "small":
            cv2.ellipse(image, (center_x, mouth_y), (15, 8), 0, 0, 360, (0, 0, 100), -1)
            cv2.ellipse(image, (center_x, mouth_y), (15, 8), 0, 0, 360, palette["outline"], 2)
        else:
            cv2.ellipse(image, (center_x, mouth_y), (25, 10), 0, 0, 180, palette["outline"], 3)
        
        return image
    
    def _draw_patterns(self, image: np.ndarray, palette: Dict, class_name: str) -> np.ndarray:
        h, w = image.shape[:2]
        center_x = w // 2
        
        if class_name == "净":
            if np.array_equal(palette["face"], (0, 0, 220)):
                self._draw_red_face_patterns(image, palette)
            elif np.array_equal(palette["face"], (20, 20, 20)):
                self._draw_black_face_patterns(image, palette)
            elif np.array_equal(palette["face"], (240, 240, 240)):
                self._draw_white_face_patterns(image, palette)
            elif np.array_equal(palette["face"], (220, 100, 0)):
                self._draw_blue_face_patterns(image, palette)
            elif np.array_equal(palette["face"], (0, 180, 0)):
                self._draw_green_face_patterns(image, palette)
        
        return image
    
    def _draw_red_face_patterns(self, image: np.ndarray, palette: Dict):
        h, w = image.shape[:2]
        center_x = w // 2
        center_y = h // 2
        
        forehead_y = center_y - int(h * 0.28)
        cv2.ellipse(image, (center_x, forehead_y), (12, 18), 0, 0, 360, (0, 165, 255), -1)
        cv2.ellipse(image, (center_x, forehead_y), (12, 18), 0, 0, 360, palette["outline"], 2)
    
    def _draw_black_face_patterns(self, image: np.ndarray, palette: Dict):
        h, w = image.shape[:2]
        center_x = w // 2
        center_y = h // 2
        
        forehead_y = center_y - int(h * 0.25)
        moon_points = np.array([
            [center_x - 15, forehead_y - 5],
            [center_x - 10, forehead_y - 20],
            [center_x + 10, forehead_y - 20],
            [center_x + 15, forehead_y - 5],
            [center_x + 10, forehead_y + 10],
            [center_x - 10, forehead_y + 10]
        ], np.int32)
        cv2.fillPoly(image, [moon_points], (255, 255, 255))
        cv2.polylines(image, [moon_points], True, (100, 100, 100), 2)
    
    def _draw_white_face_patterns(self, image: np.ndarray, palette: Dict):
        h, w = image.shape[:2]
        center_x = w // 2
        center_y = h // 2
        
        cv2.line(image, (center_x - 20, center_y - 20), 
                 (center_x + 20, center_y + 20), (200, 200, 200), 2)
        cv2.line(image, (center_x + 20, center_y - 20), 
                 (center_x - 20, center_y + 20), (200, 200, 200), 2)
    
    def _draw_blue_face_patterns(self, image: np.ndarray, palette: Dict):
        h, w = image.shape[:2]
        center_x = w // 2
        center_y = h // 2
        
        cheek_y = center_y + int(h * 0.05)
        cv2.ellipse(image, (center_x - 30, cheek_y), (20, 15), 0, 0, 360, (0, 140, 255), -1)
        cv2.ellipse(image, (center_x + 30, cheek_y), (20, 15), 0, 0, 360, (0, 140, 255), -1)
    
    def _draw_green_face_patterns(self, image: np.ndarray, palette: Dict):
        h, w = image.shape[:2]
        center_x = w // 2
        center_y = h // 2
        
        pattern_y = center_y - int(h * 0.10)
        for i in range(3):
            offset_y = pattern_y + i * 15
            cv2.line(image, (center_x - 25, offset_y), 
                     (center_x + 25, offset_y), (0, 100, 0), 2)
    
    def _draw_white_patch(self, image: np.ndarray, class_name: str) -> np.ndarray:
        if class_name != "丑":
            return image
        
        h, w = image.shape[:2]
        center_x = w // 2
        center_y = h // 2
        
        patch_y = center_y - int(h * 0.08)
        
        if random.random() > 0.5:
            cv2.ellipse(image, (center_x, patch_y), (25, 18), 0, 0, 360, (255, 255, 255), -1)
            cv2.ellipse(image, (center_x, patch_y), (25, 18), 0, 0, 360, (0, 0, 0), 2)
        else:
            cv2.rectangle(image, (center_x - 25, patch_y - 18),
                          (center_x + 25, patch_y + 18), (255, 255, 255), -1)
            cv2.rectangle(image, (center_x - 25, patch_y - 18),
                          (center_x + 25, patch_y + 18), (0, 0, 0), 2)
        
        return image
    
    def generate_face(self, class_name: str, variation: int = 0) -> np.ndarray:
        image = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
        
        palettes = self.COLOR_PALETTES.get(class_name, self.COLOR_PALETTES["生"])
        palette = palettes[variation % len(palettes)]
        
        noise = (random.random() - 0.5) * 2.0
        
        image = self._draw_face_base(image, palette, noise)
        
        if class_name in ["生", "净"]:
            eye_style = "sharp"
            brow_style = "bold"
            mouth_style = "wide"
        elif class_name == "旦":
            eye_style = "gentle"
            brow_style = "normal"
            mouth_style = "small"
        else:
            eye_style = "normal"
            brow_style = "normal"
            mouth_style = "normal"
        
        image = self._draw_eyebrows(image, palette, brow_style)
        image = self._draw_eyes(image, palette, eye_style)
        image = self._draw_nose(image, palette)
        image = self._draw_mouth(image, palette, mouth_style)
        image = self._draw_patterns(image, palette, class_name)
        
        if palette.get("has_patch", False) or class_name == "丑":
            image = self._draw_white_patch(image, class_name)
        
        return image
    
    def generate_dataset(self, num_images_per_class: int = 50, 
                         add_noise: bool = True) -> Dict[str, List[Path]]:
        dataset_info = {}
        
        for class_name in CLASSES:
            class_dir = self.output_dir / class_name
            image_paths = []
            
            palettes = self.COLOR_PALETTES.get(class_name, self.COLOR_PALETTES["生"])
            num_palettes = len(palettes)
            
            for i in range(num_images_per_class):
                palette_idx = i % num_palettes
                image = self.generate_face(class_name, palette_idx)
                
                if add_noise and random.random() > 0.7:
                    noise = np.random.normal(0, 5, image.shape).astype(np.int16)
                    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                
                filename = f"{class_name}_{i:04d}.png"
                filepath = class_dir / filename
                
                cv2.imwrite(str(filepath), image)
                image_paths.append(filepath)
            
            dataset_info[class_name] = image_paths
            print(f"生成 {class_name} 类图片: {len(image_paths)} 张")
        
        return dataset_info
    
    def generate_single_test_image(self, class_name: str = None) -> Tuple[np.ndarray, str]:
        if class_name is None:
            class_name = random.choice(CLASSES)
        
        image = self.generate_face(class_name, random.randint(0, 2))
        return image, class_name


def create_synthetic_generator() -> SyntheticFaceGenerator:
    return SyntheticFaceGenerator()


def generate_default_dataset(num_images_per_class: int = 50):
    generator = create_synthetic_generator()
    return generator.generate_dataset(num_images_per_class)


if __name__ == "__main__":
    generate_default_dataset(50)

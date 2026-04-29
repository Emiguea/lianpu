import cv2
import numpy as np
from typing import Dict, Tuple, List, Optional
from config import IMAGE_SIZE


class ImagePreprocessor:
    def __init__(self, target_size: Tuple[int, int] = IMAGE_SIZE):
        self.target_size = target_size
    
    def resize(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        normalized = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        normalized = (normalized - mean) / std
        return normalized
    
    def denoise(self, image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (3, 3), 0)
    
    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            return cv2.equalizeHist(image)
    
    def preprocess_for_prediction(self, image: np.ndarray) -> np.ndarray:
        processed = self.resize(image)
        processed = self.denoise(processed)
        return processed
    
    def preprocess_for_model(self, image: np.ndarray) -> np.ndarray:
        processed = self.resize(image)
        processed = self.normalize(processed)
        return processed


class ColorFeatureExtractor:
    COLOR_RANGES = {
        "红色": ([0, 50, 50], [10, 255, 255]),
        "红色2": ([170, 50, 50], [180, 255, 255]),
        "黑色": ([0, 0, 0], [180, 255, 50]),
        "白色": ([0, 0, 200], [180, 30, 255]),
        "蓝色": ([100, 50, 50], [130, 255, 255]),
        "绿色": ([40, 50, 50], [80, 255, 255]),
        "黄色": ([20, 50, 50], [40, 255, 255]),
        "紫色": ([130, 50, 50], [160, 255, 255]),
        "金色": ([20, 100, 100], [30, 255, 255]),
        "银色": ([0, 0, 180], [180, 30, 220]),
    }
    
    FACE_PATTERNS = {
        "红脸": {
            "main_colors": ["红色"],
            "description": "忠义、勇猛的象征，典型人物：关羽",
            "characters": ["关羽", "姜维", "常遇春"]
        },
        "黑脸": {
            "main_colors": ["黑色"],
            "description": "刚直、勇猛、鲁莽的象征，典型人物：包拯、张飞",
            "characters": ["包拯", "张飞", "李逵", "尉迟恭"]
        },
        "白脸": {
            "main_colors": ["白色"],
            "description": "奸诈、多疑的象征，典型人物：曹操、司马懿",
            "characters": ["曹操", "司马懿", "赵高", "秦桧"]
        },
        "蓝脸": {
            "main_colors": ["蓝色"],
            "description": "刚直、勇猛、有心计的象征，典型人物：窦尔敦",
            "characters": ["窦尔敦", "单雄信", "程咬金"]
        },
        "绿脸": {
            "main_colors": ["绿色"],
            "description": "顽强、暴躁的象征，典型人物：程咬金",
            "characters": ["程咬金", "青面虎", "倪荣"]
        },
        "黄脸": {
            "main_colors": ["黄色"],
            "description": "凶猛、骁勇的象征，典型人物：典韦",
            "characters": ["典韦", "宇文成都", "姬僚"]
        },
        "紫脸": {
            "main_colors": ["紫色"],
            "description": "肃穆、稳重、富有正义感的象征，典型人物：徐延昭",
            "characters": ["徐延昭", "专诸", "荆轲"]
        },
        "金银脸": {
            "main_colors": ["金色", "银色"],
            "description": "神仙、高人或妖怪的象征，典型人物：孙悟空",
            "characters": ["孙悟空", "二郎神", "白骨精", "牛魔王"]
        }
    }
    
    def __init__(self):
        pass
    
    def extract_color_histogram(self, image: np.ndarray, bins: int = 256) -> Dict[str, np.ndarray]:
        if len(image.shape) == 2:
            gray_hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            return {"gray": gray_hist.flatten()}
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        bgr_hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hsv_hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        
        return {
            "bgr": bgr_hist.flatten(),
            "hsv": hsv_hist.flatten()
        }
    
    def extract_dominant_colors(self, image: np.ndarray, k: int = 5) -> List[Tuple[np.ndarray, float]]:
        pixels = image.reshape((-1, 3)).astype(np.float32)
        
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        _, counts = np.unique(labels, return_counts=True)
        percentages = counts / counts.sum()
        
        sorted_indices = np.argsort(percentages)[::-1]
        sorted_centers = centers[sorted_indices]
        sorted_percentages = percentages[sorted_indices]
        
        return list(zip(sorted_centers.astype(np.uint8), sorted_percentages))
    
    def get_color_percentage(self, image: np.ndarray, color_name: str) -> float:
        if len(image.shape) != 3:
            return 0.0
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        total_pixels = hsv.shape[0] * hsv.shape[1]
        
        if color_name == "红色":
            lower1 = np.array([0, 50, 50])
            upper1 = np.array([10, 255, 255])
            lower2 = np.array([170, 50, 50])
            upper2 = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            if color_name not in self.COLOR_RANGES:
                return 0.0
            lower, upper = self.COLOR_RANGES[color_name]
            lower = np.array(lower)
            upper = np.array(upper)
            mask = cv2.inRange(hsv, lower, upper)
        
        color_pixels = cv2.countNonZero(mask)
        return color_pixels / total_pixels
    
    def extract_all_colors(self, image: np.ndarray) -> Dict[str, float]:
        color_percentages = {}
        for color_name in ["红色", "黑色", "白色", "蓝色", "绿色", "黄色", "紫色", "金色", "银色"]:
            color_percentages[color_name] = self.get_color_percentage(image, color_name)
        return color_percentages
    
    def analyze_face_pattern(self, image: np.ndarray) -> Dict:
        color_percentages = self.extract_all_colors(image)
        
        sorted_colors = sorted(color_percentages.items(), key=lambda x: x[1], reverse=True)
        main_color = sorted_colors[0][0] if sorted_colors else None
        main_color_ratio = sorted_colors[0][1] if sorted_colors else 0
        
        matched_pattern = None
        for pattern_name, pattern_info in self.FACE_PATTERNS.items():
            if main_color in pattern_info["main_colors"] and main_color_ratio > 0.1:
                matched_pattern = {
                    "pattern_name": pattern_name,
                    "description": pattern_info["description"],
                    "typical_characters": pattern_info["characters"],
                    "confidence": min(main_color_ratio * 3, 1.0)
                }
                break
        
        if matched_pattern is None:
            matched_pattern = {
                "pattern_name": "未知脸谱",
                "description": "无法识别典型脸谱类型",
                "typical_characters": [],
                "confidence": 0.0
            }
        
        return {
            "color_percentages": color_percentages,
            "dominant_color": main_color,
            "dominant_color_ratio": main_color_ratio,
            "face_pattern": matched_pattern,
            "all_colors_sorted": sorted_colors
        }
    
    def extract_texture_features(self, image: np.ndarray) -> Dict:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        gradient_direction = np.arctan2(sobely, sobelx)
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_variance = np.var(laplacian)
        
        return {
            "gradient_mean": np.mean(gradient_magnitude),
            "gradient_std": np.std(gradient_magnitude),
            "edge_density": edge_density,
            "texture_variance": texture_variance,
            "edges": edges
        }


def create_preprocessor() -> ImagePreprocessor:
    return ImagePreprocessor()


def create_color_extractor() -> ColorFeatureExtractor:
    return ColorFeatureExtractor()

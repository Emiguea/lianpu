import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.absolute()

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATASET_DIR = DATA_DIR / "dataset"
TEST_IMAGES_DIR = DATA_DIR / "test_images"
DB_PATH = DATA_DIR / "lianpu.db"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_EPOCHS = 20
LEARNING_RATE = 0.001

CLASSES = ["生", "旦", "净", "丑"]
CLASS_NAMES = {
    0: "生",
    1: "旦", 
    2: "净",
    3: "丑"
}

CLASS_DESCRIPTIONS = {
    "生": "男性角色，分为老生、小生、武生等，通常表现正直、勇武的人物形象。",
    "旦": "女性角色，分为青衣、花旦、武旦、老旦等，表现不同性格的女性形象。",
    "净": "花脸角色，面部化妆用夸张的色彩和图案，表现性格鲜明的男性角色。",
    "丑": "丑角角色，面部画有白色小块，多扮演喜剧或反面角色。"
}

COLOR_MEANINGS = {
    "红色": "表示忠勇侠义，如关羽",
    "黑色": "表示刚直不阿，如包拯",
    "白色": "表示奸诈多疑，如曹操",
    "蓝色": "表示刚直勇猛，如窦尔敦",
    "绿色": "表示顽强暴躁，如程咬金",
    "黄色": "表示凶猛骁勇，如典韦",
    "紫色": "表示肃穆稳重，如徐延昭",
    "金色": "表示神仙高人，如孙悟空",
    "银色": "表示神仙妖怪，如白骨精"
}

DATA_AUGMENTATION = {
    "rotation_range": 15,
    "brightness_range": (0.8, 1.2),
    "horizontal_flip": True,
    "zoom_range": 0.1
}

for dir_path in [DATA_DIR, MODEL_DIR, DATASET_DIR, TEST_IMAGES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        cls_dir = DATASET_DIR / cls
        cls_dir.mkdir(parents=True, exist_ok=True)

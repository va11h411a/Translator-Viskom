import os
import shutil

DATA_DIR = "yolo/dataset/data"
TRAIN_LIST = "yolo/dataset/train.txt"
VAL_LIST = "yolo/dataset/val.txt"

IMG_TRAIN = "yolo/dataset/images/train"
IMG_VAL   = "yolo/dataset/images/val"
LBL_TRAIN = "yolo/dataset/labels/train"
LBL_VAL   = "yolo/dataset/labels/val"

for d in [IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL]:
    os.makedirs(d, exist_ok=True)

def process(list_file, img_out, lbl_out):
    with open(list_file) as f:
        for line in f:
            img_path = line.strip()
            img_name = os.path.basename(img_path)
            lbl_name = img_name.replace(".jpg", ".txt")

            src_img = os.path.join(DATA_DIR, img_name)
            src_lbl = os.path.join(DATA_DIR, lbl_name)

            if os.path.exists(src_img):
                shutil.copy(src_img, os.path.join(img_out, img_name))
            if os.path.exists(src_lbl):
                shutil.copy(src_lbl, os.path.join(lbl_out, lbl_name))

process(TRAIN_LIST, IMG_TRAIN, LBL_TRAIN)
process(VAL_LIST, IMG_VAL, LBL_VAL)

print("Dataset YOLO siap digunakan.")

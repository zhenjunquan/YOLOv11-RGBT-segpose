import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('dataset/yolo11n.yaml', task='segpose')
    # model.load('yolov8n.pt') # loading pretrain weights
    model.train(data='dataset/segpose13.yaml',
                cache=False,
                imgsz=640,
                epochs=2,
                batch=4,
                close_mosaic=5,
                workers=2,
                device='0',
                optimizer='SGD',  # using SGD
                # resume='', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                use_simotm="RGB",
                channels=3,
                project='RGB测试',
                name='segpose',
                )
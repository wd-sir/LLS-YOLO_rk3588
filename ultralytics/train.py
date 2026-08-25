from ultralytics import YOLO

# model = YOLO(f"/root/autodl-tmp/ultralytics/ultralytics/cfg/models/v8/yolov8_wd.yaml")
model = YOLO(f"/root/autodl-tmp/ultralytics/runs/prune/tib/pruned/pruned.pt")

train_results = model.train(
    data=f"datasets/tib/data.yaml",  # Path to dataset configuration file
    epochs=50,  # Number of training epochs
    imgsz=640,  # Image size for training
    device="0", 
    bn_l1=0, 
    project=f"runs/train/tib",  
    name=f"yolov8n_wd_huitiao"  
)

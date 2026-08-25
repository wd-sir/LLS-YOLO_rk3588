#!/usr/bin/python
# -*- coding:utf-8 -*-
# @author  : 。。
# @time    : 2025/5/24 15:59
# @function: the script is used to do something.


from ultralytics import YOLO

# ======================================
# 1. UAV 数据集训练
# ======================================
def train():
    model = YOLO(f"/root/autodl-tmp/ultralytics/ultralytics/cfg/models/v8/yolov8.yaml")
    train_results = model.train(
        data=f"datasets/tib/data.yaml",  # Path to dataset configuration file
        epochs=100,  # Number of training epochs
        imgsz=640,  # Image size for training
        device="0", 
        project=f"runs/train/tib",  
        name=f"yolov8n"  

    )
# ======================================
# 2. 评估
# ======================================
def eval_pt():
    model = YOLO(f"runs/detect/train/dut/train_dut_base/weights/best.pt")
    metrics = model.val(
        data=f"datasets/Scene2/data.yaml"  # 指定评估数据集配置文件
    )
    print(metrics)
    return metrics

# ======================================
# 3. 推理：使用 best.pt 权重
# ======================================
def predict():
    model = YOLO(f"runs/V12.pt")


    # Perform object detection on an image
    results = model(f"datasets/uav_dataset/test/images")  # Predict on an image

    # # Display result
    # for i in range(len(results)):
    #     results[i].show()
    # # results[0].show()

    # 创建保存目录（如果不存在）
    save_dir = f"runs/detect/predict/uav_dataset/v12"
    import os
    os.makedirs(save_dir, exist_ok=True)

    # 保存每个结果
    for i, result in enumerate(results):
        # 保存图像（自动命名，如 result_0.jpg）
        result.save(f"{save_dir}/result_{i}.jpg")
# ======================================
# 5. 导出模型
# ======================================
def export():
    model = YOLO("runs/yoloV8.pt")
    path = model.export(format="onnx")  # Returns the path to the exported model



if __name__ == '__main__':
    train()
    # predict()
    # eval_pt()
    # export()
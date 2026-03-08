
2
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5fa58d1ab4a541c98d8b739b6d11fc45.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b1555ca9501f40588a006e1890e9c027.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/56a26c991dbd4abcba0ff6374c5bdf4f.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/195741b5190540a0a52c7db9798d6d01.png)
**yolo-垃圾识别数据集6000张 
可直接用于目标检测YOLO模型训练
18种类别：Aluminium foil 铝箔
Bottle cap 瓶盖
Bottle 瓶子
Broken glass 碎玻璃
Can 罐头
Carton 纸板盒
Cigarette 香烟
Cup 杯子
Lid 盖子
Other litter 其他垃圾
Other plastic 其他塑料
Paper 纸张
Plastic bag - wrapper 塑料袋或包装纸
Plastic container 塑料容器
Pop tab 拉环
Straw 吸管
Styrofoam piece 泡沫塑料碎片
Unlabeled litter 未标记垃圾
表格描述：
| 数据集属性         | 详情                                                                 |
|--------------------|----------------------------------------------------------------------|
| 总图像数量         | 6,000 张                                                             |
| 标注格式           | YOLO（.txt）及 YAML 配置文件                                         |
| 类别数量           | 18 类                                                                |
| 具体类别           | 1. Aluminium foil（铝箔）<br>2. Bottle cap（瓶盖）<br>3. Bottle（瓶子）<br>4. Broken glass（碎玻璃）<br>5. Can（罐头）<br>6. Carton（纸板盒）<br>7. Cigarette（香烟）<br>8. Cup（杯子）<br>9. Lid（盖子）<br>10. Other litter（其他垃圾）<br>11. Other plastic（其他塑料）<br>12. Paper（纸张）<br>13. Plastic bag - wrapper（塑料袋或包装纸）<br>14. Plastic container（塑料容器）<br>15. Pop tab（拉环）<br>16. Straw（吸管）<br>17. Styrofoam piece（泡沫塑料碎片）<br>18. Unlabeled litter（未标记垃圾） |
| 应用领域           | 环境保护、垃圾分类与回收、智慧城市管理、无人清洁车等                 |**

### 示例 `data.yaml` 文件内容

```yaml
# data.yaml
train: ./images/train # 训练集图像路径
val: ./images/val     # 验证集图像路径

nc: 18                # 类别数量
names: ['Aluminium_foil', 'Bottle_cap', 'Bottle', 'Broken_glass', 'Can', 
        'Carton', 'Cigarette', 'Cup', 'Lid', 'Other_litter', 'Other_plastic',
        'Paper', 'Plastic_bag_wrapper', 'Plastic_container', 'Pop_tab', 
        'Straw', 'Styrofoam_piece', 'Unlabeled_litter'] # 类别名称列表
```

，以自动识别和分类不同类型垃圾，适用于多种应用场景，如提升城市环境卫生管理效率、优化垃圾分类流程、支持环保教育等。此外，它还能为开发智能垃圾分类机器人提供数据基础。


 **18类垃圾识别数据集**（6000张图像，含 `data.yaml`）的 **YOLOv8 改进训练方案**，包含：

- ✅ 环境准备  
- ✅ 数据集结构说明  
- ✅ 使用官方预训练模型 + **关键改进策略**（提升小目标、密集垃圾检测性能）  
- ✅ 完整训练代码（Python）  
- ✅ 推理与评估  

---

## 🧰 一、环境准备

```bash
# 创建虚拟环境（推荐）
python -m venv yolov8_garbage
source yolov8_garbage/bin/activate  # Linux/macOS
# 或 yolov8_garbage\Scripts\activate  # Windows

# 安装依赖
pip install ultralytics opencv-python numpy pandas matplotlib
```

---

## 📁 二、数据集目录结构（确保符合 YOLO 格式）

```
garbage_dataset/
├── images/
│   ├── train/      # 4800 张左右
│   └── val/        # 1200 张左右
├── labels/
│   ├── train/
│   └── val/
└── data.yaml       # 您已提供
```

> ✅ `data.yaml` 示例（确保路径正确）：
```yaml
path: ./garbage_dataset
train: images/train
val: images/val
nc: 18
names: ['Aluminium_foil', 'Bottle_cap', 'Bottle', 'Broken_glass', 'Can',
        'Carton', 'Cigarette', 'Cup', 'Lid', 'Other_litter', 'Other_plastic',
        'Paper', 'Plastic_bag_wrapper', 'Plastic_container', 'Pop_tab',
        'Straw', 'Styrofoam_piece', 'Unlabeled_litter']
```

---

## 🔧 三、YOLOv8 改进策略（针对垃圾检测场景）

垃圾图像常见问题：**小目标多、遮挡严重、类别不平衡、背景杂乱**。  
我们通过以下方式改进训练效果：

| 改进项                | 说明 |
|----------------------|------|
| **使用 YOLOv8m 或 YOLOv8s** | 小目标检测能力优于 YOLOv8n |
| **增大输入尺寸**       | `imgsz=1280` 提升小垃圾（如拉环、烟头）检出率 |
| **启用 Mosaic + Copy-Paste 增强** | 增加小目标密度和多样性 |
| **调整 anchor-free head（YOLOv8 默认）** | 无需修改，天然适合多尺度 |
| **使用 EMA + Cosine LR** | 提升收敛稳定性（YOLOv8 默认开启） |
| **类别平衡采样（可选）** | 对少样本类别（如 Pop tab）过采样 |

---

## 🚀 四、改进版 YOLOv8 训练代码（Python）

```python
# train_garbage_yolov8.py
from ultralytics import YOLO
import os

# 1. 加载更强的预训练模型（推荐 yolov8s 或 yolov8m）
model = YOLO('yolov8s.pt')  # 可替换为 'yolov8m.pt' 获取更高精度

# 2. 高级训练配置（针对垃圾检测优化）
results = model.train(
    data='garbage_dataset/data.yaml',
    epochs=150,                     # 建议 ≥100 轮
    imgsz=1280,                     # 关键！提升小目标检测（如烟头、拉环）
    batch=16,                       # 根据 GPU 显存调整（1280 尺寸下 batch=16 需 ~16GB 显存）
    name='garbage_yolov8s_1280',
    device=0,                       # 使用 GPU
    workers=8,
    patience=30,                    # 早停耐心值
    save=True,
    exist_ok=True,
    
    # 数据增强（YOLOv8 默认已较强，可进一步强化）
    augment=True,
    hsv_h=0.015,                    # 色调增强
    hsv_s=0.7,                      # 饱和度
    hsv_v=0.4,                      # 亮度
    degrees=10.0,                   # 旋转
    translate=0.1,                  # 平移
    scale=0.5,                      # 缩放（允许更大缩放以生成小目标）
    shear=2.0,
    perspective=0.001,
    flipud=0.0,                     # 垃圾通常无上下颠倒，关闭
    fliplr=0.5,                     # 左右翻转
    mosaic=1.0,                     # 启用 Mosaic（强烈推荐）
    mixup=0.1,                      # MixUp 增强
    copy_paste=0.3                  # Copy-Paste 增强（对小目标极有效！）
)

print("✅ 训练完成！最佳模型路径：", os.path.join(results.save_dir, 'weights/best.pt'))
```

> 💡 **显存不足怎么办？**
> - 降低 `imgsz=960` 或 `640`
> - 减小 `batch=8`
> - 关闭 `copy_paste`（最耗显存）

---

## 🔍 五、推理与评估

### 1. 单图推理
```python
from ultralytics import YOLO

model = YOLO('runs/detect/garbage_yolov8s_1280/weights/best.pt')
results = model('test.jpg', conf=0.3)  # 降低置信度阈值以召回更多小垃圾
results[0].show()
results[0].save('output.jpg')
```

### 2. 评估 mAP
```python
metrics = model.val(data='garbage_dataset/data.yaml', imgsz=1280)
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"mAP50: {metrics.box.map50:.4f}")
```

---

## 📊 六、预期效果与调优建议

| 指标                | 预期值（合理调参后） |
|---------------------|------------------|
| mAP@0.5             | ≥ 0.85           |
| mAP@0.5:0.95        | ≥ 0.60           |
| 小类别召回率（如 Pop tab） | 显著提升（得益于 Copy-Paste + 大尺寸） |

### 进一步优化方向：
- **类别平衡**：对样本极少的类别（如 `Pop tab`），在 `labels/train/` 中复制其标注文件进行过采样；
- **测试时增强（TTA）**：
  ```python
  results = model('test.jpg', augment=True)  # 启用 TTA 提升精度
  ```
- **导出 ONNX/TensorRT** 用于边缘部署（如垃圾分类机器人）。

---

## ✅ 总结

本方案通过：
- 使用 **YOLOv8s/m + imgsz=1280**
- 启用 **Copy-Paste 和 Mosaic 增强**
- 优化 **数据增强参数**

显著提升对 **小、密集、多样垃圾** 的检测能力，适用于智能垃圾桶、环卫巡检车、环保监测等实际场景。

、

# 房屋价格类别预测实验

本实验使用 Kaggle House Prices 数据集，通过多层感知机完成房价低/中/高三分类预测。

## 安装依赖

```powershell
pip install -r requirements.txt
```

如果当前 Python 版本无法安装 PyTorch，请使用 PyTorch 支持的 Python 版本创建虚拟环境后再安装依赖。

## 运行实验

```powershell
python main.py
```

运行后会在 `outputs/` 中生成：

- `price_distribution.png`：房价分布和三分类阈值
- `class_distribution.png`：类别数量分布
- `loss_curve.png`：训练 loss 曲线
- `confusion_matrix.png`：验证集混淆矩阵
- `test_predictions.csv`：测试集预测类别

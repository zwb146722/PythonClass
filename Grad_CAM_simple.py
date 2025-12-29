import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import cv2
from PIL import Image

from Grad_CAM import get_target_layer, generate_grad_cam_simple
from model_s import device, model, test_dataset, class_names

# 详细分析单个样本
def analyze_single_image(model, test_dataset, image_index=0):
    """
    对单个图像进行详细的Grad-CAM分析
    """
    model.eval()

    # 获取目标层
    target_layer = get_target_layer(model)

    # 获取测试样本
    original_image, true_label = test_dataset[image_index]

    # 添加批次维度
    input_tensor = original_image.unsqueeze(0).to(device)

    # 生成Grad-CAM
    cam, pred_class, model_output = generate_grad_cam_simple(
        model, input_tensor, target_layer
    )

    # 获取所有类别的置信度
    probabilities = F.softmax(model_output, dim=1)[0]

    # 创建详细的可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 原始图像
    img = original_image.numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)

    axes[0, 0].imshow(img)
    axes[0, 0].set_title(f'原始图像\n真实类别: {class_names[true_label]}')
    axes[0, 0].axis('off')

    # 热力图
    cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    axes[0, 1].imshow(heatmap)
    axes[0, 1].set_title('Grad-CAM热力图')
    axes[0, 1].axis('off')

    # 叠加图像
    alpha = 0.5
    superimposed_img = heatmap * alpha + img * 255 * (1 - alpha)
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    axes[0, 2].imshow(superimposed_img)
    axes[0, 2].set_title(f'叠加结果\n预测: {class_names[pred_class]}')
    axes[0, 2].axis('off')

    # 置信度条形图
    colors = ['red' if i == pred_class else 'blue' for i in range(len(class_names))]
    axes[1, 0].barh(class_names, probabilities.cpu().numpy(), color=colors)
    axes[1, 0].set_xlabel('置信度')
    axes[1, 0].set_title('各类别预测置信度')
    axes[1, 0].set_xlim(0, 1)

    # CAM本身
    axes[1, 1].imshow(cam, cmap='jet')
    axes[1, 1].set_title('原始CAM')
    axes[1, 1].axis('off')

    # 文本信息
    axes[1, 2].text(0.1, 0.8, f'真实类别: {class_names[true_label]}', fontsize=12)
    axes[1, 2].text(0.1, 0.6, f'预测类别: {class_names[pred_class]}', fontsize=12)
    axes[1, 2].text(0.1, 0.4, f'预测置信度: {probabilities[pred_class]:.3f}', fontsize=12)
    axes[1, 2].text(0.1, 0.2, f'是否正确: {true_label == pred_class}', fontsize=12)
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(f'grad_cam_detailed_analysis_{image_index}.png', dpi=300, bbox_inches='tight')
    plt.show()

    return true_label == pred_class


# 分析第一个测试样本
is_correct = analyze_single_image(model, test_dataset, image_index=0)
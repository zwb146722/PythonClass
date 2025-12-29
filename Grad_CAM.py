# 终极解决方案：使用现成的Grad-CAM库
import numpy as np
from matplotlib import pyplot as plt

from model_s import device, model, test_dataset, class_names


def install_and_use_grad_cam_library(model, test_dataset, class_names):
    """
    使用现成的grad-cam库（最稳定）
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        # 定义目标层
        target_layers = [model.layer4[-1]]

        # 创建Grad-CAM
        cam = GradCAM(model=model, target_layers=target_layers)

        # 选择几个样本
        indices = np.random.choice(len(test_dataset), 6, replace=False)

        fig, axes = plt.subplots(2, 6, figsize=(18, 6))

        for i, idx in enumerate(indices):
            # 获取图像和标签
            image_tensor, true_label = test_dataset[idx]
            input_tensor = image_tensor.unsqueeze(0).to(device)

            # 生成CAM
            targets = [ClassifierOutputTarget(true_label)]
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]

            # 准备可视化
            rgb_img = image_tensor.numpy().transpose(1, 2, 0)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            rgb_img = std * rgb_img + mean
            rgb_img = np.clip(rgb_img, 0, 1)

            # 生成热力图
            visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            # 显示结果
            axes[0, i].imshow(rgb_img)
            axes[0, i].set_title(f'True: {class_names[true_label]}')
            axes[0, i].axis('off')

            axes[1, i].imshow(visualization)
            axes[1, i].set_title('Grad-CAM')
            axes[1, i].axis('off')

        plt.tight_layout()
        plt.savefig('grad_cam_final.png', dpi=300, bbox_inches='tight')
        plt.show()

    except ImportError:
        print("请先安装: pip install grad-cam")
        return False
    return True


# 尝试使用库版本
print("\n尝试使用grad-cam库...")
success = install_and_use_grad_cam_library(model, test_dataset, class_names)
if success:
    print("使用grad-cam库成功生成热力图！")
else:
    print("所有方法都失败了，请检查环境配置")
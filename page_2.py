import matplotlib.pyplot as plt
import os
from PIL import Image
import random
from page_1 import data_dir,classes

plt.figure(figsize=(12, 8))
for i, class_name in enumerate(classes):  # classes 是类别列表
    # 1. 获取某个类别下的所有图片路径
    class_dir = os.path.join(data_dir, class_name)
    img_names = os.listdir(class_dir)
    # 2. 随机选择5张
    selected_imgs = random.sample(img_names, 5)

    for j, img_name in enumerate(selected_imgs):
        img_path = os.path.join(class_dir, img_name)
        img = Image.open(img_path)

        # 3. 在 6行5列 的子图中显示
        plt.subplot(6, 5, i * 5 + j + 1)
        plt.imshow(img)
        plt.axis('off')
        if j == 0:  # 只在每行的第一列显示类别标签
            plt.ylabel(class_name, rotation=0, ha='right')

plt.suptitle('各类别垃圾样本图像')
plt.tight_layout()
plt.savefig('样本展示图.png', dpi=300)
plt.show()
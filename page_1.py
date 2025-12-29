import matplotlib.pyplot as plt
import seaborn as sns
import os

# 假设数据集路径为 'data/garbage'
data_dir = 'datasets/garbage'
classes = os.listdir(data_dir)
counts = [len(os.listdir(os.path.join(data_dir, name))) for name in classes]

# 使用Seaborn创建柱状图
plt.figure(figsize=(10, 6))
sns.barplot(x=classes, y=counts, palette="viridis")
plt.title('垃圾数据集类别分布')
plt.xlabel('垃圾类别')
plt.ylabel('图片数量')
plt.xticks(rotation=45) # 如果类名较长，旋转一下标签
plt.tight_layout()
plt.savefig('类别分布图.png', dpi=300) # 保存图片，用于论文
plt.show()
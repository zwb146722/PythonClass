# 步骤 1：导入所有必要的库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision import models
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os

# 检查GPU是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")



# 数据预处理和增强
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ]),
}

# 假设您的TrashNet数据路径结构如下：
# data/
#   ├── cardboard/
#   ├── glass/
#   ├── metal/
#   ├── paper/
#   ├── plastic/
#   └── trash/

data_dir = 'datasets/garbage'

# 加载数据集
full_dataset = datasets.ImageFolder(root=data_dir, transform=data_transforms['train'])

# 确定数据集大小
dataset_size = len(full_dataset)
train_size = int(0.7 * dataset_size)  # 70% 训练
val_size = int(0.15 * dataset_size)   # 15% 验证
test_size = dataset_size - train_size - val_size  # 15% 测试

# 分割数据集
train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)  # 设置随机种子保证可重复性
)

# 为验证集和测试集应用不同的变换（无数据增强）
val_dataset.dataset.transform = data_transforms['val']
test_dataset.dataset.transform = data_transforms['val']

# 创建数据加载器
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 获取类别名称
class_names = full_dataset.classes
print(f"类别名称: {class_names}")
print(f"训练集大小: {len(train_dataset)}")
print(f"验证集大小: {len(val_dataset)}")
print(f"测试集大小: {len(test_dataset)}")


# 使用预训练的ResNet18模型
def create_model(num_classes=6):
    model = models.resnet18(pretrained=True)  # 使用预训练权重

    # 冻结所有层（可选，微调时通常解冻）
    # for param in model.parameters():
    #     param.requires_grad = False

    # 修改最后一层全连接层，适配我们的6分类任务
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    return model


model = create_model(num_classes=len(class_names))
model = model.to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# 学习率调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25):
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print('-' * 60)

        # 训练阶段
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            # 前向传播
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)

        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc.cpu())

        # 验证阶段
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(preds == labels.data)

        val_epoch_loss = val_running_loss / len(val_dataset)
        val_epoch_acc = val_running_corrects.double() / len(val_dataset)

        val_losses.append(val_epoch_loss)
        val_accuracies.append(val_epoch_acc.cpu())

        print(f'训练 Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        print(f'验证 Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}')

        # 更新学习率
        scheduler.step()

        # 保存最佳模型
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), 'best_garbage_model.pth')
            print(f'新的最佳模型已保存! 准确率: {best_acc:.4f}')

        print()

    # 绘制训练曲线
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title('训练和验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='训练准确率')
    plt.plot(val_accuracies, label='验证准确率')
    plt.title('训练和验证准确率')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300)
    plt.show()

    return model, train_losses, val_losses, train_accuracies, val_accuracies


# 开始训练！
print("开始训练...")
model, train_losses, val_losses, train_accuracies, val_accuracies = train_model(
    model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=20
)

# 加载最佳模型进行测试
model.load_state_dict(torch.load('best_garbage_model.pth'))
model.eval()

# 收集真实标签和预测标签
y_true = []
y_pred = []
test_running_corrects = 0

print("在测试集上进行预测...")
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        # 收集真实标签和预测标签
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

        test_running_corrects += torch.sum(preds == labels.data)

# 计算测试集准确率
test_acc = test_running_corrects.double() / len(test_dataset)
print(f'测试集准确率: {test_acc:.4f}')

# 转换为numpy数组
y_true = np.array(y_true)
y_pred = np.array(y_pred)

print(f"真实标签样本: {y_true[:10]}")
print(f"预测标签样本: {y_pred[:10]}")
print(f"测试集样本总数: {len(y_true)}")


# 生成混淆矩阵
cm = confusion_matrix(y_true, y_pred)

# 绘制混淆矩阵热力图
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.title('垃圾识别混淆矩阵')
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
plt.show()

# 生成详细的分类报告
print("\n分类报告:")
print(classification_report(y_true, y_pred, target_names=class_names))

# 可视化测试集的一些预测结果
def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.axis('off')

# 获取一个批次的测试数据
model.eval()
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        break

# 可视化预测结果
plt.figure(figsize=(12, 8))
for i in range(min(8, inputs.size(0))):
    plt.subplot(2, 4, i+1)
    imshow(inputs[i].cpu(),
           f'True: {class_names[labels[i]]}\nPred: {class_names[preds[i]]}')
    plt.tight_layout()

plt.savefig('prediction_examples.png', dpi=300)
plt.show()
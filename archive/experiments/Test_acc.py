import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from CDTA.utils.encoder import AttackEncoder

# 定义数据预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 加载测试数据集
test_dataset = datasets.ImageFolder(root='/nfs/dataset/ImageNet/val/', transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 加载模型
model = AttackEncoder(ckpt_path='./CDTA/pretrained/surrogate/simsiam_bs256_100ep_cst.tar')
model.eval()

# 测试模型
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f'Accuracy of the model on the test images: {accuracy:.2f}%')

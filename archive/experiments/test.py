import torch

# 测试基础 FFT2 功能
x = torch.randn(2, 3, 224, 224, device='cuda')  # 模拟输入
fft_im = torch.fft.fft2(x, norm='backward')
print(fft_im.shape)  # 应无报错
print(torch.__version__)
print(torch.version.cuda)
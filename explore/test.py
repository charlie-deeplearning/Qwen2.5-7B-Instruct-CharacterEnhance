import torch

print(torch.__version__) # 输出PyTorch版本
print(torch.cuda.is_available()) # 检查GPU是否可用

if torch.cuda.is_available():
   print(torch.cuda.get_device_name(0)) # 输出第一个GPU的名称
   print(torch.cuda.device_count()) # 输出可用GPU数量
else:
   print("未检测到可用GPU")

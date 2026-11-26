# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # import torchvision
# # import torchvision.transforms as transforms
# # import os

# # # ---------------- Paths ----------------
# # ROOT = os.path.dirname(os.path.dirname(__file__))
# # MODEL_DIR = os.path.join(ROOT, "models")
# # os.makedirs(MODEL_DIR, exist_ok=True)
# # MODEL_PATH = os.path.join(MODEL_DIR, "digit_cnn_webcam.pth")

# # # ---------------- Data Transforms ----------------
# # transform_train = transforms.Compose([
# #     transforms.RandomRotation(30),
# #     transforms.RandomAffine(0, translate=(0.1,0.1), scale=(0.9,1.1)),
# #     transforms.ToTensor(),
# #     transforms.Normalize((0.1307,), (0.3081,))
# # ])

# # transform_test = transforms.Compose([
# #     transforms.ToTensor(),
# #     transforms.Normalize((0.1307,), (0.3081,))
# # ])

# # # ---------------- MNIST Dataset ----------------
# # train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_train)
# # test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_test)

# # train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
# # test_loader  = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)

# # # ---------------- CNN Model ----------------
# # class CNN(nn.Module):
# #     def __init__(self):
# #         super().__init__()
# #         self.conv1 = nn.Conv2d(1, 64, 3, 1)
# #         self.bn1 = nn.BatchNorm2d(64)
# #         self.conv2 = nn.Conv2d(64, 128, 3, 1)
# #         self.bn2 = nn.BatchNorm2d(128)
# #         self.conv3 = nn.Conv2d(128, 256, 3, 1)
# #         self.bn3 = nn.BatchNorm2d(256)
# #         self.dropout1 = nn.Dropout2d(0.25)
# #         self.fc1 = nn.Linear(256*2*2, 256)  # matches output after conv+pool
# #         self.dropout2 = nn.Dropout2d(0.5)
# #         self.fc2 = nn.Linear(256, 10)

# #     def forward(self, x):
# #         x = torch.relu(self.bn1(self.conv1(x)))
# #         x = torch.relu(self.bn2(self.conv2(x)))
# #         x = torch.relu(self.bn3(self.conv3(x)))
# #         x = torch.nn.functional.max_pool2d(x, 2)
# #         x = self.dropout1(x)
# #         x = torch.flatten(x,1)
# #         x = torch.relu(self.fc1(x))
# #         x = self.dropout2(x)
# #         x = self.fc2(x)
# #         return torch.nn.functional.log_softmax(x, dim=1)

# # # ---------------- Device ----------------
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # model = CNN().to(device)
# # optimizer = optim.Adam(model.parameters(), lr=0.001)
# # criterion = nn.NLLLoss()

# # # ---------------- Train ----------------
# # epochs = 5
# # for epoch in range(epochs):
# #     model.train()
# #     for batch_idx, (data, target) in enumerate(train_loader):
# #         data, target = data.to(device), target.to(device)
# #         optimizer.zero_grad()
# #         output = model(data)
# #         loss = criterion(output, target)
# #         loss.backward()
# #         optimizer.step()
# #     print(f"Epoch {epoch+1}/{epochs} done.")

# # # ---------------- Test ----------------
# # model.eval()
# # correct = 0
# # with torch.no_grad():
# #     for data, target in test_loader:
# #         data, target = data.to(device), target.to(device)
# #         pred = model(data).argmax(dim=1)
# #         correct += pred.eq(target).sum().item()

# # acc = correct / len(test_set)
# # print(f"✅ Test accuracy: {acc*100:.2f}%")

# # # ---------------- Save Model ----------------
# # torch.save(model.state_dict(), MODEL_PATH)
# # print(f"✅ Model saved at {MODEL_PATH}")













# import torch
# import torch.nn as nn
# import torch.optim as optim
# import torchvision
# import torchvision.transforms as transforms
# import os

# # ---------------- Paths ----------------
# ROOT = os.path.dirname(os.path.dirname(__file__))
# MODEL_DIR = os.path.join(ROOT, "models")
# os.makedirs(MODEL_DIR, exist_ok=True)
# MODEL_PATH = os.path.join(MODEL_DIR, "digit_cnn_webcam.pth")

# # ---------------- Data Transforms ----------------
# transform_train = transforms.Compose([
#     transforms.RandomRotation(30),
#     transforms.RandomAffine(0, translate=(0.1,0.1), scale=(0.9,1.1)),
#     transforms.ToTensor(),
#     transforms.Normalize((0.1307,), (0.3081,))
# ])

# transform_test = transforms.Compose([
#     transforms.ToTensor(),
#     transforms.Normalize((0.1307,), (0.3081,))
# ])

# # ---------------- MNIST Dataset ----------------
# train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_train)
# test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_test)

# train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
# test_loader  = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)

# # ---------------- CNN Model ----------------
# class CNN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = nn.Conv2d(1, 64, 3, 1, padding=1)   # output 28x28
#         self.bn1 = nn.BatchNorm2d(64)
#         self.conv2 = nn.Conv2d(64, 128, 3, 1, padding=1) # output 28x28
#         self.bn2 = nn.BatchNorm2d(128)
#         self.conv3 = nn.Conv2d(128, 256, 3, 1, padding=1)# output 28x28
#         self.bn3 = nn.BatchNorm2d(256)
#         self.pool = nn.MaxPool2d(2)  # reduce spatial size
#         self.dropout1 = nn.Dropout2d(0.25)
#         self.fc1 = nn.Linear(256*3*3, 256)  # 28x28 -> pool -> 14x14 -> conv -> 14x14 -> pool -> 7x7 -> conv -> 7x7 -> pool -> 3x3
#         self.dropout2 = nn.Dropout2d(0.5)
#         self.fc2 = nn.Linear(256, 10)

#     def forward(self, x):
#         x = torch.relu(self.bn1(self.conv1(x)))
#         x = self.pool(x)
#         x = torch.relu(self.bn2(self.conv2(x)))
#         x = self.pool(x)
#         x = torch.relu(self.bn3(self.conv3(x)))
#         x = self.pool(x)
#         x = self.dropout1(x)
#         x = torch.flatten(x,1)
#         x = torch.relu(self.fc1(x))
#         x = self.dropout2(x)
#         x = self.fc2(x)
#         return torch.nn.functional.log_softmax(x, dim=1)

# # ---------------- Device ----------------
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = CNN().to(device)
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# criterion = nn.NLLLoss()

# # ---------------- Train ----------------
# epochs = 5
# for epoch in range(epochs):
#     model.train()
#     for batch_idx, (data, target) in enumerate(train_loader):
#         data, target = data.to(device), target.to(device)
#         optimizer.zero_grad()
#         output = model(data)
#         loss = criterion(output, target)
#         loss.backward()
#         optimizer.step()
#     print(f"Epoch {epoch+1}/{epochs} done.")

# # ---------------- Test ----------------
# model.eval()
# correct = 0
# with torch.no_grad():
#     for data, target in test_loader:
#         data, target = data.to(device), target.to(device)
#         pred = model(data).argmax(dim=1)
#         correct += pred.eq(target).sum().item()

# acc = correct / len(test_set)
# print(f"✅ Test accuracy: {acc*100:.2f}%")

# # ---------------- Save Model ----------------
# torch.save(model.state_dict(), MODEL_PATH)
# print(f"✅ Model saved at {MODEL_PATH}")

















import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import os

# ---------------- Paths ----------------
ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "digit_cnn_webcam.pth")

# ---------------- Data Transforms ----------------
transform_train = transforms.Compose([
    transforms.RandomRotation(30),
    transforms.RandomAffine(0, translate=(0.2,0.2), scale=(0.8,1.2)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# ---------------- MNIST Dataset ----------------
train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_train)
test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_test)

train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
test_loader  = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)

# ---------------- CNN Model ----------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, 1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, 1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, 3, 1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool = nn.MaxPool2d(2)
        self.dropout1 = nn.Dropout2d(0.25)
        self.fc1 = nn.Linear(256*3*3, 256)
        self.dropout2 = nn.Dropout2d(0.5)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = self.dropout1(x)
        x = torch.flatten(x,1)
        x = torch.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return torch.nn.functional.log_softmax(x, dim=1)

# ---------------- Device ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.NLLLoss()

# ---------------- Train ----------------
epochs = 5
for epoch in range(epochs):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}/{epochs} done.")

# ---------------- Test ----------------
model.eval()
correct = 0
with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        pred = model(data).argmax(dim=1)
        correct += pred.eq(target).sum().item()

acc = correct / len(test_set)
print(f"✅ Test accuracy: {acc*100:.2f}%")

# ---------------- Save Model ----------------
torch.save(model.state_dict(), MODEL_PATH)
print(f"✅ Model saved at {MODEL_PATH}")

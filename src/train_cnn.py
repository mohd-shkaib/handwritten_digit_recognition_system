# # # import torch
# # # import torch.nn as nn
# # # import torch.optim as optim
# # # import torchvision
# # # import torchvision.transforms as transforms
# # # import os

# # # ROOT = os.path.dirname(os.path.dirname(__file__))
# # # MODEL_DIR = os.path.join(ROOT, "models")
# # # os.makedirs(MODEL_DIR, exist_ok=True)
# # # MODEL_PATH = os.path.join(MODEL_DIR, "digit_cnn.pth")

# # # # MNIST transforms
# # # transform = transforms.Compose([
# # #     transforms.ToTensor(),        # convert to [0,1] tensor
# # #     transforms.Normalize((0.1307,), (0.3081,))
# # # ])

# # # train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
# # # test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# # # train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
# # # test_loader  = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)

# # # # Simple CNN
# # # class CNN(nn.Module):
# # #     def __init__(self):
# # #         super(CNN, self).__init__()
# # #         self.conv1 = nn.Conv2d(1, 32, 3, 1)
# # #         self.conv2 = nn.Conv2d(32, 64, 3, 1)
# # #         self.dropout1 = nn.Dropout2d(0.25)
# # #         self.fc1 = nn.Linear(9216, 128)
# # #         self.dropout2 = nn.Dropout2d(0.5)
# # #         self.fc2 = nn.Linear(128, 10)

# # #     def forward(self, x):
# # #         x = self.conv1(x)
# # #         x = nn.functional.relu(x)
# # #         x = self.conv2(x)
# # #         x = nn.functional.relu(x)
# # #         x = nn.functional.max_pool2d(x, 2)
# # #         x = self.dropout1(x)
# # #         x = torch.flatten(x, 1)
# # #         x = self.fc1(x)
# # #         x = nn.functional.relu(x)
# # #         x = self.dropout2(x)
# # #         x = self.fc2(x)
# # #         return nn.functional.log_softmax(x, dim=1)

# # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # model = CNN().to(device)
# # # optimizer = optim.Adam(model.parameters(), lr=0.001)
# # # criterion = nn.NLLLoss()

# # # # Training
# # # epochs = 3
# # # for epoch in range(epochs):
# # #     model.train()
# # #     for batch_idx, (data, target) in enumerate(train_loader):
# # #         data, target = data.to(device), target.to(device)
# # #         optimizer.zero_grad()
# # #         output = model(data)
# # #         loss = criterion(output, target)
# # #         loss.backward()
# # #         optimizer.step()
# # #     print(f"Epoch {epoch+1}/{epochs} done.")

# # # # Test
# # # model.eval()
# # # correct = 0
# # # with torch.no_grad():
# # #     for data, target in test_loader:
# # #         data, target = data.to(device), target.to(device)
# # #         output = model(data)
# # #         pred = output.argmax(dim=1, keepdim=True)
# # #         correct += pred.eq(target.view_as(pred)).sum().item()
# # # acc = correct / len(test_set)
# # # print(f"Test accuracy: {acc*100:.2f}%")

# # # # Save model
# # # torch.save(model.state_dict(), MODEL_PATH)
# # # print(f"✅ Model saved at {MODEL_PATH}")







# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # import torchvision
# # import torchvision.transforms as transforms
# # import os

# # ROOT = os.path.dirname(os.path.dirname(__file__))
# # MODEL_DIR = os.path.join(ROOT, "models")
# # os.makedirs(MODEL_DIR, exist_ok=True)
# # MODEL_PATH = os.path.join(MODEL_DIR, "digit_cnn.pth")

# # # MNIST transforms
# # transform = transforms.Compose([
# #     transforms.ToTensor(),
# #     transforms.Normalize((0.1307,), (0.3081,))
# # ])

# # train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
# # test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# # train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
# # test_loader  = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)

# # class CNN(nn.Module):
# #     def __init__(self):
# #         super(CNN, self).__init__()
# #         self.conv1 = nn.Conv2d(1, 32, 3, 1)
# #         self.conv2 = nn.Conv2d(32, 64, 3, 1)
# #         self.dropout1 = nn.Dropout2d(0.25)
# #         self.fc1 = nn.Linear(9216, 128)
# #         self.dropout2 = nn.Dropout2d(0.5)
# #         self.fc2 = nn.Linear(128, 10)

# #     def forward(self, x):
# #         x = self.conv1(x)
# #         x = nn.functional.relu(x)
# #         x = self.conv2(x)
# #         x = nn.functional.relu(x)
# #         x = nn.functional.max_pool2d(x, 2)
# #         x = self.dropout1(x)
# #         x = torch.flatten(x,1)
# #         x = self.fc1(x)
# #         x = nn.functional.relu(x)
# #         x = self.dropout2(x)
# #         x = self.fc2(x)
# #         return nn.functional.log_softmax(x, dim=1)

# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # model = CNN().to(device)
# # optimizer = optim.Adam(model.parameters(), lr=0.001)
# # criterion = nn.NLLLoss()

# # # Train
# # for epoch in range(3):
# #     model.train()
# #     for data, target in train_loader:
# #         data, target = data.to(device), target.to(device)
# #         optimizer.zero_grad()
# #         output = model(data)
# #         loss = criterion(output, target)
# #         loss.backward()
# #         optimizer.step()
# #     print(f"Epoch {epoch+1}/3 done.")

# # # Test
# # model.eval()
# # correct = 0
# # with torch.no_grad():
# #     for data, target in test_loader:
# #         data, target = data.to(device), target.to(device)
# #         pred = model(data).argmax(dim=1)
# #         correct += pred.eq(target).sum().item()

# # print(f"Test accuracy: {correct/len(test_set)*100:.2f}%")

# # # Save
# # torch.save(model.state_dict(), MODEL_PATH)
# # print(f"✅ Model saved at {MODEL_PATH}")



















# import torch
# import torch.nn as nn
# import torch.optim as optim
# import torchvision
# import torchvision.transforms as transforms
# import os

# # Directories
# ROOT = os.path.dirname(os.path.dirname(__file__))
# MODEL_DIR = os.path.join(ROOT, "models")
# os.makedirs(MODEL_DIR, exist_ok=True)
# MODEL_PATH = os.path.join(MODEL_DIR, "digit_cnn.pth")

# # Data transforms with augmentation for robustness
# transform = transforms.Compose([
#     transforms.RandomRotation(15),                  # rotate digits
#     transforms.RandomAffine(0, translate=(0.1,0.1)), # small shift
#     transforms.ToTensor(),
#     transforms.Normalize((0.1307,), (0.3081,))
# ])

# # Load MNIST
# train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
# test_set  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transforms.Compose([
#     transforms.ToTensor(),
#     transforms.Normalize((0.1307,), (0.3081,))
# ]))

# train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
# test_loader  = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)

# # Stronger CNN
# class CNN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = nn.Conv2d(1, 64, 3, 1)
#         self.conv2 = nn.Conv2d(64, 128, 3, 1)
#         self.dropout1 = nn.Dropout2d(0.25)
#         self.fc1 = nn.Linear(128*5*5, 256)
#         self.dropout2 = nn.Dropout2d(0.5)
#         self.fc2 = nn.Linear(256, 10)

#     def forward(self, x):
#         x = nn.functional.relu(self.conv1(x))
#         x = nn.functional.relu(self.conv2(x))
#         x = nn.functional.max_pool2d(x,2)
#         x = self.dropout1(x)
#         x = torch.flatten(x,1)
#         x = nn.functional.relu(self.fc1(x))
#         x = self.dropout2(x)
#         x = self.fc2(x)
#         return nn.functional.log_softmax(x, dim=1)

# # Device
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = CNN().to(device)
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# criterion = nn.NLLLoss()

# # Train
# epochs = 5  # more epochs for better accuracy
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

# # Test
# model.eval()
# correct = 0
# with torch.no_grad():
#     for data, target in test_loader:
#         data, target = data.to(device), target.to(device)
#         pred = model(data).argmax(dim=1)
#         correct += pred.eq(target).sum().item()
# acc = correct / len(test_set)
# print(f"Test accuracy: {acc*100:.2f}%")

# # Save model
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
MODEL_PATH = os.path.join(MODEL_DIR, "digit_cnn.pth")

# ---------------- Data Transforms ----------------
transform_train = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.RandomAffine(0, translate=(0.1,0.1)),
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
        self.conv1 = nn.Conv2d(1,64,3,1)
        self.conv2 = nn.Conv2d(64,128,3,1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.fc1 = None  # will be initialized dynamically
        self.dropout2 = nn.Dropout2d(0.5)
        self.fc2 = nn.Linear(256,10)

    def forward(self,x):
        x = nn.functional.relu(self.conv1(x))
        x = nn.functional.relu(self.conv2(x))
        x = nn.functional.max_pool2d(x,2)
        x = self.dropout1(x)
        x = torch.flatten(x,1)

        # initialize fc1 dynamically
        if self.fc1 is None:
            self.fc1 = nn.Linear(x.shape[1],256).to(x.device)
        
        x = nn.functional.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return nn.functional.log_softmax(x, dim=1)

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

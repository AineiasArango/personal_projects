
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F


train_dataset = datasets.MNIST(root='dataset/', train = True, transform = transforms.ToTensor(), download = True)
train_loader = DataLoader(dataset = train_dataset, batch_size = 64, shuffle = True)
#create convolutional neural network
class CNN(nn.Module):
    def __init__(self, in_channels = 1, num_classes = 10):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels = 1, out_channels = 8, kernel_size = (3,3), stride = (1,1), padding = (1,1)) #same convolution
        self.pool = nn.MaxPool2d(kernel_size = (2,2), stride = (2,2))
        self.conv2 = nn.Conv2d(in_channels = 8, out_channels = 16, kernel_size = (3,3), stride = (1,1), padding = (1,1)) #same convolution
        self.fc1 = nn.Linear(16*7*7, num_classes)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc1(x)
        
        return x


learning_rate = 0.01
#create model, optimizer, and loss function
model = CNN()
optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)
criterion = nn.CrossEntropyLoss()

#perform training
num_epochs = 5
loss_list = []

for epoch in range(num_epochs):
    for x, y in train_loader:
        #forward
        z = model(x)
        loss = criterion(z,y)
        #backward
        optimizer.zero_grad()
        loss.backward()
        #gradient descent
        optimizer.step()
        loss_list.append(loss.data)
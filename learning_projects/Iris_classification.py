import torch
from sklearn import datasets
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torch import nn

torch.manual_seed(2)

iris = datasets.load_iris()

#_, ax = plt.subplots()
#scatter = ax.scatter(iris.data[:,0], iris.data[:,1], c=iris.target)
#ax.set(xlabel = iris.feature_names[0], ylabel = iris.feature_names[1])
#_ = ax.legend(scatter.legend_elements()[0], iris.target_names, loc = "lower right", title = "Classes")

#True values
X = iris.data
Y = iris.target

#Indices for test and validation data
x_train, x_val, y_train, y_val = train_test_split(X, Y, test_size = 0.33, random_state=42)

#Turn all arrays into torch tensors
x_train = x_train.reshape(-1, x_train.shape[1]).astype('float32')
x_val = x_val.reshape(-1, x_val.shape[1]).astype('float32')

x_train = torch.from_numpy(x_train)
x_val = torch.from_numpy(x_val)
y_train = torch.from_numpy(y_train)
y_val = torch.from_numpy(y_val)

y_train = y_train.type(torch.LongTensor)

#dataset
class Data(Dataset):
    def __init__(self):
        self.x = x_train
        self.y = y_train
        self.len = self.x.shape[0]
    def __getitem__(self,index):
        return self.x[index], self.y[index]
    def __len__(self):
        return self.len
    
data_set = Data()

trainloader = DataLoader(dataset = data_set, batch_size=64)

#build classifier
class Net(nn.Module):
    def __init__(self, D_in, H, D_out):
        super(Net, self).__init__()
        self.linear1 = nn.Linear(D_in, H)
        self.linear2 = nn.Linear(H, D_out)
    
    def forward(self,x):
        x = torch.sigmoid(self.linear1(x))
        x = self.linear2(x)
        return x
    
#decide dimension of layers
input_dim = 4
hidden_dim = 25
output_dim = 3
learning_rate = 0.1

#define model, optimizer, and loss function
model = Net(input_dim, hidden_dim, output_dim)
optimizer=torch.optim.SGD(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()

#apply learning
n_epochs = 1000
loss_list = []

for epoch in range(n_epochs):
    for x, y in trainloader:
        optimizer.zero_grad()
        z = model(x)
        loss = criterion(z,y)
        loss.backward()
        optimizer.step()
        loss_list.append(loss.data)
        
z = model(x_val)
yhat = torch.max(z.data,1)

        
        
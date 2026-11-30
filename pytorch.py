import torch
from torch import nn # nn contains all of pythorches building blocks for neurral networks
import matplotlib.pyplot as plt

# Y = bX + a
# check pytorch version
print(torch.__version__) #2.15.0 version of pytorch

# 1. Data preparing and loading
weight = 0.2 #it its a plus, its more likely to
# have a correlation (it is b in this case)
bias = 0.8 #this is to produce a. non-zero output
# (it is a in this case (constant))

start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)
# unsqueeze is to add a dimension to the tensor

y = weight * X + bias
print(X[:10], y[:10], len(X), len(y)) 
# print the first 10 values of X and y and the lenghts

### Splitting data into training and test sets:
train_split = int(0.8 * len(X)) # 80% of the data for training
X_train , y_train = X[:train_split], y[:train_split] # training data
X_test , y_test = X[train_split:], y[train_split:] # testing data

print(len(X_train), len(y_train), len(X_test), len(y_test)) # check the lengths of the training and testing data

# Visualizing the data
def plot_predictions(train_data=X_train,
                     train_labels=y_train,
                     test_data=X_test,
                     test_labels=y_test,
                     predictions=None):
    plt.figure(figsize=(10, 7))

    plt.scatter(train_data.squeeze().detach().cpu().numpy(),
                train_labels.squeeze().detach().cpu().numpy(),
                c="b", s=4, label="Training data")
    plt.scatter(test_data.squeeze().detach().cpu().numpy(),
                test_labels.squeeze().detach().cpu().numpy(),
                c="r", s=4, label="Testing data")

    if predictions is not None:
        plt.scatter(test_data.squeeze().detach().cpu().numpy(),
                    predictions.squeeze().detach().cpu().numpy(),
                    c="g", s=4, label="Predictions")

    plt.legend(prop={"size": 14})   
    
plot_predictions()
plt.show()
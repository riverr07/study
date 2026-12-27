import torch
from torch import nn # nn contains all of pythorches building blocks for neural networks
import matplotlib.pyplot as plt


"""def plot_predictions(X_train, y_train, X_test, predictions): # For plotting data
    plt.scatter(X_train, y_train, c="blue", label="Training data")
    plt.scatter(X_test, predictions, c="red", label="Predictions")
    plt.legend()
    plt.show()
"""

class LinearRegressionModel(nn. Module): # nn.Module is for models (PyTorch base class)
    def __init__(self): #initializer method
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1,
                                                requires_grad=True,
                                                dtype=torch.float)) # Dont need req gradient
        self.bias = nn.Parameter(torch.randn(1,
                                             requires_grad=True, # For gradient descent, keeps track of the graidents
                                             dtype=torch.float))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights * x + self.bias # Y = bX + a (b = weight, a = bias)


torch.manual_seed(42)

X_train = torch.linspace(-1, 1, 100)
y_train = 0.7 * X_train + 0.3
X_test = torch.randn(10)

model_0 = LinearRegressionModel()
loss_fn = nn.L1Loss() # Compute the average of the absolute diff between predicted target values (Less sensitive to outliers)
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.1) # SGD: Gradident descent with a small data batch

epochs = 1 # Hyperparameter (set it manually)

for epoch in range(epochs): #Training loop, 
    model_0.train() # Set training mode
    
    y_pred = model_0(X_train) # Input training data to model, get predictions

    loss = loss_fn(y_pred, y_train) # Calculate the loss

    optimizer.zero_grad() # Remove the gradients, reset direction
    
    loss.backward() # Compute gradient, check what each weight contributed, choose direction
    optimizer.step() # Change weights



"""with torch.inference_mode(): #Turns off gradient tracing, used when not training, no backpropagation because results arent saved
    y_preds = model_0(X_test)"""


# print(list(model_0.parameters()))
# print(model_0.state_dict())



# PYTORCH WORKFLOW
what_were_covering = {
    1: "data (prepare and load)",
    2: "build model",
    3: "fitting the model to data (training)",
    4: "making prediction and evaluating a model (inference)",
    5: "saving and loading a model",
    6: "putting it all together"
}

print(what_were_covering)


import torch
from torch import nn
import matplotlib.pyplot as plt
import seaborn as sns

# Check pytorch version
print(f"PyTorch version: {torch.__version__}")




# CREATE KNOWN PARAMETERS
weight = 0.7  # y = a + bx (here weight is b and bias is a)
bias = 0.3

# Create data
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)
y = weight * X + bias

print("The x values is:", X[:10])
print("The y values is:", y[:10])
print(f"Data lengths - X: {len(X)}, y: {len(y)}")

# CREATE TRAINING AND TEST SETS
train_split = int(0.8 * len(X))
print("\n")

X_train, y_train = X[:train_split], y[:train_split]  # 0 to 39
X_test, y_test = X[train_split:], y[train_split:]  # 40 to 49

print(f"Training set: {len(X_train)}, Test set: {len(X_test)}")

# PLOTTING FUNCTION
#def plot_predictions(train_data=X_train,
#                      train_labels=y_train,
#                      test_data=X_test,
#                      test_labels=y_test,
#                      predictions=None):
#     """
#     Plots training data, test data and compares predictions
#     using Matplotlib
#     """
#     plt.figure(figsize=(10, 7))
#
#     # Plot training data (blue)
#     plt.scatter(train_data, train_labels,
#                 color="blue", s=20, label="Training data")
#
#     # Plot test data (green)
#     plt.scatter(test_data, test_labels,
#                 color="green", s=40, label="Testing data")
#
#     # Plot predictions (red, optional)
#     if predictions is not None:
#         plt.scatter(test_data, predictions,
#                     color="red", s=60, label="Predictions")
#
#     plt.legend(fontsize=12)
#     plt.show()
#
# # THIS IS THE MISSING LINE - CALL THE FUNCTION!
# plot_predictions()








# BUILD OUR 1ST PYTORCH MODEL
# create linear regression model class
class LinearRegressionModel(nn.Module):   #almost everything in pytorch inherits from nn.module
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.rand(1, requires_grad=True, dtype=torch.float))  #start with a random weight and try to adjust it to the ideal weight.
        self.bias = nn.Parameter(torch.rand(1, requires_grad=True, dtype=torch.float)) # sattr with a random bias and try to adjust it to the ideal bias

    # forward method to define the computation in the model
    def forward(self, x: torch.Tensor) -> torch.Tensor:   # "x" is the input data
        return self.weights * x + self.bias   # this is the linear regression formula

# Create random seed for reproducibility
torch.manual_seed(42)

# Create instance of the model
model_0 = LinearRegressionModel()

# Check parameters
print("\nModel parameters:")
print(list(model_0.parameters()))
print("Model state dict:")
print(model_0.state_dict())

# Set up loss function and optimizer
loss_fn = nn.L1Loss()
print(f"\nLoss function: {loss_fn}")

# FIXED TYPO: .parameters() not .parameter()
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)
print(f"Optimizer: {optimizer}")






#Main Important topics statrt from here 0.1
# BUILDING A TRAINING LOOP AND A TESTTING LOOP IN PYTORCH
"""
1.  loop through the data and do
2.  Forward pass (this involves data moving through our models forward() func) to make prediction on propagation 
3.  calculate the loss(compare forward pass redictions to ground truth labels)
4.  Optimizer zero grid
5.  Loss backward - moves backward through the network to calculate the gradiants of each of the parametrs of our model  
    with respect to the loss
6.  Optimizer step - use the optimizer to adjust our model parameter to try and improve the loss(gradient descent)

"""



# An epoch is oen loop through the data(this is a hyperparameter bcuz we sei it ourselves)
epochs=1

#training
#1. loop through the data
#pass the data through the model for a num of epoches (e.g. 100)
for epoch in range(epochs):
    #set the model to training mode
    model_0.train()

    #1.Forward pass
    y_pred=model_0.forward(X_train)

    #2.calculate the loss (how diff are the mdoels predictions to the true values)
    loss=loss_fn(y_pred,y_train)   #lower loss better model

    # optimizer zero gradiant
    optimizer.zero_grad()

    #perform back propagation on the loss with respect to the parameter of the model
    loss.backward()

    #step the optimizer(perform gradiant descent)
    optimizer.step()

    #testing
    model_0.eval()




















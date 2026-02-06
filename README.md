# DECISION-TREE-BASED-ID3-ALGORITHM
EP3
import numpy as np
def sigmoid(x):
return 1 / (1 + np.exp(-x))
def sigmoid_derivative(x):
return x * (1 - x)
# Seed the random number generator for reproducibility
np.random.seed(42)
# Input dataset (XOR problem)
inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
# Output dataset
outputs = np.array([[0], [1], [1], [0]])
# Number of neurons in each layer
input_neurons = inputs.shape[1]
hidden_neurons = 2
output_neurons = outputs.shape[1]
# Initialize weights randomly with mean 0
weights_input_hidden = np.random.uniform(size=(input_neurons, hidden_neurons))
weights_hidden_output = np.random.uniform(size=(hidden_neurons, output_neurons))
# Learning rate
learning_rate = 0.5
# Number of training iteration
AD3461_ML LAB 15
epochs = 10000
for epoch in range(epochs):
# Forward pass
hidden_layer_activation = np.dot(inputs, weights_input_hidden)
hidden_layer_output = sigmoid(hidden_layer_activation)
final_layer_activation = np.dot(hidden_layer_output, weights_hidden_output)
predicted_output = sigmoid(final_layer_activation)
# Calculate error
error = outputs - predicted_output
# Backward pass
d_predicted_output = error * sigmoid_derivative(predicted_output)
error_hidden_layer = d_predicted_output.dot(weights_hidden_output.T)
d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)
# Update weights
weights_hidden_output += hidden_layer_output.T.dot(d_predicted_output) * learning_rate
weights_input_hidden += inputs.T.dot(d_hidden_layer) * learning_rate
if epoch % 1000 == 0:
loss = np.mean(np.abs(error))
print(f'Epoch {epoch}, Loss: {loss}')
# Testing the neural network
hidden_layer_activation = np.dot(inputs, weights_input_hidden)
hidden_layer_output = sigmoid(hidden_layer_activation)
final_layer_activation = np.dot(hidden_layer_output, weights_hidden_output)
predicted_output = sigmoid(final_layer_activation)
print("Predicted Output:")
print(predicted_output)

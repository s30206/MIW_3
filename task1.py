import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)


def load_data(filename):
    data = np.loadtxt(filename)
    input_data = data[:, :-1]
    target_values = data[:, -1].reshape(-1, 1)
    return input_data, target_values


def train_test_split(input_data, target_values, test_ratio=0.2):
    n_samples = input_data.shape[0]
    indices = np.random.permutation(n_samples)

    test_size = int(n_samples * test_ratio)

    test_indices = indices[:test_size]
    train_indices = indices[test_size:]

    return (
        input_data[train_indices],
        input_data[test_indices],
        target_values[train_indices],
        target_values[test_indices],
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)


def tanh(x):
    return np.tanh(x)


def tanh_deriv(x):
    return 1 - np.tanh(x) ** 2


def relu(x):
    return np.maximum(0, x)


def relu_deriv(x):
    return (x > 0).astype(float)


class NeuralNetwork:

    def __init__(self, input_size, hidden_size, activation="tanh"):

        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.1
        self.bias_hidden = np.zeros((1, hidden_size))

        self.weights_hidden_output = np.random.randn(hidden_size, 1) * 0.1
        self.bias_output = np.zeros((1, 1))

        if activation == "tanh":
            self.activation_function = tanh
            self.activation_derivative = tanh_deriv
        elif activation == "sigmoid":
            self.activation_function = sigmoid
            self.activation_derivative = sigmoid_deriv
        elif activation == "relu":
            self.activation_function = relu
            self.activation_derivative = relu_deriv

    def forward(self, input_data):

        self.hidden_linear = np.dot(input_data, self.weights_input_hidden) + self.bias_hidden
        self.hidden_activation = self.activation_function(self.hidden_linear)

        self.output_linear = np.dot(self.hidden_activation, self.weights_hidden_output) + self.bias_output

        return self.output_linear

    def mse(self, predicted_values, target_values):
        return np.mean((predicted_values - target_values) ** 2)

    def backward(self, input_data, target_values, predicted_values, learning_rate):

        output_error = predicted_values - target_values

        gradient_w_hidden_output = np.dot(self.hidden_activation.T, output_error)
        gradient_bias_output = np.mean(output_error, axis=0)

        hidden_error = np.dot(output_error, self.weights_hidden_output.T)
        hidden_gradient = hidden_error * self.activation_derivative(self.hidden_linear)

        gradient_w_input_hidden = np.dot(input_data.T, hidden_gradient)
        gradient_bias_hidden = np.mean(hidden_gradient, axis=0)

        self.weights_hidden_output -= learning_rate * gradient_w_hidden_output
        self.bias_output -= learning_rate * gradient_bias_output

        self.weights_input_hidden -= learning_rate * gradient_w_input_hidden
        self.bias_hidden -= learning_rate * gradient_bias_hidden

    def train_batch(self, input_data, target_values, learning_rate=0.01, epochs=2000):

        loss_history = []

        for _ in range(epochs):
            predictions = self.forward(input_data)

            loss = self.mse(predictions, target_values)
            loss_history.append(loss)

            self.backward(input_data, target_values, predictions, learning_rate)

        return loss_history

    def train_online(self, input_data, target_values, learning_rate=0.01, epochs=200):

        loss_history = []

        for _ in range(epochs):

            shuffled_indices = np.random.permutation(len(input_data))

            for index in shuffled_indices:
                sample_input = input_data[index:index + 1]
                sample_target = target_values[index:index + 1]

                prediction = self.forward(sample_input)

                self.backward(sample_input, sample_target, prediction, learning_rate)

            epoch_loss = self.mse(self.forward(input_data), target_values)
            loss_history.append(epoch_loss)

        return loss_history


def evaluate(model, train_inputs, train_targets, test_inputs, test_targets):
    train_predictions = model.forward(train_inputs)
    test_predictions = model.forward(test_inputs)

    train_mse = model.mse(train_predictions, train_targets)
    test_mse = model.mse(test_predictions, test_targets)

    print("Train MSE:", train_mse)
    print("Test  MSE:", test_mse)

    if train_mse < test_mse * 0.5:
        print("Possible OVERFITTING")
    elif train_mse > test_mse * 1.5:
        print("Possible UNDERFITTING")
    else:
        print("Fit seems reasonable")

    return train_predictions, test_predictions


for dataset_index in range(1, 17):
    print("\n==============================")
    print(f"DATASET: dane{dataset_index}.txt")
    print("==============================")

    input_data, target_values = load_data(f"dane{dataset_index}.txt")

    train_inputs, test_inputs, train_targets, test_targets = train_test_split(
        input_data, target_values
    )

    feature_mean = train_inputs.mean(axis=0)
    feature_std = train_inputs.std(axis=0)

    train_inputs = (train_inputs - feature_mean) / feature_std
    test_inputs = (test_inputs - feature_mean) / feature_std

    print("\nTraining TANH network (batch)...")

    network = NeuralNetwork(
        input_size=train_inputs.shape[1],
        hidden_size=10,
        activation="tanh"
    )

    loss_history = network.train_batch(train_inputs, train_targets)

    evaluate(network, train_inputs, train_targets, test_inputs, test_targets)

    plt.figure()
    plt.plot(loss_history)
    plt.title(f"Batch Training Loss - dane{dataset_index}.txt")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.show()

    print("\nTraining TANH network (online)...")

    network_online = NeuralNetwork(
        input_size=train_inputs.shape[1],
        hidden_size=10,
        activation="tanh"
    )

    online_loss = network_online.train_online(train_inputs, train_targets)

    evaluate(network_online, train_inputs, train_targets, test_inputs, test_targets)

    print("\nTraining RELU network...")

    network_relu = NeuralNetwork(
        input_size=train_inputs.shape[1],
        hidden_size=10,
        activation="relu"
    )

    relu_loss = network_relu.train_batch(train_inputs, train_targets)

    evaluate(network_relu, train_inputs, train_targets, test_inputs, test_targets)

    x_plot = np.linspace(min(input_data), max(input_data), 200).reshape(-1, 1)
    x_plot_norm = (x_plot - feature_mean) / feature_std
    y_plot = network.forward(x_plot_norm)

    plt.figure()
    plt.scatter(input_data, target_values)
    plt.plot(x_plot, y_plot)
    plt.title(f"Regression Fit - dane{dataset_index}.txt")
    plt.show()

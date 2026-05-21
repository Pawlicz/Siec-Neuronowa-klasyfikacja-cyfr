from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np


class Sigmoid():
    def forward(self, s):
        np.clip(s, -500, 500, out=s)
        return 1/(1 + np.exp(-s))

    def backward(self, s):
        sig = self.forward(s)
        return sig * (1 - sig)


class ReLu():
    def forward(self, s):
        return np.maximum(0, s)

    def backward(self, s):
        return np.where(s > 0, 1, 0)


# Multilayer Perceptron
class MLP():
    def __init__(self, input_size, hidden_layer_sizes, output_size,
                 activation_fun, learning_rate, batch_size):
        self.weights = []
        self.biases = []
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.activation_fun = activation_fun
        self.pre_activation = []
        self.activation = []
        layer_sizes = [input_size] + hidden_layer_sizes + [output_size]
        for i in range(len(layer_sizes) - 1):
            self.weights.append(
                np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * 0.01
                )
            self.biases.append(np.zeros(layer_sizes[i + 1]))

    def forward(self, X):
        self.pre_activation = []
        self.activation = []
        curr_input = X
        for i in range(len(self.weights)):
            weights, biases = self.weights[i], self.biases[i]
            pre_act = curr_input@weights + biases
            self.pre_activation.append(pre_act)
            if i < len(self.weights) - 1:
                curr_input = self.activation_fun.forward(pre_act)
            else:
                curr_input = self.softmax(pre_act)
            self.activation.append(curr_input)
        return curr_input

    def softmax(self, s):
        shifted_vals = s - np.max(s, axis=1, keepdims=True)
        exp_vals = np.exp(shifted_vals)
        return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

    def cross_entropy(self, y_true, y_pred):
        size = y_true.shape[0]
        L = -np.log(y_pred[range(size), y_true] + 1e-8)
        return np.sum(L) / size

    # back propagation here


def one_hot_encoding(labels, num_classes):
    return np.eye(num_classes)[labels]


def get_data():
    return datasets.load_digits()


def clear_data(data):
    return data.data, data.target


def train_validate_test_split(data, target, test_size, validate_size):
    X_train, X_test, Y_train, Y_test = train_test_split(
        data, target, test_size=test_size, stratify=target
    )
    X_train, X_validate, Y_train, Y_validate = train_test_split(
        X_train, Y_train, test_size=validate_size, stratify=Y_train
    )
    return X_train, Y_train, X_validate, Y_validate, X_test, Y_test


def main():
    data, target = clear_data(get_data())


if __name__ == "__main__":
    main()

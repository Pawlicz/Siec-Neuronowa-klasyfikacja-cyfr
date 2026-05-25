from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np
from wykresy import plot_learning_curves, plot_multi_learning_curves
from wykresy import plot_confusion_matrix


class Sigmoid():
    def forward(self, s):
        np.clip(s, -500, 500, out=s)
        return 1/(1 + np.exp(-s))

    def derivative(self, s):
        sig = self.forward(s)
        return sig * (1 - sig)


class ReLu():
    def forward(self, s):
        return np.maximum(0, s)

    def derivative(self, s):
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

    # back propagation
    # Stochastic Gradient Descend
    def SGD(self, X, y, eras, X_val=None, y_val=None):
        X_size = X.shape[0]
        history = {'loss': [], 'acc': []}
        history_val = {'loss': [], 'acc': []}
        for era in range(eras):
            era_loss = 0.0
            batch_count = 0

            randomize = np.random.permutation(X_size)
            X, y = X[randomize], y[randomize]

            for start in range(0, X_size, self.batch_size):
                X_batch = X[start:start + self.batch_size]
                y_batch = y[start:start + self.batch_size]
                n = X_batch.shape[0]

                y_prediction = self.forward(X_batch)
                y_answers = one_hot_encoding(y_prediction.shape[1], y_batch)

                era_loss += self.cross_entropy(y_batch, y_prediction)
                batch_count += 1

                loss_func = y_prediction - y_answers
                loss_func /= n

                for i in reversed(range(len(self.weights))):
                    layer_input = self.activation[i - 1] if i > 0 else X_batch

                    dW = layer_input.T @ loss_func
                    dB = np.sum(loss_func, axis=0)  # średnia z batchy

                    if i > 0:
                        loss_func = loss_func @ self.weights[i].T
                        loss_func *= self.activation_fun.derivative(
                            self.pre_activation[i-1]
                        )

                    self.weights[i] -= self.learning_rate * dW
                    self.biases[i] -= self.learning_rate * dB

            history['loss'].append(era_loss / batch_count)
            history['acc'].append(self.accuracy(X, y))

            if X_val is not None and y_val is not None:
                val_results = self.validate(X_val, y_val)
                history_val['loss'].append(val_results['loss'])
                history_val['acc'].append(val_results['acc'])
        return history, history_val

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y)

    def validate(self, X, y):
        loss = self.cross_entropy(y, self.forward(X))
        accuracy = self.accuracy(X, y)
        return {'loss': loss, 'acc': accuracy}


def one_hot_encoding(num_classes, labels):
    return np.eye(num_classes)[labels]


def get_data():
    return datasets.load_digits()


def clear_data(data):
    return data.data / 16.0, data.target


def train_validate_test_split(data, target, test_size=0.2, validate_size=0.25):
    X_train, X_test, Y_train, Y_test = train_test_split(
        data, target, test_size=test_size, stratify=target
    )
    X_train, X_validate, Y_train, Y_validate = train_test_split(
        X_train, Y_train, test_size=validate_size, stratify=Y_train
    )
    return X_train, Y_train, X_validate, Y_validate, X_test, Y_test


def run_experiment(hidden_layers, activation, lr, batch_size,
                   X_train, y_train, X_val, y_val, eras=100):
    model = MLP(
        input_size=64,
        hidden_layer_sizes=hidden_layers,
        output_size=10,
        activation_fun=activation,
        learning_rate=lr,
        batch_size=batch_size,
    )
    history, hisotry_val = model.SGD(X_train, y_train, eras,
                                     X_val, y_val)
    return model, history, hisotry_val


def experiment_architecture(X_train, Y_train, X_val, Y_val, X_test, Y_test):
    experiments_sig = []
    experiments_relu = []
    print("Sigmoida experiment")
    print('Accuracy na zbiorze testowym: ')
    for layers in [[64, 64], [128, 64], [128, 32], [64, 32], [64, 16]]:
        model, history, history_val = run_experiment(
            layers, Sigmoid(), 0.5, 16,    # layers, function, lerning_r, batch
            X_train, Y_train, X_val, Y_val
        )
        experiments_sig.append({'label': f"{layers[0]}-{layers[1]}-Sig",
                                'train': history, 'val': history_val})
        test_acc = model.accuracy(X_test, Y_test)
        print(f"{layers}:  {test_acc:.4f}")

    print("ReLu experiment")
    print('Accuracy na zbiorze testowym: ')
    for layers in [[64, 64], [128, 64], [128, 32], [64, 32]]:
        model, history, history_val = run_experiment(
            layers, ReLu(), 0.5, 16,    # layers, function, lerning_r, batch
            X_train, Y_train, X_val, Y_val
        )
        experiments_relu.append({'label': f"{layers[0]}-{layers[1]}-ReLu",
                                'train': history, 'val': history_val})
        test_acc = model.accuracy(X_test, Y_test)
        print(f"{layers}:  {test_acc:.4f}")

        plot_multi_learning_curves(experiments_sig, 'Architektury_sigmoid.png',
                                   'Architektury Sigmoid')
        plot_multi_learning_curves(experiments_relu, 'Architektury_ReLu.png',
                                   'Architektury ReLu')


def experiment_learn_rate(X_train, Y_train, X_val, Y_val, X_test, Y_test):
    experiments = []
    print('Learning rate experiment')
    print('Accuracy na zbiorze testowym: ')
    for learning_rate in [0.05, 0.3, 0.5, 0.6]:
        model, history, history_val = run_experiment(
            [64, 32], ReLu(), learning_rate, 16,
            X_train, Y_train, X_val, Y_val
        )
        experiments.append({'label': f"{learning_rate}",
                            'train': history, 'val': history_val})
        test_acc = model.accuracy(X_test, Y_test)
        print(f"{learning_rate}:  {test_acc:.4f}")
        plot_multi_learning_curves(experiments, 'Learning_rate.png',
                                   'Learning Rate')


def experiment_batch_size(X_train, Y_train, X_val, Y_val, X_test, Y_test):
    experiments = []
    print('Batch size experiment')
    print('Accuracy na zbiorze testowym: ')
    for batch_size in [6, 7, 16, 32, 128, 256]:
        model, history, history_val = run_experiment(
            [64, 32], ReLu(), 0.4, batch_size,
            X_train, Y_train, X_val, Y_val
        )
        experiments.append({'label': f"{batch_size}",
                            'train': history, 'val': history_val})
        test_acc = model.accuracy(X_test, Y_test)
        print(f"{batch_size}:  {test_acc:.4f}")
        plot_multi_learning_curves(experiments, 'Batch_size.png',
                                   'Batch size')


def main():
    data, target = clear_data(get_data())
    X_train, Y_train, X_val, Y_val, X_test, Y_test = train_validate_test_split(
        data, target, 0.2, 0.25
    )
    model, history, history_val = run_experiment(
        [64, 32], ReLu(), 0.4, 32,    # layers, function, lerning_r, batch
        X_train, Y_train, X_val, Y_val
    )
    test_acc = model.accuracy(X_test, Y_test)
    print(f"Accuracy na zbiorze testowym: {test_acc:.4f}")
    plot_learning_curves(history, history_val, './pierwszy_wykres.png',
                         f"Accuracy on Test set: {test_acc:.4f}")
    plot_confusion_matrix(Y_test, model.predict(X_test),
                          'Best_consfusin_matrix.png')

    # learn_rate, batch, architecture

    # experiment_architecture(X_train, Y_train, X_val, Y_val, X_test, Y_test)
    # experiment_learn_rate(X_train, Y_train, X_val, Y_val, X_test, Y_test)
    # experiment_batch_size(X_train, Y_train, X_val, Y_val, X_test, Y_test)


if __name__ == "__main__":
    main()

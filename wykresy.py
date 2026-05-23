import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def plot_learning_curves(train_history, val_history, filename, title=''):
    """
    Rysuje krzywe uczenia: loss i accuracy na zbiorze treningowym i walidacyjnym.

    Parametry:
        train_history : dict {'loss': [...], 'acc': [...]}
            Historia zwrócona przez model.SGD()
        val_history   : dict {'loss': [...], 'acc': [...]}
            Historia walidacyjna – lista wyników model.validate() po każdej epoce
        title         : str
            Tytuł wykresu
        filename      : str lub None
            Ścieżka zapisu pliku .png. Jeśli None – wyświetla okno.
    """
    epochs = range(1, len(train_history['loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if title:
        fig.suptitle(title, fontsize=13)

    # --- Loss ---
    axes[0].plot(epochs, train_history['loss'], label='train')
    axes[0].plot(epochs, val_history['loss'],   label='val', linestyle='--')
    axes[0].set_title('Loss/uncertainty')
    axes[0].set_xlabel('Epoka')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_ylim(0, 2)

    # --- Accuracy ---
    axes[1].plot(epochs, train_history['acc'], label='train')
    axes[1].plot(epochs, val_history['acc'],   label='val', linestyle='--')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoka')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def plot_multi_learning_curves(experiments, filename, title=''):
    """
    Rysuje krzywe uczenia dla wielu eksperymentów na jednym wykresie.

    Parametry:
        experiments : list of dict
            Każdy element:
            {
                'label'  : str,              # nazwa eksperymentu (do legendy)
                'train'  : {'loss', 'acc'},  # historia treningowa
                'val'    : {'loss', 'acc'},  # historia walidacyjna
            }
        title    : str
        filename : str lub None

    Przykład użycia:
        plot_multi_learning_curves([
            {'label': 'lr=0.01', 'train': h1_train, 'val': h1_val},
            {'label': 'lr=0.1',  'train': h2_train, 'val': h2_val},
        ], title='Porównanie learning rates', filename='exp_lr.png')
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if title:
        fig.suptitle(title, fontsize=13)

    for exp in experiments:
        label = exp['label']
        epochs = range(1, len(exp['train']['loss']) + 1)

        axes[0].plot(epochs, exp['train']['loss'], label=f'{label} train')
        axes[0].plot(epochs, exp['val']['loss'],   label=f'{label} val', linestyle='--')

        axes[1].plot(epochs, exp['train']['acc'],  label=f'{label} train')
        axes[1].plot(epochs, exp['val']['acc'],    label=f'{label} val', linestyle='--')

    axes[0].set_title('Loss/uncertainty')
    axes[0].set_xlabel('Epoka')
    axes[0].set_ylabel('Loss')
    axes[0].legend(fontsize=8)
    axes[0].grid(True)
    axes[0].set_ylim(0, 2)

    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoka')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, filename,
                          class_names=None, title='Confusion Matrix'):
    """
    Rysuje confusion matrix.

    Parametry:
        y_true      : array-like, prawdziwe etykiety
        y_pred      : array-like, przewidziane etykiety (z model.predict())
        class_names : list lub None – nazwy klas; jeśli None używa liczb 0-N
        title       : str
        filename    : str lub None
    """
    cm = confusion_matrix(y_true, y_pred)

    if class_names is None:
        class_names = list(range(cm.shape[0]))

    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def plot_accuracy_bar(results, filename,
                      title='Porównanie accuracy na zbiorze testowym'):
    """
    Rysuje wykres słupkowy accuracy dla wielu konfiguracji.

    Parametry:
        results  : list of (label, accuracy)
            np. [('Arch-A', 0.96), ('Arch-B', 0.97), ...]
        title    : str
        filename : str lub None
    """
    labels   = [r[0] for r in results]
    accs     = [r[1] for r in results]
    colors   = ['steelblue' if a < max(accs) else 'darkorange' for a in accs]

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.5), 5))
    bars = ax.bar(labels, accs, color=colors, edgecolor='black', width=0.5)

    # Wartość nad każdym słupkiem
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{acc:.4f}',
                ha='center', va='bottom', fontsize=9)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

from sklearn import datasets


def get_data():
    return datasets.load_digits()


def main():
    print(get_data())


if __name__ == "__main__":
    main()

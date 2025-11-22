import numpy as np
import gzip
import os
import urllib.request

class MNISTLoader:
    def __init__(self, base_url='https://storage.googleapis.com/cvdf-datasets/mnist/'):
        self.base_url = base_url
        self.files = {
            'train_img': 'train-images-idx3-ubyte.gz',
            'train_lbl': 'train-labels-idx1-ubyte.gz',
            'test_img': 't10k-images-idx3-ubyte.gz',
            'test_lbl': 't10k-labels-idx1-ubyte.gz'
        }

    def download_data(self):
        for file in self.files.values():
            if not os.path.exists(file):
                print(f"Downloading {file}...")
                urllib.request.urlretrieve(self.base_url + file, file)

    def _load_images(self, filename):
        with gzip.open(filename, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        return data.reshape(-1, 784).astype(np.float32) / 255.0

    def _load_labels(self, filename):
        with gzip.open(filename, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=8)
        return data

    def one_hot_encode(self, labels, num_classes=10):
        return np.eye(num_classes)[labels]

    def load(self):
        self.download_data()

        x_train = self._load_images(self.files['train_img'])
        y_train = self.one_hot_encode(self._load_labels(self.files['train_lbl']))

        x_test = self._load_images(self.files['test_img'])
        y_test = self.one_hot_encode(self._load_labels(self.files['test_lbl']))

        return (x_train, y_train), (x_test, y_test)

import numpy as np
import pandas as pd
import os
import cv2
import matplotlib.pyplot as plt
import random as rdm
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers
from tensorflow.keras import models
from IPython.display import SVG
from tensorflow.keras.utils import model_to_dot
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print(os.listdir('../flowers'))
daisy_dir = '../daisy'
rose_dir='../rose'
sunflower_dir='../sunflower'
tulip_dir='../tulip'

X = []
y_label = []
imgsize = 150

def training_data(label, data_dir):
    print("正在读入值：", data_dir)
    for img in os.listdir(data_dir):
        path = os.path.join(data_dir, img)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.resize(img, (imgsize, imgsize))
        X.append(np.array(img))
        y_label.append(str(label))

training_data('daisy', daisy_dir)
training_data('rose', rose_dir)
training_data('sunflower', sunflower_dir)
training_data('tulip', tulip_dir)

fig, ax = plt.subplots(5,2)
fig.set_size_inches(15, 15)
for i in range(5):
    for j in range(2):
        r = rdm.randint(0, len(X))
        ax[i, j].imshow(X[r])
        ax[i, j].set_title('Flower:' + y_label[r])
plt.tight_layout()

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_label)
y = to_categorical(y, 4)
X = np.array(X)
y
X = X/255
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

cnn = models.Sequential()
cnn.add(layers.Conv2D(32, (3, 3), activation = 'relu', input_shape=(150, 150, 3)))
cnn.add(layers.MaxPooling2D((2, 2)))
cnn.add(layers.Conv2D(64, (3, 3), activation = 'relu'))
cnn.add(layers.MaxPooling2D((2, 2)))
cnn.add(layers.Conv2D(128, (3, 3), activation = 'relu'))
cnn.add(layers.MaxPooling2D((2, 2)))
cnn.add(layers.Flatten())
cnn.add(layers.Dense(512, activation = 'relu'))
cnn.add(layers.Dense(4, activation='softmax'))
cnn.compile(loss='categorical_crossentropy', optimizer='RMSprop', metrics=['acc'])

SVG(model_to_dot(cnn).create(prog='dot', format='svg'))
history = cnn.fit(X_train, y_train, epochs = 30, validation_split=0.2)

def show_history(history):
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(loss) + 1)
    plt.figure(figsize = (12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, 'bo', label = 'Training loss')
    plt.plot(epochs, val_loss, 'b', label = 'Validation loss')
    plt.title('Training and validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    acc = history.history['acc']
    val_acc = history.history['val_acc']
    plt.subplot(1, 2, 2)
    plt.plot(epochs, acc, 'bo', label='Training acc')
    plt.plot(epochs, val_acc, 'b', label='Validation acc')
    plt.title('Training and validation accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

show_history(history)

result = cnn.evaluate(X_test, y_test)
print('数据增强之前CNN的测试准确率为', "{0:.2f}%".format(result[1]*100))
prediction = cnn.predict(X_test)
prediction[0]
print('第一张测试图片的分类结果为：', np.argmax(prediction[0]))

## 数据增强
augs_gen = ImageDataGenerator(
    featurewise_center=False,
    samplewise_center=False,
    featurewise_std_normalization=False,
    samplewise_std_normalization=False,
    zca_whitening=False,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    vertical_flip=False)

augs_gen.fit(X_train)
history = cnn.fit(augs_gen.flow(X_train, y_train, batch_size=16), epochs = 30, verbose = 1)
result = cnn.evaluate(X_test, y_test)
print('数据增强之后CNN的测试准确率为', "{0:.2f}%".format(result[1]*100))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,LSTM
import math
from sklearn.metrics import mean_squared_error


## 导入数据
df_app = pd.read_csv('../App.csv', index_col='Data', parse_dates=['Date'])
df_app

## 数据可视化
plt.style.use('fivethirtyeight')
df_app["Activation"].plot(figsize=(12,4), legend=True)
plt.title('App Activation Count')
plt.show()

### 数据清洗
df_app.isna().sum()
(df_app.Activation < 0).values.any()

## 拆分数据集
Train = df_app[: '2020-09-30'].iloc[:,0:1].values
Test = df_app['2020-10-01':].iloc[:,0:1].values
df_app["Activation"][:'2020-09-30'].plot(figsize=(12, 4), legend=True)
df_app["Activation"]['2020-10-01':].plot(figsize=(12, 4), legend=True)
plt.legend(['Training set (Before October 2020)', 'Test set (2020 October and beyond)'])
plt.title('App Activation Count')
plt.show()

print('训练集的形状是：', Train.shape)
print('测试集的形状是：', Test.shape)

## 特征工程
Scaler = MinMaxScaler(feature_range=(0, 1))
Train = Scaler.fit_transform(Train)

## 构建特征集和标签集
X_train = []
y_train = []
for i in range(60, Train.size):
    X_train.append(Train[i-60:i,0])
    y_train.append(Train[i,0])
X_train, y_train = np.array(X_train),np.array(y_train)
x_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1],1))

TrainTest = df_app["Activation"][:]
inputs = TrainTest[len(TrainTest) - len(Test) - 60:].values
inputs = inputs.reshape(-1, 1)
inputs = Scaler.transform(inputs)
X_test = []
y_test = []
for i in range(60, inputs.size):
    X_test.append(inputs[i-60:i,0])
    y_test.append(inputs[i,0])
X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

## 选择算法
#!pip install keras
#!pip install tensorflow

rnn_lstm = Sequential()
rnn_lstm.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
rnn_lstm.add(LSTM(units=50, return_sequences=True))
rnn_lstm.add(LSTM(units=50, return_sequences=True))
rnn_lstm.add(LSTM(units=50))
rnn_lstm.add(Dense(units=1))
# rnn_lstm.compile(loss='mse',optimizer='rmsprop',metrics=['mae'])
rnn_lstm.compile(optimizer='rmsprop', loss='mean_squared_error')
rnn_lstm.summary()

history = rnn_lstm.fit(X_train, y_train, epochs=50, batch_size=64, validation_split=0.2)

def show_history(history):
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(loss) + 1)
    plt.figure(figsize = (12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, 'bo', label='Training loss')
    plt.plot(epochs, val_loss, 'b', label='Validation loss')
    plt.title('Training and validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

show_history(history)

def plot_predictions(test, predicted):
    plt.plot(test, color='red', label='Real Count')
    plt.plot(predicted, color='blue', label='Predicted Count')
    plt.title('Flower App Activation Prediction')
    plt.xlabel('Time')
    plt.ylabel('Flower App Activation Count')
    plt.legend()
    plt.show()

Pred = rnn_lstm.predict(X_test)
Pred = Scaler.inverse_transform(Pred)
plot_predictions(Test, Pred)

def return_rmse(test, predicted):
    rmse = math.sqrt(mean_squared_error(test, predicted))
    print("MSE损失值 {}.".format(rmse))

return_rmse(y_test, Pred)
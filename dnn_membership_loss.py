import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import keras
from keras.models import Sequential
from keras.layers import Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve
from sklearn.metrics import auc


df_member = pd.read_csv('易速鲜花会员留存.csv')
# df_member

### 数据清洗
df_member['总消费'] = pd.to_numeric(df_member['总消费'], errors='coerce')
df_member['总消费'].fillna(0, inplace=True)

### 数据可视化
plt.figure(figsize=(10, 8))
plt.subplot(2, 2, 1)
ax = df_member.groupby('性别').count()['用户码'].plot.pie(autopct='%1.0f%%')
plt.subplot(2, 2, 2)
ax = df_member.groupby('会费支付方式').count()['用户码'].plot.pie(autopct='%1.0f%%')
plt.subplot(2, 2, 3)
ax = df_member.groupby('会员卡类型').count()['用户码'].plot.pie(autopct='%1.0f%%')
plt.subplot(2, 2, 4)
ax = df_member.groupby('已停付会费').count()['用户码'].plot.pie(autopct='%1.0f%%')
plt.show()

plt.figure(figsize=(6, 4))
ax = df_member.groupby('已停付会费').count()['用户码'].plot.pie(autopct='%1.0f%%')
plt.xlabel('是否流失')
plt.show()


### 特征工程
df_member['已停付会费'].replace(to_replace='是', value=1, inplace=True)
df_member['已停付会费'].replace(to_replace='否', value=0, inplace=True)
df_member['性别'].replace(to_replace='女', value=0, inplace=True)
df_member['性别'].replace(to_replace='男', value=1, inplace=True)

binary_features = ['玫瑰套餐', '紫罗兰套餐', '郁金香套餐', '百合套餐', '康乃馨套餐', '胡姬花套餐', '生日套餐', '情人节套餐']
for field in binary_features:
    df_member[field] = df_member[field] == '是'

# df_member
### 数据整理
category_features = ['会员卡类型', '会员支付方式']
df_member = pd.get_dummies(df_member, drop_first=True, columns=category_features)
# df_member

### 构建特征集和标签集
X = df_member.drop(['用户码', '已停付会费'], axis = 1)
y = df_member.已停付会费.values

### 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)

### 逻辑回归模型
lr = LogisticRegression()
lr.fit(X_train, y_train)
print("SK-learn 逻辑回归预测准确率{:.2f}%".format(lr.score(X_test, y_test)*100))
y_pred = lr.predict(X_test)
print("逻辑回归对测试集第一个用户的预测结果", y_pred[0])

#### 混淆矩阵
def show_matrix(y_test, y_pred, label):
    cm = confusion_matrix(y_test, y_pred)
    plt.title(label)
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", cbar=False)
    plt.show()

show_matrix(y_test, y_pred, label='混淆矩阵（逻辑回归）')

def show_report(X_test, y_test, y_pred):
    print(classification_report(y_test, y_pred, labels=[0, 1]))

show_report(X_test, y_test, y_pred)


### 神经网络模型
#!pip install keras
#!pip install tensorflow

dnn = Sequential()
dnn.add(Dense(units=12, input_dim=17, activation='relu'))
dnn.add(Dense(units=24, activation='relu'))
dnn.add(Dense(units=1, activation='sigmoid'))
dnn.summary()
dnn.compile(optimizer = 'RMSProp', loss = 'binary_crossentropy', metrics = ['acc'])
# X_train.shape
X_train = np.asarray(X_train).astype(np.float32)
X_test = np.asarray(X_test).astype(np.float32)
# X_train.dtype
history = dnn.fit(X_train, y_train, epochs=30, batch_size=64, validation_split=0.2)

def show_history(history):
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(loss) + 1)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, 'bo', label='Training loss')
    plt.plot(epochs, val_loss, 'b', label='Validation loss')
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
result = dnn.evaluate(X_test, y_test)
print('DNN 的测试准确率为', "{0:.2f}%".format(result[1]*100))

prediction = dnn.predict(X_test)
print('第一个用户分类结果为：', np.argmax(prediction[0]))

y_pred = dnn.predict(X_test, batch_size=10)
y_pred_dnn = np.round(y_pred)
show_matrix(y_test, y_pred_dnn, label='混淆矩阵（神经网络归一化之前）')
show_report(X_test, y_test, y_pred_dnn)

### 神经网络模型-归一化之后
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

history = dnn.fit(X_train, y_train, epochs=30, batch_size=64, validation_split=0.2)
show_history(history)

result = dnn.evaluate(X_test, y_test)
print('DNN 归一化之后的测试准确率为', "{0:.2f}%".format(result[1]*100))

y_pred = dnn.predict(X_test, batch_size=10)
y_pred_dnn_scale = np.round(y_pred)
show_matrix(y_test, y_pred_dnn_scale, label='混淆矩阵（神经网络 归一化之后）')
show_report(X_test, y_test, y_pred_dnn_scale)

#### ROC曲线和AUC
y_pred_logreg = lr.predict_proba(X_test)[:, 1]
fpr_logreg, tpr_logreg, thresholds_logreg = roc_curve(y_test, y_pred_logreg)
auc_logreg = auc(fpr_logreg, tpr_logreg)

y_pred_dnn_scale = dnn.predict(X_test).ravel()
fpr_dnn_scale, tpr_dnn_scale, thresholds_dnn_scale = roc_curve(y_test, y_pred_dnn_scale)
auc_dnn_scale = auc(fpr_dnn_scale, tpr_dnn_scale)

plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr_logreg, tpr_logreg, label='逻辑回归（area={:.3f}）'.format(auc_logreg))
plt.plot(fpr_dnn_scale, tpr_dnn_scale, label='神经网络（area={:.3f}）'.format(auc_dnn_scale))
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC 曲线')
plt.legend(loc='best')
plt.show()


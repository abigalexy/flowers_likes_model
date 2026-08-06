import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (f1_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import VotingClassifier
import keras
from keras.models import Sequential
from keras.layers import Dense


df_fission = pd.read_csv('易速鲜花裂变转化.csv')
print('用户数：', df_fission.count()['用户码'])
# df_fission

df_fission['性别'].replace("女", 0, inplace = True)
df_fission['性别'].replace("男", 1, inplace = True)
print("Gender unique values", df_fission['性别'].unique())
df_fission = pd.get_dummies(df_fission, drop_first = True)

fig = sns.countplot('是否转化', data = df_fission)
fig.set_ylabel("数目")
plt.show()

### 构建特征和标签数据集
X = df_fission.drop(['用户码', '是否转化'], axis = 1)
y = df_fission.是否转化.values
# X

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# X_train

def show_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.title("混淆矩阵")
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", cbar=False)
    plt.show()

dt = BaggingClassifier(DecisionTreeClassifier())
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)
print("决策树测试准确率：{:.2f}%".format(dt.score(X_test, y_test)*100))
print("决策树测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))
bdt = BaggingClassifier(DecisionTreeClassifier())
bdt.fit(X_train, y_train)
y_pred = bdt.predict(X_test)
print("决策树Bagging 测试准确率：{:.2f}%".format(bdt.score(X_test, y_test)*100))
print("决策树Bagging 测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))
show_matrix(y_test, y_pred)
f1_bdt = f1_score(y_test, y_pred)*100

rf = RandomForestClassifier()
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
print("随机森林测试准确率：{:.2f}%".format(rf.score(X_test, y_test)*100))
print("随机森林测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))
show_matrix(y_test, y_pred)
f1_rf = f1_score(y_test, y_pred)*100

ext = ExtraTreesClassifier()
ext.fit(X_train, y_train)
y_pred = ext.predict(X_test)
print("极端随机森林测试准确率：{:.2f}%".format(ext.score(X_test, y_test)*100))
print("极端随机森林测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))
show_matrix(y_test, y_pred)
f1_ext = f1_score(y_test, y_pred)*100

dt = DecisionTreeClassifier()
ada = AdaBoostClassifier(dt)
ada.fit(X_train, y_train)
y_pred = ada.predict(X_test)
print("AdaBoost 测试准确率：{:.2f}%".format(ada.score(X_test, y_test)*100))
print("AdaBoost 测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))
show_matrix(y_test, y_pred)
f1_ada = f1_score(y_test, y_pred)*100

gb = GradientBoostingClassifier()
gb.fit(X_train, y_train)
y_pred = gb.predict(X_test)
print("梯度提升测试准确率：{:.2f}%".format(gb.score(X_test, y_test)*100))
print("梯度提升测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))
show_matrix(y_test, y_pred)
f1_gb = f1_score(y_test, y_pred)*100

xgb = XGBClassifier()
xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_test)
print("XGB 测试准确率：{:.2f}%".format(xgb.score(X_test, y_test)*100))
print("XGB 测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))
show_matrix(y_test, y_pred)
f1_xgb = f1_score(y_test, y_pred)*100

voting = VotingClassifier(estimators=[('rf', rf),('bdt', bdt),('gb', gb),('ext', ext), ('xgb',xgb),('ada',ada)],
                          voting='soft', n_jobs=10)
voting = voting.fit(X_train, y_train)
y_pred = voting.predict(X_test)
print("Voting 测试准确率：{:.2f}%", voting.score(X_test, y_test)*100)
print("Voting 测试F1分数：{:.2f}%", f1_score(y_test, y_pred)*100)

X_train = np.asarray(X_train).astype(np.float32)
X_test = np.asarray(X_test).astype(np.float32)

ann = Sequential()
ann.add(Dense(units=12, input_dim=11, activation='relu'))
ann.add(Dense(units=24, activation='relu'))
ann.add(Dense(units=48, activation='relu'))
ann.add(Dense(units=1, activation='sigmoid'))
ann.summary()
ann.compile(optimizer = 'Adam', loss = 'binary_crossentropy', metrics = ['acc'])
history = ann.fit(X_train, y_train, epochs=30, batch_size=64, validation_split=0.2)

y_pred = ann.predict(X_test, batch_size=10)
y_pred = np.round(y_pred)
print("神经网络测试F1分数：{:.2f}%".format(f1_score(y_test, y_pred)*100))

methods = ["树的Bagging", "随机森林", "极端随机森林", "AdaBoost", "GBDT", "XGBoost"]
f1 = [f1_bdt, f1_rf, f1_ext, f1_ada, f1_gb, f1_xgb]
colors = ["orange", "red", "purple", "magenta", "green", "blue"]
plt.figure(figsize=(16, 5))
plt.yticks(np.arange(0, 100, 10))
plt.ylabel("F1分数")
plt.xlabel("算法")
sns.barplot(x=methods, y=f1, palette=colors)
plt.show()
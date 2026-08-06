import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv('特征构建示意数据集.csv')
# df

plt.scatter(df.X, df.Y)
plt.xlabel('X值')
plt.ylabel('Y值')

df_x = df['X'].to_frame()
df_y = df['Y']
X_train, X_test, y_train, y_test = train_test_split(df_x, df_y, test_size=0.3, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)

plt.scatter(df.X, df.Y)
plt.plot(X_test, model.predict(X_test), linestyle='--', color='red')
plt.xlabel('X值')
plt.ylabel('Y值')

X2_train = X_train.copy()
X2_test = X_test.copy()
X2_train['X2'] = X2_train['X']**2
X2_train.head()
X2_test['X2'] = X2_test['X']**2

model2 = LinearRegression()
model2.fit(X2_train, y_train)

plt.scatter(df.X, df.Y)
plt.scatter(X_test, model2.predict(X2_test), linestyle='--', color='red')
plt.xlabel('X值')
plt.ylabel('Y值')

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


df_ads = pd.read_csv('易速鲜花微信软文.csv')
df_ads.astype(int)
df_ads.head(10)
df_ads.isna().sum()

df_ads['转发数'].fillna(df_ads['转发数'].mean(),inplace=True)
df_ads = df_ads.dropna()
plt.plot(df_ads['点赞数'],df_ads['流量量'],'r.',label='Training data')
plt.xlabel('点赞数')
plt.ylabel('浏览量')
plt.legend()
plt.show()

data = pd.concat([df_ads['浏览量'],df_ads['热度指数']],axis=1)
fig = sns.boxplot(x='热度指数',y='浏览量',data=data)
fig.axis(ymin=0,ymax=800000)
x=df_ads.drop(['浏览量'],axix=1)
y=df_ads.浏览量
x.head()
y.head()

X_train,X_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=10)
model=LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
df_ads_pred = X_test.copy()
df_ads_pred['流浪量真值'] = y_test
df_ads_pred['浏览量预测值'] = y_pred
df_ads_pred
print('线性回归预测集评分：',model.score(X_test,y_test))
print('线性回归训练集评分：',model.score(X_train,y_train))

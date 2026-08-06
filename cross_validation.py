import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, median_absolute_error
import numpy as np
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

## 导入数据
df_sales = pd.read_csv('易速鲜花订单记录.csv')
df_sales.head()
category_features = ['城市']
df_sales = pd.get_dummies(df_sales, drop_first=True, columns=category_features)
# df_sales
city = pd.get_dummies(df_sales.城市, prefix='城市')
df_sales = pd.concat([df_sales, city], axis=1)
# df_sales

## 整理日期格式
df_sales = pd.read_csv('易速鲜花订单记录.csv')
print('日期范围（格式转化前）：%s ~ %s' %(df_sales['消费日期'].min(), df_sales['消费日期'].max()))
df_sales['消费日期'] = pd.to_datetime(df_sales['消费日期'])
print('日期范围（格式转化后）：%s ~ %s' %(df_sales['消费日期'].min(), df_sales['消费日期'].max()))

df_sales = df_sales.loc[df_sales['消费日期'] < '2021-06-01']
print('日期范围（删除不完整的月份）：%s ~ %s' %(df_sales['消费日期'].min(), df_sales['消费日期'].max()))

## 数据可视化
df_orders_monthly = df_sales.set_index('消费日期')['订单号'].resample('M').nunique()
ax = pd.DataFrame(df_orders_monthly.values).plot(grid=True, figsize=(12,6), legend=False)
ax.set_xlabel('月份')
ax.set_ylabel('订单数')
ax.set_title('月度订单数')
plt.xticks(
    range(len(df_orders_monthly.index)),
    [x.strftime('%m.%Y') for x in df_orders_monthly.index],
    rotation=45)
plt.show()

## 数据清洗
df_sales = df_sales.drop_duplicates()

## 特征工程
df_sales['总价'] = df_sales['数量'] * df_sales['单价']
df_sales.head()

## 构建User用户表
df_sales_3m = df_sales[(df_sales.消费日期 > '2020-06-01') & (df_sales.消费日期 <= '2020-08-30')]
df_sales_3m.reset_index(drop=True)

df_user = pd.DataFrame(df_sales['用户码'].unique())
df_user.columns = ['用户码']
df_user.head()
df_R_value = df_sales_3m.groupby('用户码').消费日期.max().reset_index()
df_R_value.columns = ['用户码', '最近购买日期']
df_R_value['R值'] = (df_R_value['最近购买日期'].max() - df_R_value['最近购买日期']).dt.days
df_user = pd.merge(df_user, df_R_value[['用户码','R值']], on='用户码')
df_F_value = df_sales_3m.groupby('用户码').消费日期.count().reset_index()
df_F_value.columns = ['用户码', 'F值']
df_user = pd.merge(df_user, df_F_value[['用户码', 'F值']], on='用户码')
df_M_value = df_sales_3m.groupby('用户码').总价.sum().reset_index()
df_M_value.columns = ['用户码','M值']
df_user = pd.merge(df_user, df_M_value, on='用户码')
# df_user

### 构建标签
df_user_1y = df_sales.groupby('用户码')['总价'].sum().reset_index()
df_user_1y.columns = ['用户码', '年度LTV']
df_user_1y.head()
df_LTV = pd.merge(df_user, df_user_1y, on='用户码', how='left')
# df_LTV

## 创建特征集和标签集
X = df_LTV.drop(['用户码', '年度LTV'], axis=1)
X.head()
y = df_LTV['年度LTV']
y.head()

## 拆分训练集、验证集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state = 0)

## 选择算法创建模型
model_lr = LinearRegression()
model_rfr = RandomForestRegressor()

## 拆分K折
kf5 = KFold(n_splits=5, shuffle=False)
i = 1
for train_index, test_index in kf5.split(df_LTV):
    X_train = df_LTV.iloc[train_index].drop(['年度LTV'], axis=1)
    X_test = df_LTV.iloc[test_index].drop(['年度LTV'], axis=1)
    y_train = df_LTV.iloc[train_index]['年度LTV']
    y_test = df_LTV.loc[test_index]['年度LTV']
    model_lr.fit(X_train, y_train)
    print(f"第{i}折验证集R2分数：{r2_score(y_test, model_lr.predict(X_test))}")
    i += 1

## 交叉验证
scores = cross_val_score(model_lr, X_train, y_train, cv=5, scoring = 'neg_mean_absolute_error')
for i, score in enumerate(scores):
    print(f"第{i+1}折验证集平均绝对误差：{-score}")

## 网格搜索
rfr_param_grid = {'bootstrap': [True, False],
                  'max_depth': [10, 50, 100, None],
                  'max_features': ['auto', 'sqrt'],
                  'min_samples_leaf': [1, 2, 4],
                  'min_samples_split': [2, 5, 10],
                  'n_estimators': [50, 500, 2000]}


model_rfr_gs = GridSearchCV(model_rfr,param_grid = rfr_param_grid, cv=3, scoring = "r2", n_jobs = 10, verbose = 1)
model_rfr_gs.fit(X_train, y_train)
print("最佳参数组合：", model_rfr_gs.best_params_)
print('训练集上的R平方分数-调参后的随机森林：%0.4f' % r2_score(y_train, model_rfr_gs.predict(X_train)))
print('测试集上的R平方分数-调参后的随机森林：%0.4f' % r2_score(y_test, model_rfr_gs.predict(X_test)))

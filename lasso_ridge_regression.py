## 导入数据
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, median_absolute_error
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler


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
X_train, X_rem, y_train, y_rem = train_test_split(X, y, train_size=0.7, random_state=36)
X_valid, X_test, y_valid, y_test = train_test_split(X_rem, y_rem, test_size=0.5, random_state=36)

### 归一化
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_valid = scaler.transform(X_valid)
X_test = scaler.transform(X_test)

## 选择算法创建模型
model_lr = LinearRegression()
model_lasso = Lasso()
model_ridge = Ridge()
model_dtr = DecisionTreeRegressor()
model_dtr_cut = DecisionTreeRegressor(max_depth=3)

## 训练模型
model_lr.fit(X_train, y_train)
model_lasso.fit(X_train, y_train)
model_ridge.fit(X_train, y_train)
model_dtr.fit(X_train, y_train)
model_dtr_cut.fit(X_train, y_train)
y_valid_preds_dtr = model_dtr.predict(X_valid)
y_valid_preds_dtr_cut = model_dtr_cut.predict(X_valid)

## 评估模型
print('训练集上的R平方分数-线性回归：%0.4f' % r2_score(y_train, model_lr.predict(X_train)))
print('训练集上的R平方分数-Lasso回归：%0.4f' % r2_score(y_train, model_lasso.predict(X_train)))
print('训练集上的R平方分数-Ridge回归：%0.4f' % r2_score(y_train, model_ridge.predict(X_train)))
print('测试集上的R平方分数-线性回归：%0.4f' % r2_score(y_valid, model_lr.predict(X_valid)))
print('测试集上的R平方分数-Lasso回归：%0.4f' %r2_score(y_valid, model_lasso.predict(X_valid)))
print('测试集上的R平方分数-Ridge回归：%0.4f' %r2_score(y_valid, model_ridge.predict(X_valid)))

print('训练集上的R平方分数-决策树：%0.4f' % r2_score(y_train, model_dtr.predict(X_train)))
print('训练集上的R平方分数-深度为2的决策树：%0.4f' % r2_score(y_train, model_dtr_cut.predict(X_train)))
print('测试集上的R平方分数-决策树：%0.4f' % r2_score(y_valid, model_dtr.predict(X_valid)))
print('测试集上的R平方分数-深度为2的决策树：%0.4f' % r2_score(y_valid, model_dtr_cut.predict(X_valid)))

### 绘图比较
fig,ax = plt.subplots()
width = 0.45
# bars1 = [r2_score(y_valid, model_lr.predict(X_valid))]
# bars2 = [r2_score(y_valid, model_lasso.predict(X_valid))]
# bars3 = [r2_score(y_valid, model_ridge.predict(X_valid))]

bars1 = [r2_score(y_train, model_dtr.predict(X_train)),r2_score(y_valid, model_dtr.predict(X_valid))]
bars2 = [r2_score(y_train, model_dtr_cut.predict(X_train)),r2_score(y_valid, model_dtr_cut.predict(X_valid))]

r1 = np.arange(len(bars1))
r2 = [x + width for x in r1]
# r3 = [x + width * 2 for x in r1]

# plt.bar(r1, bars1, width = width, color = 'blue', edgecolor = 'black', capsize=7, label='线性回归')
# plt.bar(r2, bars2, width = width, color = 'cyan', edgecolor = 'black', capsize=7, label='Lasso回归')
# plt.bar(r3, bars3, width = width, color = 'yellow', edgecolor = 'black', capsize=7, label='Ridge回归')
plt.bar(r1, bars1, width = width, color = 'blue', edgecolor = 'black', capsize=7, label='普通决策树')
plt.bar(r2, bars2, width = width, color = 'cyan', edgecolor = 'black', capsize=7, label = '剪枝后的决策树')

# plt.xticks([r + width for r in range(len(bars1))], ['验证集'])
plt.xticks([r + width/2 for r in range(len(bars1))], ['训练集', '验证集'])
plt.ylabel('R2分数')
plt.xlabel('数据集')
plt.legend()

# 数值标签
def addlabels(x, y):
    for i in range(len(x)):
        plt.text(i/50 + x[i], round(y[i], 3) + 0.02, round(y[i], 3), ha='center')

addlabels(r1, bars1)
addlabels(r2, bars2)
# addlabels(r3, bars3)

# 绘图
plt.show()

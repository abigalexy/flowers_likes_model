import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,median_absolute_error
from sklearn.feature_selection import SelectKBest, mutual_info_regression


df_sales = pd.read_csv('易速鲜花订单记录.csv')
df_sales.head()

df_sales = pd.read_csv('易速鲜花订单记录.csv')
print('日期范围（格式转化前）：%s ~ %s' %(df_sales['消费日期'].min(), df_sales['消费日期'].max()))
df_sales['消费日期'] = pd.to_datetime(df_sales['消费日期'])
print('日期范围（格式转化后）：%s ~%s' %(df_sales['消费日期'].min(), df_sales['消费日期'].max()))

df_sales = df_sales.loc[df_sales['消费日期'] < '2021-06-01']
print('日期范围（删除不完整的月份）： %s ~%s' %(df_sales['消费日期'].min(),df_sales['消费日期'].max()))

## 数据可视化
df_orders_monthly = df_sales.set_index('消费日期')['订单号'].resample('M').nunique()
ax = pd.DataFrame(df_orders_monthly.values).plot(grid=True,figsize=(12, 6), legend=False)
ax.set_xlabel('月份')
ax.set_ylabel('订单数')
ax.set_title('月度订单数')
plt.xticks(
    range(len(df_orders_monthly.index)),
    [x.strftime('%m.%Y') for x in df_orders_monthly.index],
    rotation=45)
plt.show()

df_sales = df_sales.drop_duplicates()

## 特征工程
df_sales['总价'] = df_sales['数量'] * df_sales['单价']
df_sales.head()

df_sales_3m = df_sales[(df_sales.消费日期 > '2020-06-01') & (df_sales.消费日期 <= '2020-08-30')]
df_sales_3m.reset_index(drop=True)

df_user = pd.DataFrame(df_sales['用户码'].unique())
df_user.columns = ['用户码']
df_user.head()
df_R_value = df_sales_3m.groupby('用户码').消费日期.max().reset_index()
df_R_value.columns = ['用户码', '最近购买日期']
df_R_value['R值'] = (df_R_value['最近购买日期'].max() - df_R_value['最近购买日期']).dt.days
df_user = pd.merge(df_user, df_R_value[['用户码', 'R值']], on='用户码')
df_F_value = df_sales_3m.groupby('用户码').消费日期.count().reset_index()
df_F_value.columns = ['用户码', 'F值']
df_user = pd.merge(df_user, df_F_value[['用户码', 'F值']], on='用户码')
df_M_value = df_sales_3m.groupby('用户码').总价.sum().reset_index()
df_M_value.columns = ['用户码', 'M值']
df_user = pd.merge(df_user, df_M_value, on='用户码')
# df_user

### 构建标签
df_user_1y = df_sales.groupby('用户码')['总价'].sum().reset_index()
df_user_1y.colums = ['用户码', '年度LTV']
df_user_1y.head()
df_LTV = pd.merge(df_user, df_user_1y, on='用户码', how='left')
# df_LTV

## 创建特征集和标签集
X = df_LTV.drop(['用户码', '年度LTV'], axis = 1)
X.head()
y = df_LTV['年度LTV']
y.head()

### 相关性热力图
sns.heatmap(df_LTV.corr(), cmap="YlGnBu", annot=True)

## 拆分训练集、验证集和测试集
X_train, X_rem, y_train, y_rem = train_test_split(X, y, train_size=0.7, random_state = 36)
X_valid, X_test, y_valid, y_test = train_test_split(X_rem, y_rem, test_size=0.5, random_state = 36)

## 选择算法创建模型
model_lr = LinearRegression()
model_dtr = DecisionTreeRegressor()
model_rfr = RandomForestRegressor()

model_lr.fit(X_train, y_train)
model_dtr.fit(X_train, y_train)
model_rfr.fit(X_train, y_train)

## 评估模型
y_valid_preds_lr = model_lr.predict(X_valid)
y_valid_preds_dtr = model_dtr.predict(X_valid)
y_valid_preds_rfr = model_rfr.predict(X_valid)

X_valid.iloc[2]
print('真值：', y_valid.iloc[2])
print('线性回归预测值：', y_valid_preds_lr[2])
print('决策树预测值：', y_valid_preds_dtr[2])
print('随机森林预测值：', y_valid_preds_rfr[2])

print('验证集上的R平方分数-线性回归：%0.4f' % r2_score(y_valid, model_lr.predict(X_valid)))
print('验证集上的R平方分数-决策树：%0.4f' % r2_score(y_valid, model_dtr.predict(X_valid)))
print('验证集上的R平方分数-随机森林：%0.4f' % r2_score(y_valid, model_rfr.predict(X_valid)))

### 手工抛弃掉一个特征R值
X_train_less_feature = X_train.drop(['R值'], axis = 1)
X_valid_less_feature = X_valid.drop(['R值'], axis = 1)
model_lr_less_feature = LinearRegression()
model_lr_less_feature.fit(X_train_less_feature, y_train)
print('测试集上的R平方分数-线性回归：%0.4f' % r2_score(y_valid, model_lr.predict(X_valid)))
print('测试集上的R平方分数-少R值特征的线性回归：%0.4f' % r2_score(y_valid, model_lr_less_feature.predict(X_valid_less_feature)))

### 用SelectKBest自动选择特征
selector = SelectKBest(mutual_info_regression, k=2)
selector.fit(X, y)
X.columns[selector.get_support()]

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
import matplotlib.pyplot as plt
import lifelines


# pip install lifelines
df_member = pd.read_csv('易速鲜花会员留存.csv')
df_member.head()
df_member.describe()

### 数据清洗
is_numeric_dtype(df_member['总消费'])
df_member['总消费'] = pd.to_numeric(df_member['总消费'], errors='coerce')
df_member['总消费'].fillna(0, inplace=True)
is_numeric_dtype(df_member['平均月消费'])
df_member['总消费'] = pd.to_numeric(df_member['总消费'], errors='coerce')
df_member['总消费'].fillna(0, inplace=True)
is_numeric_dtype(df_member['总消费'])

### 数据可视化
plt.figure(figsize=(10, 8))
plt.subplot(2, 2, 1)
ax = df_member.groupby('性别').count()['用户码'].plot.pie(autopct='%1.0f%%')
plt.subplot(2, 2, 2)
ax = df_member.groupby('会费支付方式').count()['用户码'].plot.pie(autopct='%1.0f%%')
plt.subplot(2, 2, 3)
ax = df_member.groupby('会员卡类型').count()['用户码'].plot.pie(autopct='1.0f%%')
plt.subplot(2, 2, 4)
ax = df_member.groupby('已停付会费').count()['用户码'].plot.pie(autopct='%1.0f%%')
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

## 绘制生存曲线
kmf = lifelines.KaplanMeierFitter()
kmf.fit(df_member['入会月数'], event_observed=df_member['已停付会费'], label='会员预期留存线')
fig, ax = plt.subplots(figsize=(10, 6))
kmf.plot(ax=ax)
ax.set_title('Kaplan-Meier 留存曲线-易速鲜花会员们')
ax.set_xlabel('入会月数')
ax.set_ylabel('留存率（%）')
plt.show()

### 按照不同的类别比较生存曲线
def life_by_cat(feature, t='入会月数', event='已停付会费', df=df_member, ax=None):
    for cat in df[feature].unique():
        idx = df[feature] == cat
        kmf = lifelines.KaplanMeierFitter()
        kmf.fit(df[idx][t], event_observed=df[idx][event], label=cat)
        kmf.plot(ax=ax, label=cat)

fig_pmt, ax_pmt = plt.subplots(figsize=(10, 6))
life_by_cat(feature='会费支付方式', ax=ax_pmt)
ax_pmt.set_title('会费支付方式对留存的影响')
ax_pmt.set_xlabel('入会月数')
ax_pmt.set_ylabel('留存率（%）')
plt.show()

fig_contract, ax_contract = plt.subplots(figsize=(10, 6))
life_by_cat(feature='会员卡类型', ax=ax_contract)
ax_contract.set_title('会员卡类型对留存的影响')
ax_contract.set_xlabel('入会月数')
ax_contract.set_ylabel('留存率（%）')
plt.show()

fig_gender, ax_gender = plt.subplots(figsize=(10, 6))
life_by_cat(feature='性别', ax=ax_gender)
ax_gender.set_title('性别对留存的影响')
ax_gender.set_xlabel('入会月数')
ax_gender.set_ylabel('留存率（%）')
plt.show()


### 数据整理
category_features = ['会员卡类型', '会费支付方式']
df_member = pd.get_dummies(df_member, drop_first=True, columns=category_features)
# df_member

## Cox比例危害模型
### 创建并拟合模型

cph = lifelines.CoxPHFitter()
cph.fit(df_member, duration_col='入会月数', event_col='已停付会费', show_progress=False)

### 绘制会员的生存曲线
cph.predict_survival_function(df_member.loc[3].plot())

### 分析影响留存的因子
fig, ax = plt.subplots(figsize=(12, 7))
ax.set_title('各个特征的留存相关系数')
cph.plot(ax=ax)
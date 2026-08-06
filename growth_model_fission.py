import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import xgboost as xgb


## 数据导入
df_fission = pd.read_csv('易速鲜花增长模型.csv')
print('用户数：', df_fission.count()['用户码'])
df_fission.head()

## 可视化
fig = sns.countplot('裂变类型', data=df_fission)
fig.set_xticklabels(fig.get_xticklabels(), rotation=25)
fig.set_ylabel("数目")
plt.show()

df_plot = df_fission.groupby('裂变类型').是否转化.mean().reset_index()
plt.bar(df_plot['裂变类型'], df_plot['是否转化'])

## 创建哑变量
df_dummies = df_fission.drop(['裂变类型'], axis = 1)
df_dummies = pd.get_dummies(df_dummies, drop_first=True)
df_dummies['裂变类型'] = df_fission['裂变类型']
df_fission = df_dummies.copy()
df_fission.head()

### 构建特征和标签数据集
df_discount = df_fission.query("裂变类型 == 情侣化享 ｜ 裂变类型 == 没有促销")
df_discount.loc[(df_discount.裂变类型 == '情侣花享') & (df_discount.是否转化 == 1), '标签'] = 0
df_discount.loc[(df_discount.裂变类型 == '情侣花享') & (df_discount.是否转化 == 0), '标签'] = 1
df_discount.loc[(df_discount.裂变类型 == '没有促销') & (df_discount.是否转化 == 1), '标签'] = 2
df_discount.loc[(df_discount.裂变类型 == '没有促销') & (df_discount.是否转化 == 1), '标签'] = 3
df_discount.head()

X = df_discount.drop(['标签', '是否转化'], axis = 1)
y = df_discount.标签

### 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 16)
# X
xgb_model = xgb.XGBClassifier()
xgb_model.fit(X_train.drop(['用户码', '裂变类型'], axis = 1), y_train)
uplift_probs = xgb_model.predict_proba(X_test.drop(['用户码', '裂变类型'], axis=1))
# uplift_probs

## 求出增量分数
discount_uplift = X_test.copy()
discount_uplift['P_TR'] = uplift_probs[:, 0]
discount_uplift['P_TN'] = uplift_probs[:, 1]
discount_uplift['P_CR'] = uplift_probs[:, 2]
discount_uplift['P_CN'] = uplift_probs[:, 3]
discount_uplift['增量分数'] = discount_uplift.eval('P_TR + P_CN - (P_TN + P_CR)')
# discount_uplift

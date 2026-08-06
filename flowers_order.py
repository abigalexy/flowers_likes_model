import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


df_sales = pd.read_csv('易速鲜花订单记录.csv')
df_sales.head()

df_sales['消费日期']=pd.to_datetime(df_sales['消费日期'])
df_orders_monthly = df_sales.set_index('消费日期')['订单号'].resample('M').nunique()
ax = pd.DataFrame(df_orders_monthly.values).plot(grid=True,figsize=(12,6),legend=False)
ax.set_xlabel('月份')
ax.set_ylabel('订单数')
ax.set_title('月度订单数')
plt.xticks(
    range(len(df_orders_monthly.index)),
    [x.strftime('%m.%Y') for x in df_orders_monthly.index],
    rotation=45)
plt.show()

df_sales = df_sales.drop_duplicates()
df_sales.isna().sum()
df_sales.describe()

df_sales = df_sales.loc[df_sales['数量'] > 0]
df_sales.describe()

df_sales['总价'] = df_sales['数量'] * df_sales['单价']
df_sales.head()
df_user = pd.DataFrame(df_sales['用户码'].unique())
df_user.columns = ['用户码']
df_user = df_user.sort_values(by='用户码',ascending=True).reset_index(drop=True)
df_user

## 求R值
df_sales['消费日期'] = pd.to_datetime(df_sales['消费日期'])
df_recent_buy = df_sales.groupby('用户码').消费日期.max().reset_index()
df_recent_buy.columns = ['用户码','最近日期']
df_recent_buy['R值'] = (df_recent_buy['最近日期'].max()-df_recent_buy['最近日期']).dt.days
df_user = pd.merge(df_user,df_recent_buy[['用户码','R值']],on='用户码')
df_user.head()

## 求F值
df_frequency = df_sales.groupby('用户码').消费日期.count().reset_index()
df_frequency.columns = ['用户码','F值']
df_user = pd.merge(df_user,df_frequency,on='用户码')
df_user.head()

## 求M值
df_revenue = df_sales.groupby('用户码').总价.sum().reset_index()
df_revenue.columns = ['用户码','M值']
df_user = pd.merge(df_user, df_revenue,on='用户码')
df_user.head()

## 显示R、F、M值的分布情况
df_user['R值'].plot(kind='hist',bins=20,title='新进度分布直方图')
df_user.query('F值 < 800')['F值'].plot(kind='hist',bins=50,title='消费频率分布直方图')
df_user.query('M值 < 20000')['M值'].plot(kind='hist',bins=50,title='消费金额分布直方图')

## 显示手肘图辅助确定K值
def show_elbow(df):
    distance_list = []
    K = range(1,9)
    for k in K:
        kmeans = KMeans(n_clusters=k,max_iter=100)
        kmeans=kmeans.fit(df)
        distance_list.append(kmeans.inertia)
    plt.plot(K,distance_list,'bx-')
    plt.xlabel('k')
    plt.ylabel('距离均方误差')
    plt.title('k值手肘图')

show_elbow(df_user[['R值']])
show_elbow(df_user[['F值']])
show_elbow(df_user[['M值']])

## 创建和训练模型
kmeans_R = KMeans(n_clusters=3)
kmeans_F = KMeans(n_clusters=4)
kmeans_M = KMeans(n_clusters=4)

kmeans_R.fit(df_user[['R值']])
kmeans_F.fit(df_user[['F值']])
kmeans_M.fit(df_user[['M值']])

## 给R值聚类
df_user['R值层级'] = kmeans_R.predict(df_user[['R值']])
df_user.head()
df_user.groupby('R值层级')['R值'].describe()

## 给聚类后的层级排序
def order_cluster(cluster_name, target_name, df, ascending=False):
    new_cluster_name = 'new_' + cluster_name
    df_new = df.groupy(cluster_name)[target_name].mean().reset_index()
    df_new = df_new.sort_values(by=target_name, ascending = ascending).reset_index(drop=True)
    df_new['index'] = df_new.index
    df_new = pd.merge(df, df_new[[cluster_name, 'index']], on = cluster_name)
    df_new = df_new.drop([cluster_name], axis = 1)
    df_new = df_new.rename(columns = {"index": cluster_name})
    return df_new

df_user = order_cluster('R值层级', 'R值', df_user, False)
df_user = df_user.sort_values(by='用户码', ascending = True).reset_index(drop=True)
df_user.head()
df_user.groupby('R值层级')['R值'].describe()

## 继续给F、M值聚类，并排序
df_user['F值层级'] = kmeans_F.predict(df_user[['F值']])
df_user = order_cluster('F值层级', 'F值', df_user, True)
df_user.groupby('F值层级')['F值'].describe()

df_user = df_user.sort_values(by='用户码', ascending=True).reset_index(drop=True)
df_user.head()

df_user['M值层级'] = kmeans_M.predict(df_user[['M值']])
df_user = order_cluster('M值层级', 'M值', df_user, True)
df_user.groupby('M值层级')['M值'].describe()
df_user = df_user.sort_values(by = '用户码', ascending = True).reset_index(drop=True)
df_user.head()

## 为用户整体分组画像
df_user['总分'] = df_user['R值层级'] + df_user['F值层级'] + df_user['M值层级']
df_user.loc[(df_user['总分']<=2) & (df_user['总分']>=0), '总体价值'] = '低价值'
df_user.loc[(df_user['总分']<=4) & (df_user['总分']>=3), '总体价值'] = '中价值'
df_user.loc[(df_user['总分']<=8) & (df_user['总分']>=5), '总体价值'] = '高价值'
# df_user

plt.scatter(df_user.query("总体价值 == '高价值'")['F值'], df_user.query("总体价值 == '高价值'")['M值'],c='g',marker='*')
plt.scatter(df_user.query("总体价值 == '中价值'")['F值'],df_user.query("总体价值 == '中价值'")['M值'],marker=8)
plt.scatter(df_user.query("总体价值 == '低价值'")['F值'],df_user.query("总体价值 == '低价值'")['M值'], c='r')

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_excel(r"C:\Users\seanko\Desktop\新增資料夾\final.xlsx")

features = [
    "1. 每人平均借閱冊數 (冊)",
    "2. 每萬人圖書館數 (所)",
    "3. 每生教育經費 (千元/生)",
    "4. 家戶所得 (千元/戶)",
    "Reading_index"
]

X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X_scaled)

df["cluster"] = labels

print("===== 分群結果 =====")
print(df[["縣市", "cluster"]])

df.to_excel(r"C:\Users\seanko\Desktop\新增資料夾\cluster_result.xlsx", index=False)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_excel(r"C:\Users\seanko\Desktop\新增資料夾\final.xlsx")

target_col = "Reading_index"
feature_cols = [
    "1. 每人平均借閱冊數 (冊)",
    "2. 每萬人圖書館數 (所)",
    "3. 每生教育經費 (千元/生)",
    "4. 家戶所得 (千元/戶)"
]

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("======== 模型訓練結果 ========")
print("回歸係數 (Coefficients):")
for name, coef in zip(feature_cols, model.coef_):
    print(f"{name}: {coef}")
print(f"\n截距 (Intercept): {model.intercept_}")
print(f"R² 分數: {r2}")
print(f"均方誤差 (MSE): {mse}")


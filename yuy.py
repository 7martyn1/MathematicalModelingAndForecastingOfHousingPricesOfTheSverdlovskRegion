import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.stattools import durbin_watson
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ----------------------------- ЗАГРУЗКА ДАННЫХ -----------------------------
raw_data = """
02.09.2025	166285,1
05.08.2025	167709,7
08.07.2025	165844,3
10.06.2025	164573,3
13.05.2025	163771,7
01.04.2025	164370,4
04.03.2025	164137,4
04.02.2025	164411,1
09.01.2025	163520,6
05.12.2024	160866,9
07.11.2024	154165,1
10.10.2024	145095,3
12.09.2024	141132,1
01.08.2024	146294,2
04.07.2024	147088,7
06.06.2024	147050,5
08.05.2024	151756,5
04.04.2024	149176,9
07.03.2024	149023,7
08.02.2024	147012,6
11.01.2024	146325,3
01.12.2023	137428,2
02.11.2023	128081,8
05.10.2023	122321,3
07.09.2023	118465,6
11.08.2023	119957,6
13.07.2023	120366,2
01.06.2023	120327,3
04.05.2023	114190,4
06.04.2023	113467,7
03.03.2023	113364,49
06.02.2023	115994,6
18.01.2023	118773,8
02.12.2022	121612,3
03.11.2022	123375,5
10.10.2022	124070,6
09.09.2022	122529,9
17.08.2022	120070,58
21.07.2022	118946,88
06.06.2022	117018,75
06.05.2022	113448,8
11.04.2022	113840,6
10.03.2022	107132,49
11.02.2022	105035,39
14.01.2022	105789,81
03.12.2021	103801,22
06.11.2021	102554,68
08.10.2021	99673,03
10.09.2021	96642,7
12.08.2021	93976,12
02.07.2021	91280,58
04.06.2021	88829,16
09.05.2021	89019,1
09.04.2021	87991,6
05.03.2021	87970,3
04.03.2021	87963,84
05.02.2021	88434,6
15.01.2021	87532,8
31.12.2020	86486,9
"""

from io import StringIO
df_raw = pd.read_csv(StringIO(raw_data), sep='\t', decimal=',',
                     names=['date', 'price'], parse_dates=['date'],
                     dayfirst=True)
df_raw = df_raw.sort_values('date').reset_index(drop=True)

mask = (df_raw['date'] >= '2021-01-01') & (df_raw['date'] <= '2025-09-30')
df_raw = df_raw.loc[mask].copy()
df_raw['year_month'] = df_raw['date'].dt.to_period('M')
monthly_last = df_raw.groupby('year_month')['price'].last().reset_index()
print(f"Получено {len(monthly_last)} месячных наблюдений")
mean_value_appart = monthly_last['price'].tolist()

# ----------------------------- ФАКТОРЫ  ---------------------------
concrete_prices = [4689.23, 4715.91, 4912.07, 4922.77, 4810.50, 4777.43, 5001.04, 5231.61, 5396.38, 5505.46,
                   5513.84, 5361.59, 5318.22, 5314.42, 5386.39, 5633.23, 5721.26, 5843.80, 5875.22, 5901.98,
                   5961.60, 6124.94, 5998.65, 6033.00, 6347.04, 6278.05, 6286.10, 6407.35, 6447.42, 6387.44,
                   6598.25, 6630.46, 6693.74, 6914.62, 6959.24, 7113.33, 6898.54, 6904.79, 6787.43, 6963.91,
                   7052.77, 7086.05, 7387.60, 7376.87, 7311.67, 7504.24, 7580.98, 7613.74, 7584.79, 7431.26,
                   7531.83, 7387.28, 7431.05, 7466.90, 7891.34, 7585.34, 7805.82]
cr_stone_prices = [1138.99, 1203.00, 1219.12, 1218.27, 1274.16, 1407.34, 1428.85, 1456.88, 1477.13, 1499.92,
                   1492.22, 1563.57, 1639.03, 1923.59, 1906.46, 2086.26, 2227.94, 2227.93, 2259.25, 2045.72,
                   1961.53, 2031.50, 2075.84, 2070.34, 2220.67, 2438.09, 2288.31, 2324.73, 2125.38, 2340.23,
                   2223.45, 2409.25, 2360.54, 2153.55, 2189.53, 2309.17, 2547.06, 2665.67, 2583.56, 2396.42,
                   2318.19, 2725.98, 2691.69, 2580.42, 2558.31, 2923.25, 2632.38, 2799.50, 2578.44, 2620.25,
                   2673.32, 2566.87, 2584.74, 2669.75, 2659.35, 2399.43, 2446.21]
reinf_concr_blocks_prices = [3060.04, 3746.96, 4086.13, 4396.81, 3488.42, 3841.51, 4680.37, 4530.06, 4660.57, 5355.38,
                             5536.83, 5482.42, 5635.24, 5697.31, 6074.42, 6797.38, 6763.94, 6803.21, 6795.96, 8660.99,
                             8601.49, 8603.02, 8877.77, 9238.95, 8515.99, 8689.35, 8590.98, 8537.57, 8826.47, 9153.03,
                             9218.10, 9284.10, 9519.68, 9582.43, 9845.45, 9831.59, 9449.29, 9578.66, 8845.19, 8914.85,
                             9193.57, 9202.38, 8949.17, 6976.44, 9356.92, 9379.60, 9455.95, 7485.74, 8201.03, 8404.82,
                             8977.61, 7614.68, 8499.75, 9029.16, 9493.41, 9141.23, 7751.23]
num_of_mortgage_loans = [26, 37, 42, 46, 37, 53, 28, 33, 37, 39,
                         43, 55, 31, 43, 62, 20, 15, 22, 27, 33,
                         36, 27, 35, 57, 20, 32, 45, 42, 43, 45,
                         51, 76, 93, 73, 77, 86, 26, 28, 42, 43,
                         58, 95, 21, 29, 32, 33, 30, 36, 16, 27,
                         30, 30, 29, 31, 34, 39, 41]
working_days = [15, 19, 22, 22, 19, 21, 22, 22, 22, 21,
                20, 22, 16, 19, 22, 21, 18, 21, 21, 23,
                22, 21, 21, 22, 17, 18, 22, 20, 20, 21,
                21, 23, 21, 22, 21, 21, 17, 20, 20, 21,
                20, 19, 23, 22, 21, 23, 21, 21, 17, 20,
                21, 22, 18, 19, 23, 21, 22]
mortgage_rate = [5.86, 5.86, 5.92, 5.91, 5.83, 5.62, 5.48, 6.23, 6.39, 6.24,
                 6.00, 5.83, 5.88, 5.93, 5.94, 5.54, 5.59, 3.81, 3.74, 3.73,
                 3.59, 3.49, 3.68, 3.55, 3.50, 4.82, 5.21, 5.57, 6.04, 6.06,
                 6.12, 6.06, 5.92, 5.83, 6.14, 6.12, 6.12, 6.10, 6.34, 6.28,
                 6.22, 6.16, 6.24, 6.17, 6.35, 6.25, 6.16, 6.06, 6.15, 6.13,
                 6.00, 6.01, 5.98, 6.04, 6.05, 6.00, 6.08]
key_rate = [4.25, 4.25, 4.50, 5.00, 5.00, 5.50, 6.50, 6.50, 6.75, 7.50,
            7.50, 8.50, 8.50, 20.00, 20.00, 17.00, 11.00, 9.50, 8.00, 8.00,
            7.50, 7.50, 7.50, 7.50, 7.50, 7.50, 7.50, 7.50, 7.50, 7.50,
            8.50, 12.00, 13.00, 15.00, 15.00, 16.00, 16.00, 16.00, 16.00, 16.00,
            16.00, 16.00, 16.00, 18.00, 18.00, 19.00, 21.00, 21.00, 21.00, 21.00,
            21.00, 21.00, 21.00, 20.00, 18.00, 18.00, 17.00]
inflation = [5.20, 5.70, 5.80, 5.50, 6.00, 6.50, 6.50, 6.68, 7.40, 8.13,
             8.40, 8.39, 8.73, 9.15, 16.69, 17.83, 17.10, 15.90, 15.10, 14.30,
             13.68, 12.63, 11.98, 11.94, 11.77, 10.99, 3.51, 2.31, 2.51, 3.25,
             4.30, 5.15, 6.00, 6.69, 7.48, 7.42, 7.44, 7.69, 7.72, 7.84,
             8.30, 8.59, 9.13, 9.05, 8.63, 8.54, 8.88, 9.52, 9.92, 10.06,
             10.34, 10.23, 9.88, 9.40, 8.79, 8.14, 7.98]
unemployment_index = [5.80, 5.70, 5.40, 5.20, 4.90, 4.80, 4.00, 4.40, 4.30, 4.30,
                      4.30, 4.30, 4.40, 4.10, 4.10, 4.00, 3.90, 3.90, 3.90, 3.80,
                      3.90, 3.90, 3.70, 3.70, 3.60, 3.50, 3.50, 3.30, 3.20, 3.10,
                      3.00, 3.00, 3.00, 2.90, 2.90, 3.00, 2.90, 2.80, 2.70, 2.60,
                      2.60, 2.40, 2.40, 2.40, 2.40, 2.30, 2.30, 2.30, 2.40, 2.40,
                      2.30, 2.30, 2.20, 2.20, 2.20, 2.10, 2.20]
salary_level = [42947.00, 43413.00, 45513.00, 48000.00, 47890.00, 50999.00, 47280.00, 45779.00, 47976.00, 47862.00,
                49692.00, 62812.00, 49323.00, 48098.00, 54382.00, 52791.00, 53726.00, 57345.00, 53706.00, 52473.00,
                54517.00, 55620.00, 56705.00, 73725.00, 56305.00, 56538.00, 60719.00, 61464.00, 62663.00, 66947.00,
                62718.00, 61957.00, 63172.00, 65910.00, 66441.00, 88578.00, 67244.00, 70245.00, 73443.00, 74966.00,
                76167.00, 80217.00, 75553.00, 77870.00, 77878.00, 80369.00, 80338.00, 104639.00, 80713.00, 81782.00,
                85190.00, 87818.00, 89796.00, 93921.00, 87143.00, 85542.00, 87071.00]

df = pd.DataFrame({
    'сред цена жилья': mean_value_appart,
    'бетон': concrete_prices,
    'щебень': cr_stone_prices,
    'железобетонные блоки': reinf_concr_blocks_prices,
    'колво ипотечных кредитов': num_of_mortgage_loans,
    'рабочие дни': working_days,
    'ипотечная ставка': mortgage_rate,
    'ключевая ставка': key_rate,
    'инфляция': inflation,
    'индекс безработицы': unemployment_index,
    'уровень зарплат': salary_level
})

# ----------------------------- РАЗДЕЛЕНИЕ НА ОБУЧЕНИЕ И ТЕСТ -----------------
target = 'сред цена жилья'
features = ['бетон', 'щебень', 'железобетонные блоки', 'колво ипотечных кредитов',
            'рабочие дни', 'ипотечная ставка', 'ключевая ставка', 'инфляция',
            'индекс безработицы', 'уровень зарплат']

train_df = df.iloc[:-3].copy()   # первые 54 наблюдения
test_df = df.iloc[-3:].copy()    # последние 3
print(f"Обучающая выборка: {len(train_df)} наблюдений")
print(f"Тестовая выборка: {len(test_df)} наблюдения")

y_train = train_df[target]
y_test_true = test_df[target].values

# ----------------------------- КОРРЕЛЯЦИОННЫЙ АНАЛИЗ -----------------------
plt.figure(figsize=(12, 10))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Матрица корреляций')
plt.tight_layout()
plt.show()

# ----------------------------- ГРАФИК ЦЕЛЕВОГО РЯДА -----------------------
plt.figure(figsize=(14, 5))
plt.plot(df[target].values, 'o-', color='blue', linewidth=2)
plt.title('Динамика средней цены квадратного метра жилья на первичном рынке Свердловской области, руб./м²')
plt.xlabel('Месяцы (0 = январь 2021)')
plt.ylabel('Цена, руб./м²')
plt.grid(True)
plt.show()

# ----------------------------- ОТБОР ФАКТОРОВ -------------------
print("\n--- ПОШАГОВОЕ ИСКЛЮЧЕНИЕ ---")
def backward_elimination(X, y, alpha=0.05):
    X = sm.add_constant(X)
    while True:
        model = sm.OLS(y, X).fit()
        pvals = model.pvalues.drop('const')
        max_p = pvals.max()
        if max_p > alpha:
            rem = pvals.idxmax()
            print(f"Удаляем '{rem}' (p-value = {max_p:.4f})")
            X = X.drop(columns=[rem])
        else:
            break
    return model, X.columns

X_init = train_df[features]
_, selected_vars = backward_elimination(X_init, y_train, alpha=0.05)
selected_features = list(selected_vars)[1:]   # убираем 'const'
print(f"Отобранные факторы: {selected_features}")

print("\n" + "="*60)
print(" модели без лагов зависимой переменной")
print("="*60)

# --- модель на отобранных факторах ---
X_static_factors = sm.add_constant(train_df[selected_features])
model_static_factors = sm.OLS(y_train, X_static_factors).fit()
print("\nОбычная модель на отобранных факторах:")
print(model_static_factors.summary())
dw_static_factors = durbin_watson(model_static_factors.resid)
print(f"DW (обычная, факторы) = {dw_static_factors:.4f}")

X_test_static_factors = sm.add_constant(test_df[selected_features])
pred_static_factors = model_static_factors.predict(X_test_static_factors).values
mape_static_factors = np.mean(np.abs((y_test_true - pred_static_factors) / y_test_true)) * 100
print(f"MAPE на тесте (обычная, факторы) = {mape_static_factors:.2f}%")

print("\n--- МЕТОД ГЛАВНЫХ КОМПОНЕНТ ---")
scaler = StandardScaler()
scaler.fit(train_df[features])
X_scaled_train = scaler.transform(train_df[features])

pca_full = PCA()
pca_full.fit(X_scaled_train)
expl_var = pca_full.explained_variance_ratio_
cum_var = np.cumsum(expl_var)

print("Доли объяснённой дисперсии по компонентам:")
for i, (ev, cv) in enumerate(zip(expl_var, cum_var), 1):
    print(f"  PC{i}: {ev:.4f} (накопленная {cv:.4f})")

n_comp = np.argmax(cum_var >= 0.95) + 1
print(f"\nКоличество главных компонент, объясняющих 95% дисперсии: {n_comp}")

pca = PCA(n_components=n_comp)
F_train = pca.fit_transform(X_scaled_train)
F_train_df = pd.DataFrame(F_train, columns=[f'PC{i+1}' for i in range(n_comp)])

# Таблица нагрузок
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(n_comp)],
    index=features
)
print("\nМатрица нагрузок:")
print(loadings.round(4))

# Визуализация нагрузок
plt.figure(figsize=(10, 6))
sns.heatmap(loadings, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Матрица нагрузок главных компонент')
plt.tight_layout()
plt.show()

# Отбор значимых компонент методом backward elimination
print("\n--- Отбор значимых главных компонент методом пошагового исключения ---")
_, selected_pc = backward_elimination(F_train_df, y_train, alpha=0.05)
selected_pc = list(selected_pc)[1:]   # убираем 'const'
print(f"\nИтоговый список отобранных главных компонент: {selected_pc}")

# Дополнительно: покажем p-value для каждой компоненты в финальной модели
X_pc_final = sm.add_constant(F_train_df[selected_pc])
model_pc_final = sm.OLS(y_train, X_pc_final).fit()
print("\nЗначимость отобранных компонент (p-values):")
for var, pval in zip(selected_pc, model_pc_final.pvalues[selected_pc]):
    print(f"  {var}: p-value = {pval:.4f}")

# Обычная модель на главных компонентах (для сравнения)
X_pc_static = sm.add_constant(F_train_df[selected_pc])
model_pc_static = sm.OLS(y_train, X_pc_static).fit()
print("\nОбычная модель на главных компонентах:")
print(model_pc_static.summary())
dw_pc_static = durbin_watson(model_pc_static.resid)
print(f"DW (обычная МГК) = {dw_pc_static:.4f}")

# Прогноз обычной МГК на тест
X_scaled_test = scaler.transform(test_df[features])
F_test = pca.transform(X_scaled_test)
F_test_df = pd.DataFrame(F_test, columns=[f'PC{i+1}' for i in range(n_comp)])
X_test_pc_static = sm.add_constant(F_test_df[selected_pc])
pred_pc_static = model_pc_static.predict(X_test_pc_static).values
mape_pc_static = np.mean(np.abs((y_test_true - pred_pc_static) / y_test_true)) * 100
print(f"MAPE на тесте (обычная МНК) = {mape_pc_static:.2f}%")

print("\n" + "="*60)
print("модели с двумя лагами зависимой переменной AR(2)")
print("="*60)
print("\n--- МОДЕЛЬ AR(2) НА ОТОБРАННЫХ ФАКТОРАХ ---")
train_ar = train_df[selected_features].copy()
train_ar[target] = y_train
train_ar['price_lag1'] = train_ar[target].shift(1)
train_ar['price_lag2'] = train_ar[target].shift(2)
train_ar = train_ar.dropna().reset_index(drop=True)
y_ar = train_ar[target]
X_ar = sm.add_constant(train_ar[selected_features + ['price_lag1', 'price_lag2']])
model_ar2 = sm.OLS(y_ar, X_ar).fit()
print(model_ar2.summary())
dw_ar2 = durbin_watson(model_ar2.resid)
print(f"DW (AR(2) на факторах) = {dw_ar2:.4f}")

last1 = train_df[target].iloc[-1]
last2 = train_df[target].iloc[-2]
X_test_ar = test_df[selected_features].copy()
X_test_ar = sm.add_constant(X_test_ar)
X_test_ar['price_lag1'] = np.nan
X_test_ar['price_lag2'] = np.nan
pred_ar = []
p1, p2 = last1, last2
for i in range(len(test_df)):
    X_test_ar.loc[X_test_ar.index[i], 'price_lag1'] = p1
    X_test_ar.loc[X_test_ar.index[i], 'price_lag2'] = p2
    pred = model_ar2.predict(X_test_ar.iloc[[i]]).values[0]
    pred_ar.append(pred)
    p2, p1 = p1, pred
pred_ar = np.array(pred_ar)

print("\n--- МОДЕЛЬ НА ГЛАВНЫХ КОМПОНЕНТАХ С ДВУМЯ ЛАГАМИ ---")
F_test_sel = F_test_df[selected_pc].copy()
F_test_sel_const = sm.add_constant(F_test_sel)
F_test_sel_const['price_lag1'] = np.nan
F_test_sel_const['price_lag2'] = np.nan

train_pc = F_train_df[selected_pc].copy()
train_pc[target] = y_train.values
train_pc['price_lag1'] = train_pc[target].shift(1)
train_pc['price_lag2'] = train_pc[target].shift(2)
train_pc = train_pc.dropna().reset_index(drop=True)

y_pc_dyn = train_pc[target]
X_pc_dyn = sm.add_constant(train_pc[selected_pc + ['price_lag1', 'price_lag2']])
model_pc_dyn = sm.OLS(y_pc_dyn, X_pc_dyn).fit()
print(model_pc_dyn.summary())
dw_pc_dyn = durbin_watson(model_pc_dyn.resid)
print(f"DW (МГК с AR(2)) = {dw_pc_dyn:.4f}")

last_price1 = y_train.iloc[-1]
last_price2 = y_train.iloc[-2]
pred_pc_dyn = []
p1, p2 = last_price1, last_price2
for i in range(len(test_df)):
    row = F_test_sel_const.iloc[i:i+1].copy()
    row['price_lag1'] = p1
    row['price_lag2'] = p2
    pred = model_pc_dyn.predict(row).values[0]
    pred_pc_dyn.append(pred)
    p2, p1 = p1, pred
pred_pc_dyn = np.array(pred_pc_dyn)

# ----------------------------- ВОССТАНОВЛЕНИЕ УРАВНЕНИЯ МГК В ИСХОДНЫХ ФАКТОРАХ -----------------------------
def reconstruct_equation_from_pca(pca_model, scaler, regression_coefs, selected_components, features_names, intercept):

    comp_indices = [int(name[2:]) - 1 for name in selected_components] 
    
    loadings_selected = pca_model.components_[comp_indices, :].T  # (p, m)
    
    beta_std = loadings_selected @ regression_coefs  # (p,)
    
    means = scaler.mean_
    stds = scaler.scale_
    
    coef_orig = beta_std / stds
    intercept_orig = intercept - np.sum(beta_std * means / stds)
    return dict(zip(features_names, coef_orig)), intercept_orig


comp_coefs = model_pc_dyn.params[selected_pc].values

coefs_orig, const_orig = reconstruct_equation_from_pca(
    pca, scaler, comp_coefs, selected_pc, features,
    intercept=model_pc_dyn.params['const']
)

print("\n=== РАЗВЁРНУТОЕ УРАВНЕНИЕ МОДЕЛИ AR(2) МГК В ИСХОДНЫХ ФАКТОРАХ ===")
# Печать уравнения с лагами
print(f"Price = {const_orig:.4f}")
for feat, coef in coefs_orig.items():
    print(f"        + {coef:.6f} * {feat}")
print(f"        + {model_pc_dyn.params['price_lag1']:.6f} * price_lag1")
print(f"        + {model_pc_dyn.params['price_lag2']:.6f} * price_lag2")

def print_metrics(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f"{name:<35} RMSE = {rmse:8.2f}  MAE = {mae:8.2f}  MAPE = {mape:5.2f}%")
    return rmse, mae, mape

print("\n=== СРАВНЕНИЕ ПРОГНОЗНЫХ МОДЕЛЕЙ (тестовая выборка) ===")
print_metrics("Обычная (факторы)", y_test_true, pred_static_factors)
print_metrics("Обычная МГК", y_test_true, pred_pc_static)
print_metrics("AR(2) на факторах", y_test_true, pred_ar)
print_metrics("МГК (AR(2))", y_test_true, pred_pc_dyn)

print("\nПрогноз AR(2) на факторах:")
for i, (true, pred) in enumerate(zip(y_test_true, pred_ar)):
    print(f"  Месяц {i+1}: факт {true:8.2f}, прогноз {pred:8.2f}, ошибка {pred-true:8.2f} ({(pred-true)/true*100:+.2f}%)")
print("\nПрогноз МГК (AR(2)):")
for i, (true, pred) in enumerate(zip(y_test_true, pred_pc_dyn)):
    print(f"  Месяц {i+1}: факт {true:8.2f}, прогноз {pred:8.2f}, ошибка {pred-true:8.2f} ({(pred-true)/true*100:+.2f}%)")
full_pred_ar2 = np.full(len(df), np.nan)
full_pred_ar2[2:54] = model_ar2.fittedvalues.values  # 52 значения
full_pred_ar2[54:57] = pred_ar

full_pred_pc_dyn = np.full(len(df), np.nan)
full_pred_pc_dyn[2:54] = model_pc_dyn.fittedvalues.values
full_pred_pc_dyn[54:57] = pred_pc_dyn

# -----------------------------  AR(2) на факторах (весь период) -----------------------------
plt.figure(figsize=(14, 6))
plt.plot(range(len(df)), df[target].values, 'o-', label='Фактические значения', linewidth=2, color='blue', markersize=3)
plt.plot(range(len(df)), full_pred_ar2, 's--', label='AR(2) на факторах', linewidth=1.5, color='red', markersize=3)
plt.axvline(x=53.5, color='gray', linestyle=':', label='Граница обучение / тест')
plt.xlabel('Месяцы (0 = январь 2021)', fontsize=12)
plt.ylabel('Цена, руб./м²', fontsize=12)
plt.title('Сравнение фактических данных и модели AR(2) на отобранных факторах', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------МГК (AR(2)) (весь период) -----------------------------
plt.figure(figsize=(14, 6))
plt.plot(range(len(df)), df[target].values, 'o-', label='Фактические значения', linewidth=2, color='blue', markersize=3)
plt.plot(range(len(df)), full_pred_pc_dyn, '^--', label='Динамическая МГК (AR(2))', linewidth=1.5, color='green', markersize=3)
plt.axvline(x=53.5, color='gray', linestyle=':', label='Граница обучение / тест')
plt.xlabel('Месяцы (0 = январь 2021)', fontsize=12)
plt.ylabel('Цена, руб./м²', fontsize=12)
plt.title('Сравнение фактических данных и модели МГК с двумя лагами', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.show()
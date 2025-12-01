import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.model_selection import train_test_split
from sympy.polys.rootisolation import dup_root_upper_bound
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import ShuffleSplit
from sklearn.linear_model import LinearRegression
import pickle
import json

matplotlib.rcParams["figure.figsize"] = (20, 10)
pd.options.mode.chained_assignment = None

df1 = pd.read_csv("../csv_files/bengaluru_house_prices.csv")

df2 = df1.drop(["area_type", "society", "balcony", "availability"], axis="columns")

print(df2.isnull().sum())

df3 = df2.dropna()
df3["bhk"] = df3["size"].apply(lambda x: int(x.split(" ")[0]))


def is_float(x):
    try:
        float(x)
    except:
        return False
    return True


def convert_sqft_to_num(x):
    tokens = x.split("-")
    if len(tokens) == 2:
        return (float(tokens[0]) + float(tokens[1])) / 2
    try:
        return float(x)
    except:
        return None

def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby("location"):
        m = np.mean(subdf.price_per_sqft)
        stdn = np.std(subdf.price_per_sqft)
        reduced_df = subdf[(subdf.price_per_sqft > (m - stdn)) & (subdf.price_per_sqft <= (m + stdn))]
        df_out = pd.concat([df_out, reduced_df], ignore_index=True)
    return df_out

def plot_scatter_chart(df, location):
    bhk2 = df[(df.location == location) & (df.bhk == 2)]
    bhk3 = df[(df.location == location) & (df.bhk == 3)]

    matplotlib.rcParams['figure.figsize'] = (15, 10)

    plt.scatter(
        bhk2.total_sqft,
        bhk2.price_per_sqft,
        color='blue',
        label='2 BHK',
        s=50
    )

    plt.scatter(
        bhk3.total_sqft,
        bhk3.price_per_sqft,
        marker='+',
        color='green',
        label='3 BHK',
        s=50
    )

    plt.xlabel("Total Square Feet Area")
    plt.ylabel("Price Per Square Feet")
    plt.title(location)
    plt.legend()
    plt.show()


def remove_bhk_outliers(df):
    exclude_indices = np.array([])
    for location, location_df in df.groupby('location'):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby('bhk'):
            bhk_stats[bhk] = {
                'mean': np.mean(bhk_df.price_per_sqft),
                'std': np.std(bhk_df.price_per_sqft),
                'count': bhk_df.shape[0]
            }
        for bhk, bhk_df in location_df.groupby('bhk'):
            stats = bhk_stats.get(bhk-1)
            if stats and stats['count']>5:
                exclude_indices = np.append(exclude_indices, bhk_df[bhk_df.price_per_sqft<(stats['mean'])].index.values)
    return df.drop(exclude_indices,axis='index')

df4 = df3.copy()

df4["total_sqft"] = df4["total_sqft"].apply(convert_sqft_to_num)

df5 = df4.copy()

df5["price_per_sqft"] = df5["price"] * 10000 / df5["total_sqft"]

df5.location = df5.location.apply(lambda x: x.strip())

locatins_stats = df5.groupby("location")["location"].agg("count").sort_values(ascending=False)
locatins_stats_less_than_10 = locatins_stats[locatins_stats <= 10]

df5.location = df5.location.apply(lambda x: "other" if x in locatins_stats_less_than_10 else x)

df6 = df5[~(df5.total_sqft / df5.bhk < 200)]

df7 = remove_pps_outliers(df6)

plot_scatter_chart(df7, "Rajaji Nagar")

df8 = remove_bhk_outliers(df7)

df9 = df8[df8.bath < df8.bhk + 2]

df10 = df9.drop(['size','price_per_sqft'],axis='columns')

dummies = pd.get_dummies(df10.location)

df11 =  pd.concat([df10, dummies.drop("other", axis="columns")], axis="columns")

df12 = df11.drop("location", axis="columns")

X = df12.drop("price", axis="columns")

y = df12["price"]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2)




def find_best_model_using_gridsearchcv(X,y):
    algos = {
        'linear_regression' : {
            'model': LinearRegression(),
            'params': {
                'normalize': [True, False]
            }
        },
        'lasso': {
            'model': Lasso(),
            'params': {
                'alpha': [1,2],
                'selection': ['random', 'cyclic']
            }
        },
        'decision_tree': {
            'model': DecisionTreeRegressor(),
            'params': {
                'criterion' : ['mse','friedman_mse'],
                'splitter': ['best','random']
            }
        }
    }
    scores = []
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
    for algo_name, config in algos.items():
        gs =  GridSearchCV(config['model'], config['params'], cv=cv, return_train_score=False)
        gs.fit(X,y)
        scores.append({
            'model': algo_name,
            'best_score': gs.best_score_,
            'best_params': gs.best_params_
        })

    return pd.DataFrame(scores,columns=['model','best_score','best_params'])

lcf = LinearRegression()

lcf.fit(X, y)

def predict_price(location,sqft,bath,bhk):
    loc_index = np.where(X.columns==location)[0][0]

    x = np.zeros(len(X.columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1

    return lcf.predict([x])[0]

with open("banglore_home_prices_model.pickle", "wb") as f:
    pickle.dump(lcf, f)

columns = {
    "data_columns": [col.lower() for col in X.columns]
}

with open("columns.json", "w") as f:
    f.write(json.dumps(columns))
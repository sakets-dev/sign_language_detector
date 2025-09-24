import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import joblib


data = pd.read_csv('sign_language_data.csv', header=None)


X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values


model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)


joblib.dump(model, 'sign_language_model.joblib')
print("✅ Model trained and saved.")

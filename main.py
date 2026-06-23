import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data.csv")

X = df[["bedrooms", "bathrooms", "sqft_living"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Predicted Price:", prediction)
print("Actual Price:", y_test.values)

from sklearn.metrics import r2_score

score = r2_score(y_test, prediction)

print("R2 Score:", score)
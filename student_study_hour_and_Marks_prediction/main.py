import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data=pd.read_csv("student_study_hours_dataset.csv")
print(data.head())
x=data[["study_hours"]]
y=data[["marks_obtained"]]
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model=LinearRegression()
model.fit(X_train, y_train)

predictions=model.predict(X_test)
print(predictions)


new_hours = [[6.5]]

predicted_score = model.predict(new_hours)

print("Predicted Score:", predicted_score[0])


plt.scatter(x, y)

plt.plot(x, model.predict(x))

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")

plt.show()
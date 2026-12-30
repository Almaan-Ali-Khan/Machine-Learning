import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

from sklearn.linear_model import LogisticRegression
lr = LogisticRegression()
from sklearn.metrics import accuracy_score 
from mlxtend.plotting import plot_decision_regions
import pickle 


df = pd.read_csv('Toy_Project/placement.csv')

df = df.iloc[:,1:]     #cleans data (remove the useless column)

plt.scatter(df['cgpa'], df['iq'],c = df['placement']) 

x = df.iloc[:,0:2] #input data
y = df.iloc[:, -1]  #output data

x_train, x_test, y_train, y_test = train_test_split(x,y, train_size = 0.1) 

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

lr.fit(x_train, y_train)

y_pred = lr.predict (x_test)

print (accuracy_score(y_pred, y_test))
plot_decision_regions(x_train, y_train.values, clf=lr, legend=2)
plt.show()


# At the bottom of main.py
with open('Toy_Project/web.pkl', 'wb') as file:
    pickle.dump(lr, file)

# In main.py
bundle = {
    'model': lr,
    'scaler': scaler
}

with open('Toy_Project/web.pkl', 'wb') as file:
    pickle.dump(bundle, file)

bundle = {
    'model': lr,
    'scaler': scaler
}

with open('Toy_Project/web.pkl', 'wb') as file:
    pickle.dump(bundle, file)

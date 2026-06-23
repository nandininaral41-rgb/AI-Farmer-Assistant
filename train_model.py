import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib


data=pd.read_csv("dataset/crops.csv")


X=data.drop("Crop",axis=1)
y=data["Crop"]


model=DecisionTreeClassifier()

model.fit(X,y)


joblib.dump(model,"model/crop_model.pkl")


print("Model trained")
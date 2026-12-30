import pandas as pd
import joblib
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix
data=pd.read_csv("dataset.csv")

x=data['text']
y=data['sentiment']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

vectorizer=TfidfVectorizer(ngram_range=(1,2))
x_train_vector=vectorizer.fit_transform(x_train)
x_test_vector=vectorizer.transform(x_test)
param_grid={
    "C":[0.01,0.1,1,10,100],"class_weight":[None,"balanced"]
}
grid=GridSearchCV(LogisticRegression(max_iter=1000),param_grid,cv=5,scoring="f1_weighted",n_jobs=-1)
grid.fit(x_train_vector,y_train)

model=grid.best_estimator_
print("Best Parameters:", grid.best_params_)
print("Best CV F1 Score:", grid.best_score_)

predictions=model.predict(x_test_vector)
cm=confusion_matrix(y_test,predictions,labels=model.classes_)

print(accuracy_score(y_test,predictions))
print("classes:",model.classes_)
print(cm)
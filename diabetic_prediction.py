# Import need Libarys

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

# Read the Dataset

data = pd.read_csv("diabetes.csv")

# print the first five rows in data
print(data.head())

# check the missing value
print(data.isnull().sum())

# check dibetac pesent and non dibetic pesent

print(data["Outcome"].value_counts())

# 0 --> non diabetic
# 1 --> diabetic

# check the mean value
print(data.groupby("Outcome").mean())

# split x and y

x = data.drop(columns = "Outcome", axis = 1)
y = data["Outcome"]

# print x data
print(x)

# print y data
print(y)

# split test and train data

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state=2)

# print x , x_train, x_test
# 80 persontage Data train, 20 persontage data test
print(x.shape, x_train.shape, x_test.shape)

# standard the data

scaler = StandardScaler()

scaler.fit(x_train)
scaled_data = scaler.transform(x_train)
print(scaled_data)

# fit the model
classification = svm.SVC(kernel = "linear")
classification_fit= classification.fit(scaled_data, y_train)
classification_predict = classification.predict(x_train)
train_accuracy_score = accuracy_score(classification_predict, y_train)

# check the accuracy score train model
print(accuracy_score)

"""70 persontage above good score"""

# test data check accuracy score

scaler_test_data = scaler.transform(x_test)
classification_prediction_test = classification.predict(scaler_test_data)
test_accuracy_score = accuracy_score(classification_prediction_test ,y_test)

print(test_accuracy_score)

# the model is better perfomed

# create input model

input = (0,137,40,35,168,43.1,2.288,33)
convert_to_array = np.asarray(input)
input_reshape = convert_to_array.reshape(1, -1)

std_data = scaler.transform(input_reshape)

predict_input_data = classification.predict(std_data)
print(predict_input_data)

# create output text undestand human

if predict_input_data[0] == 0:
  print("The Pesant is not diabetic")
else:
  print("The pesant is diabetic")

"""comes output is [1] 1 is a diabetic"""

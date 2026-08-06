import pickle
import numpy as np
import cv2
import os

#model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D , MaxPooling2D, Dense, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

#data read
with open("array/train_images.p","rb") as f:
    x = pickle.load(f)#input
with open("array/train_labels.p","rb") as f:
    y = pickle.load(f) #output
print("Dataset Loaded......")
print("x shape",x.shape)
print("y shape",y.shape)

y = y-1

#train test split
x_train,x_test,y_train,y_test = train_test_split(x,y, test_size=0.2)

#to_categorical
num_classes = len(np.unique(y))

y_train = to_categorical(y_train,num_classes)
y_test = to_categorical(y_test,num_classes)

#cnn model
model = Sequential()
#conn or input
model.add(Conv2D(16,(3,3),activation='relu',input_shape=(48,48,1)))
model.add(MaxPooling2D(2,2))
#dropout
model.add(Conv2D(32,(3,3),activation='relu'))
model.add(MaxPooling2D(2,2))
#dropout
model.add(Conv2D(48,(3,3),activation='relu'))
model.add(MaxPooling2D(2,2))
#dropout
#flatten
model.add(Flatten())
#fully
#hidden
model.add(Dense(128,activation='relu'))
#out
model.add(Dense(num_classes,activation='softmax'))
#compile
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',metrics=['accuracy'])

#fit
model.fit(x_train,y_train,validation_data=(x_test,y_test),epochs=8)

model.save("face.h5")
print("model saveeeee")

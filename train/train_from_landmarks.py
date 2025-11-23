import numpy as np, os, glob
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
import argparse
import json

def load_landmarks(folder="data/landmarks"):
    X_list=[]; y_list=[]
    for f in Path(folder).glob("*.npz"):
        label = f.stem.split("__")[0]
        d = np.load(f)
        arr = d['X']  # shape (N,63)
        X_list.append(arr)
        y_list += [label]*arr.shape[0]
    if not X_list:
        raise RuntimeError("Nenhum arquivo .npz encontrado")
    X = np.vstack(X_list)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y_list)
    return X, y, le

def build_model(input_dim, num_classes):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__=="__main__":
    X,y,le = load_landmarks()
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    model = build_model(X.shape[1], len(le.classes_))
    print("Classes:", le.classes_)
    model.fit(X_train, y_train, epochs=30, batch_size=64, validation_split=0.1)
    loss,acc = model.evaluate(X_test,y_test)
    print("Test acc:", acc)
    Path("models").mkdir(exist_ok=True)
    model.save("models/classifier.h5")

    import pickle
    with open("models/label_encoder.pkl","wb") as f:
        pickle.dump(le, f)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open("models/classifier.tflite","wb") as f:
        f.write(tflite_model)
    print("Modelos salvos em models/")

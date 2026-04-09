import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


DATA_PATH = "../data/raw/housing.csv"
KMEANS_MODEL_PATH = "../models/kmeans_housing.pkl"
SUPERVISED_MODEL_PATH = "../models/supervised_housing.pkl"
SCALER_PATH = "../models/scaler_housing.pkl"

SELECTED_FEATURES = ["Latitude", "Longitude", "MedInc"]
NUMBER_OF_CLUSTERS = 6


def loadAndPrepareData(dataPath):
    fullDataframe = pd.read_csv(dataPath)
    return fullDataframe[SELECTED_FEATURES].copy()


def trainKmeansModel(trainScaled):
    kmeansModel = KMeans(
        n_clusters=NUMBER_OF_CLUSTERS,
        random_state=42,
        n_init=10
    )
    kmeansModel.fit(trainScaled)
    return kmeansModel


def trainSupervisedModel(trainScaled, trainLabels):
    supervisedModel = RandomForestClassifier(n_estimators=100, random_state=42)
    supervisedModel.fit(trainScaled, trainLabels)
    return supervisedModel


if __name__ == "__main__":
    dataframe = loadAndPrepareData(DATA_PATH)

    trainDataframe, testDataframe = train_test_split(
        dataframe, test_size=0.2, random_state=42
    )

    featureScaler = StandardScaler()
    trainScaled = featureScaler.fit_transform(trainDataframe)
    testScaled = featureScaler.transform(testDataframe)

    kmeansModel = trainKmeansModel(trainScaled)
    trainLabels = kmeansModel.labels_
    testLabels = kmeansModel.predict(testScaled)

    supervisedModel = trainSupervisedModel(trainScaled, trainLabels)
    supervisedPredictions = supervisedModel.predict(testScaled)
    testAccuracy = accuracy_score(testLabels, supervisedPredictions)

    print(f"Supervised model accuracy: {testAccuracy:.4f}")
    print(classification_report(testLabels, supervisedPredictions))

    joblib.dump(kmeansModel, KMEANS_MODEL_PATH)
    joblib.dump(supervisedModel, SUPERVISED_MODEL_PATH)
    joblib.dump(featureScaler, SCALER_PATH)
    print(f"Models saved to ../models/")

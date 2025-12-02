from sklearn.ensemble import IsolationForest
import pandas as pd
import numpy as np 

def train_IF(dataset:np.ndarray|str, params:dict, is_file:bool=False):
    """
        Given a dataset, train an Isolation Forest model.
        The trained model is returned 
    """
    if is_file is True:
        data = pd.read_csv(dataset)
        if 'Time' in data.columns:
            data.drop('Time', inplace=True, axis=1)
        data = data.to_numpy()
    else:
        data = dataset
    model = IsolationForest(**params, random_state=42)
    model.fit(data)
    return model


def predict_IF(model:IsolationForest, dataset:np.ndarray|str, is_file:bool=False):
    """
        Given a dataset and an Isolation Forest model,
        return the predictions for each observation
    """
    if is_file is True:
        data = pd.read_csv(dataset)
        if 'Time' in data.columns:
            data.drop('Time', inplace=True, axis=1)
        data = data.to_numpy()
    else:
        data = dataset
    predictions = model.predict(data)
    return predictions


def anomaly_score_IF(model: IsolationForest, dataset:np.ndarray|str, is_file:bool=False):
    """
        Given a dataset and an Isolation Forest model,
        return the anomaly scores for each observation
    """
    if is_file is True:
        data = pd.read_csv(dataset)
        if 'Time' in data.columns:
            data.drop('Time', inplace=True, axis=1)
        data = data.to_numpy()
    else:
        data = dataset
    anomaly_scores = model.decision_function(data)
    return anomaly_scores

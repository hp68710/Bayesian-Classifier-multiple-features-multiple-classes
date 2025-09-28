"""
Main Script for Multiclass Bayesian Classifier
---------------------------------------------
This script loads the housing dataset, prepares the data,
and predicts the price category using bedrooms and parking features.
"""

import pandas as pd
from src.bayesian_classifier import bayesian_classifier

if __name__ == '__main__':
    # Path to dataset (update if using a different location)
    path = "data/Housing.csv"

    # Load dataset
    file = pd.read_csv(path)

    # Extract relevant columns
    price = list(file["price"])
    bedrooms_data = list(file["bedrooms"])
    parking_data = list(file["parking"])

    # Define thresholds for classification
    thresholds = [4 * (10 ** 6), 8 * (10 ** 6)]

    # Organize data into three classes
    bedrooms, parking = [[], [], []], [[], [], []]
    for i in range(len(price)):
        if price[i] < thresholds[0]:
            price[i] = 0
            bedrooms[0].append(bedrooms_data[i])
            parking[0].append(parking_data[i])
        elif price[i] < thresholds[1]:
            price[i] = 1
            bedrooms[1].append(bedrooms_data[i])
            parking[1].append(parking_data[i])
        else:
            price[i] = 2
            bedrooms[2].append(bedrooms_data[i])
            parking[2].append(parking_data[i])

    collected_data = [bedrooms, parking]

    # Example prediction
    given_bedrooms = 4
    given_parking = 2
    given_data = [given_bedrooms, given_parking]
    print("Given Data: Bedrooms = {}, Parking = {}".format(given_bedrooms, given_parking))

    result = bayesian_classifier(price, collected_data, given_data)

    # Interpret result
    if max(result) == result[0]:
        print("Prediction: Price < 40,00,000")
    elif max(result) == result[1]:
        print("Prediction: 40,00,000 <= Price < 80,00,000")
    else:
        print("Prediction: Price >= 80,00,000")

    p_error = 1 - max(result)
    print("Probability of error:", p_error)

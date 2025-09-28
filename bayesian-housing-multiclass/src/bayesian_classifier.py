"""
Bayesian Multiclass Classifier Module
------------------------------------
This module implements a Naive Bayesian classifier to classify
house prices into three categories based on features such as
number of bedrooms and parking spaces:
    - Class 0: Price < 40,00,000
    - Class 1: 40,00,000 <= Price < 80,00,000
    - Class 2: Price >= 80,00,000
"""

def bayesian_classifier(price, collected_data, given_data):
    """
    Multiclass Bayesian classifier for housing prices.

    Parameters:
        price (list): Encoded price list (0, 1, or 2 for each class).
        collected_data (list of lists): Feature data grouped by class.
            Format: [ [bedrooms_by_class], [parking_by_class] ]
        given_data (list): Feature values for prediction [bedrooms, parking].

    Returns:
        list: Posterior probabilities for each class.
    """

    # Calculate prior probabilities for each class
    prior = [
        price.count(0) / len(price),
        price.count(1) / len(price),
        price.count(2) / len(price)
    ]

    # Count matching data points for each class
    temp = [0, 0, 0]
    for i in range(len(collected_data[0][0])):
        if collected_data[0][0][i] == given_data[0] and collected_data[1][0][i] == given_data[1]:
            temp[0] += 1
    for i in range(len(collected_data[0][1])):
        if collected_data[0][1][i] == given_data[0] and collected_data[1][1][i] == given_data[1]:
            temp[1] += 1
    for i in range(len(collected_data[0][2])):
        if collected_data[0][2][i] == given_data[0] and collected_data[1][2][i] == given_data[1]:
            temp[2] += 1

    # Calculate likelihoods for each class
    likelihood = [
        temp[0] / len(collected_data[0][0]),
        temp[1] / len(collected_data[0][1]),
        temp[2] / len(collected_data[0][2])
    ]

    # Evidence
    evidence = sum(prior[i] * likelihood[i] for i in range(3))

    # Posterior probabilities using Bayes' theorem
    hp = [(likelihood[i] * prior[i]) / evidence for i in range(3)]

    print("Prior:", prior)
    print("Likelihoods:", likelihood)
    print("Evidence:", evidence)
    print("Posterior Probabilities:", hp)

    return hp

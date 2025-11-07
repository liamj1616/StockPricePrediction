import matplotlib.pyplot as plt
import numpy as np

plt.style.use("fivethirtyeight")
import math

import pandas as pd
from keras.layers import LSTM, Dense, Dropout
from keras.models import Sequential
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler


# Helper functions
def plot_predictions(test, predicted):
    plt.plot(test, color="red", label="Real IBM Stock Price")
    plt.plot(predicted, color="blue", label="Predicted IBM Stock Price")
    plt.title("IBM Stock Price Prediction")
    plt.xlabel("Day")
    plt.ylabel("IBM Stock Price")
    plt.legend()
    plt.savefig("figs/IBM_stock_predictions.png")
    plt.show()


def return_rmse(test, predicted):
    rmse = math.sqrt(mean_squared_error(test, predicted))
    print("The root mean squared error is {}.".format(rmse))


def IBM_stock_LSTM(num_epochs: int, batch_size: int) -> None:
    dataset = pd.read_csv("data\AABA_2006-01-01_to_2018-01-01.csv", index_col="Date", parse_dates=["Date"])
    dataset.head()

    training_set = dataset[:"2016"].iloc[:, 1:2].values
    test_set = dataset["2017":].iloc[:, 1:2].values

    dataset["High"][:"2016"].plot(figsize=(16, 4), legend=True, color="blue")
    plt.legend(["Training set (Before 2017)"])
    plt.title("IBM stock price")
    plt.savefig("figs/IBM_stock_training_data")
    plt.show()

    sc = MinMaxScaler(feature_range=(0, 1))
    training_set_scaled = sc.fit_transform(training_set)

    # Since LSTMs store long term memory state, we create a data structure with 60 timest eps and 1 output
    # So for each element of the training set, we have 60 previous training set elements
    X_train = []
    y_train = []

    for i in range(60, 2768):
        X_train.append(training_set_scaled[i - 60 : i, 0])
        y_train.append(training_set_scaled[i, 0])

    X_train, y_train = np.array(X_train), np.array(y_train)

    # Reshaping X_train for efficient modelling
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

    # LSTM architecture
    regressor = Sequential()
    # First LSTM layer with Dropout regularisation
    regressor.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    regressor.add(Dropout(0.2))
    # Second LSTM layer
    regressor.add(LSTM(units=50, return_sequences=True))
    regressor.add(Dropout(0.2))
    # Third LSTM layer
    regressor.add(LSTM(units=50, return_sequences=True))
    regressor.add(Dropout(0.2))
    # Fourth LSTM layer
    regressor.add(LSTM(units=50))
    regressor.add(Dropout(0.2))
    # The output layer
    regressor.add(Dense(units=1))

    # Compiling the RNN
    regressor.compile(optimizer="rmsprop", loss="mean_squared_error")
    # Fitting to the training set
    regressor.fit(X_train, y_train, epochs=num_epochs, batch_size=batch_size)

    # Now to get the test set ready in a similar way as the training set.
    # The following has been done so forst 60 entires of test set have 60
    # previous values which is impossible to get unless we take the whole
    # 'High' attribute data for processing
    dataset_total = pd.concat((dataset["High"][:"2016"], dataset["High"]["2017":]), axis=0)
    inputs = dataset_total[len(dataset_total) - len(test_set) - 60 :].values
    inputs = inputs.reshape(-1, 1)
    inputs = sc.transform(inputs)

    # Preparing X_test and predicting the prices
    X_test = []
    for i in range(60, 311):
        X_test.append(inputs[i - 60 : i, 0])
    X_test = np.array(X_test)
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    predicted_stock_price = regressor.predict(X_test)
    predicted_stock_price = sc.inverse_transform(predicted_stock_price)

    # Visualizing the results for LSTM
    plot_predictions(test_set, predicted_stock_price)

    # Evaluating our model
    return_rmse(test_set, predicted_stock_price)

# Q1. Summary

The overall goal of this course project was to gain a stronger understanding of the implementation
and applications of the RNN and LSTM deep learning architecture. The following is a summary of what
was accomplished during this course project:

## Point 1

An RNN was implemented from scratch to predict the dependent values of a sine wave

- Note that the implementation was obtained from the following link: https://www.analyticsvidhya.com/blog/2019/01/fundamentals-deep-learning-recurrent-neural-networks-scratch-python/#h2_1

## Point 2

A LSTM architecture was implemented using the keras library to predict the future of IBM stock prices

- Note that the implementation was obtained from the following link: https://www.kaggle.com/thebrownviking20/intro-to-recurrent-neural-networks-lstm-gru/notebook

## Point 3

The LSTM implemented for the IBM stock data was adjusted to predict the future of Microsoft stock prices

## Point 4

The adjusted LSTM from Point 3 was tested on a Coca-Cola stock dataset. The Coca-Cola dataset was selected because
the dataset was much different than the IBM and Microsoft dataset as the latter two datasets had stock prices
that generally increased over time whereas the Coca-Cola stock prices have been falling since approximately 2013.

# Q2. Dataset Description

The three datasets used in this assignment were stock datasets for IBM, Microsoft, and Coca-Cola.
They all contained the same attributes, which are listed below:

1. Date: the date in which the attributes were recorded for
2. Open: the price of the stock at the opening time of the stock market for the given date
3. High: the highest price of the stock during the given date
4. Low: the lowest price of the stock during the given date
5. Close: the price of the stock at the closing time of the stock market for the given date
6. Volume: the number of stocks in the company traded during the given date

The IBM dataset contained 3019 dates, ranging from 2006-01-03 to 2017-12-29, the Microsoft
dataset contained 9008 dates, ranging from 1986-03-13 to 2021-12-06, and the Coca-Cola dataset
contained 7117 dates, ranging from 1993-09-14 to 2021-12-15.

Also note that because these are not classification datasets, the AUC values are irrelevant.

# Q3. Details

The following is a description of the work that was completed for each point listed in Q1:

## Point 1

The RNN implemented here was implemented from scratch without the use of any deep learning libraries.
This allowed for every aspect of the implementation to be thoroughly analyzed. The following are some
notable aspects of this implementation:

- The dataset consisted of 200 points from the function sin(x)
- In ascending order of the independent variable x, the first 150 points were used as the training
  set and the last 50 points was used as the validation set
  - Note that the order was ensured when splitting the dataset in order to maintain the "time-series"
    property of the dataset, therefore allowing an RNN to be implemented
- The RNN defined the following three weights, all of which used a learning rate to be updated:
  - U: the weight matrix for weights between input and hidden layers
  - V: the weight matrix for weights between hidden and output layers
  - W: the weight matrix for shared weights in the RNN layer
- The original implementation used a sigmoid activation function (1 / (1 + np.exp(-x)))
- For each epoch, the RNN would take the following steps:

  - Check the loss on the training and validation data
  - Forward pass
  - Backpropogate error
  - Update weights

  - Note that the training and validation losses were calculated in lines 63-81 and lines 84-100
    in ![Sine RNN](src/sine_rnn.py) respectively
  - A summary of how these loss functions were calculated is through 50 iterations, take the sum of dot
    product of the new input with U and the dot product of the previous iteration's input with W, pass
    the sum through the sigmoid activation function

- After all epochs were completed, the predictions of the dependent variables for the given independent
  variables in both the training and validation set were recorded and plotted against the true values of
  the function. These two plots can be viewed from the following links:

  - ![Training Set Comparison](figs/sine_train.png)
  - ![Validation Set Comparison](figs/sine_val_set_preds.png)

  The root mean squared error of the between the true and predicted dependent variable values for the
  validation set was also outputted.

Running the model produced a root mean squared error value of 0.68. It makes sense that an RNN would have
a very strong performance on this simple data because there is a very clear pattern to the sine function
with no external factors affecting the values, therefore it is very easy for the machine to be able to
predict these patterns.

Future work in this subject could be to modify this RNN to work with an actual real world application
rather than an abstract function. An example of this could be to implement this RNN on a temperature
dataset to predict future temperatures based on past temperatures. In particular, the RNN could be
trained to understand the seasons, so it could generalize that the coldest temperatures would occur
during the winter months, the warmest temperatures would occur during the summer months, and the
temperatures during the spring and the fall would be somewhere in between.

## Point 2

To add more detail to the summary of this analysis provided in Q1, the LSTM implemented to predict
IBM stock prices only was trained to predicted the "High" prices for each date. The training data
consisted of all the "High" prices for dates prior to 2017 and the validation data consisted of all
the "High" prices for dates during 2017. This resulted in the training set consisting of 2768 records
and the validation set consisting of 251 records. Additionally, it is noteworthy that the implementation
was abstracted using the keras library. The model's architecture consisted of an input LSTM layer, two
inner LSTM layers, and one output LSTM layer, each containing 50 units, a tanh activation function, and
a hard signmoid recurrent activation function, as well as a subsequent Dropout layer for each LSTM layer,
then a Dense layer with one unit as the output layer. Furthermore, the model used the rmsprop optimizer
and a mean squared error loss function. The program outputted a plot containing the training data along
with a plot comparing the predictions of the validation data against the true values and the root mean
squared error between the predicted and true values. The plots can be viewed at the following links:

- ![IBM Stock Training Set](figs/IBM_stock_training_data.png)
- ![IBM Stock Predictions](figs/IBM_stock_predictions.png)

As shown by the plot, the machine does a fairly good job of predicted the locations of large fluctuations
such as the large increase followed by the small decrease in the stock price at days 110-115 and days
155-160. It additionally contains a root msqe value of 5.64. One shortcoming of this model is the gap
between the machine's predictions of the future stock prices and their actual values widen as time passes
and the actual stock prices are higher than the ones predicted by the machine. This shortcoming is due to
the fact that the LSTM was solely trained using previous stock prices. As a result, the model is unaware
of other factors that affect stock prices such as inflation, the creation of a revolutionary new product
that dramatically increases the stock price, the introduction of worthy competitors into the market that
decreases the stock price, etc. In my opinion, this makes it more incredible that the machine was able to
predict the correct days where large fluctuations occur. However, its inability to make strong predictions
as time passes further into the future becomes more prominent in Point 3 since a larger validation set was
used.

## Point 3

The model implemented in Point 2 was tested here against a dataset containing Microsoft stock prices. It is
noteworthy that the Microsoft stock dataset is much larger than the IBM dataset as mentioned in Q2. In fact,
the Microsoft training and validation sets consisted of 7767 and 1241 records respectively as opposed to the
set sizes of 2768 and 251 for the IBM dataset (both were testing sets began with dates starting in 2017). As
a result, the aforementioned phenomenon became much more prominent before the architecture was modified.

The first modification made to the architecture was the optimizer function. Table 1 shows the root mean squared
error on the validation data over 20 epochs for each optimizer function available in keras in ascending order of
root mean squared error:

Table 1

| Optimizer Function | Root msqe |
| :----------------- | :-------: |
| Adamax             |   57.93   |
| Nadam              |   72.44   |
| Adam               |   84.43   |
| Adagrad            |   96.92   |
| SGD                |  101.28   |
| RMSprop            |  111.02   |
| Adadelta           |  115.52   |
| Ftrl               |  161.47   |

Using the adamax function, the architecture was tested with different numbers of LSTM/Dropout layers. Table 2 shows
the results from this analysis.

Table 2

| Number of LSTM/Dropout layers | Root msqe |
| :---------------------------: | :-------: |
|               2               |   44.45   |
|               3               |   53.69   |
|               4               |   57.93   |
|               5               |   71.97   |

Interestingly, removing all middle LSTM layers resulted in a stronger performance of the model. Adding a GRU layer
in between the LSTM layers caused the model to have a root smqe of 60.18. Adding a bidirectional LSTM layer between
the input and output LSTM layers resulted in a root msqe of 59.84.

Next, the two LSTM layer architecture was tested using various numbers of units per LSTM layer. Table 3 shows the
results from this analysis:

Table 3

| Number of units per LSTM layer | Root msqe |
| :----------------------------: | :-------: |
|               20               |   65.45   |
|               50               |   44.45   |
|              100               |   25.23   |
|              250               |   18.67   |

It is clear that adding additional units to the LSTM layers results in the model having a stronger performance. It is
conceivable that with enough units, the model may be able to obtain root msqe values that are less than 1.

As in the implementation in Point 2, the program here outputted plots containing the training set as well as the
comparison between the predicted and actual values of the validation set. These plots can be viewed at the following
links:

- ![Microsoft Stock Training Set](figs/Microsoft_stock_training_data.png)
- ![Microsoft Stock Predictions](figs/Microsoft_stock_predictions.png)

Additionally, the optimal model determined through this analysis was implemented for the IBM dataset. This resulted in a
root msqe of 1.20 as opposed to the root msqe of 5.64 obtained in the implementation in Point 2. The prediction plot for
the updated architecture can be viewed at the following link:

- ![Updated IBM Stock Predictions](figs/updated_IBM_stock_predictions.png)

A noteworthy takeaway from this analysis is the fact that increasing the number of layers led to a worse performance whereas
increasing the number of units per layer led to a stronger performance. The reason that increasing the number of units per
layer led to a stronger performance is due to the fact that this allows the LSTM layer to directly reference data the occurred
further back in time, therefore it can have a stronger understanding of certain trends. However, a drawback of adding units to
each LSTM layer is the much longer computational time.

## Point 4

The optimized model determined by the work done in Point 3 was applied to the Coca-Cola dataset due to differing nature of the
dataset. In order to truly test the ability of the model, instead of splitting the dataset so that the size of the validation set was approximately 10% of the total size of the dataset as in Point 2 and Point 3, the dataset was splitso that the training set consisted
of an interval where the stock price was increasing and the validation set contained an interval where the stock price was decreasing.
This phenomenon occurred due to the the fact that the public began listening to research which stated that products sold by Coca-Cola
are unhealthy, therefore lowering the value of the stock price. This is something that the model was unable to consider, therefore it
was hypothesized that the model would predict a continual rise in the stock price of Coca-Cola as exhibited in the training set whereas
in reality, the stock price was falling in the validation set. The training set consisted of 4861 dates from 1993 to 2012 and the
validation set consisted of 2256 dates from 2013 to 2021.

Shockingly, the model was able to predict the validation set with a root msqe value of 1.70. The training data and prediction plots
can be viewed at the following links:

- ![Coca-Cola Stock Training Set](figs/coca_cola_stock_training_data.png)
- ![Coca-Cola Stock Predictions](figs/coca_cola_stock_predictions.png)

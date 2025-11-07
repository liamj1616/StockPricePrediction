from src.coca_cola_LSTM import coca_cola_stock_LSTM
from src.IBM_LSTM import IBM_stock_LSTM
from src.Microsoft_LSTM import Microsoft_stock_LSTM
from src.sine_rnn import sine_rnn
from src.updated_IBM_LSTM import updated_IBM_stock_LSTM

if __name__ == "__main__":
    sine_rnn(num_epochs=20, learning_rate=0.0001)
    IBM_stock_LSTM(num_epochs=20, batch_size=32)
    Microsoft_stock_LSTM(num_epochs=20, batch_size=32)
    updated_IBM_stock_LSTM(num_epochs=20, batch_size=32)
    coca_cola_stock_LSTM(num_epochs=20, batch_size=32)

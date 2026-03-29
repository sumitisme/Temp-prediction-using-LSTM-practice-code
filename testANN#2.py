# temperature related tests only
import tensorflow as tf
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Pylance resolving issue here, dk how to fix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import * 
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.losses import MeanSquaredError 
from tensorflow.keras.metrics import RootMeanSquaredError 
from tensorflow.keras.optimizers import Adam 


# Extract data into csv_path, this one isn't working properly
##  zip_path = tf.keras.utils.get_file(
##      origin = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip',
##      fname = 'jena_climate_2009_2016.csv.zip',
##      extract = True
##  )

##  csv_path, _ = os.path.splitext(zip_path)

# Could have issued with this, Iniitally had hardcoded the location but later kind of messed up and tested again.
csv_path = r"jena_climate_2009_2016.csv"

df = pd.read_csv(csv_path)

df = df[5::6] # Takes every 6th data. Change this later.

# dates are weird
df.index = pd.to_datetime(df['Date Time'], format = '%d.%m.%Y %H:%M:%S')

### for the final dataset

##  temp = df['Temperature']
##  humidity = df['Humidity']
##  windspeed = df['WindSpeed']
##  general_diff_flow = df['GeneralDiffuseFlows']

temp = df['T (degC)']
temp.plot() # Just checking the plot of the temperature

def df_to_X_y(df, window_size = 5): # HARD CODING THIS FOR NOW
    # converting the dataframe to numpy
    df_as_np = df.to_numpy()
    X = []
    y = []

# format of out data
# [[[1], [2], [3], [4], [5]]]            [6]
# [[[2], [3], [4], [5], [6]]]            [7]
# [[[3], [4], [5], [6], [7]]]            [8]
# i/p tensor                             o/p vector

# Doing the appending stuff
    for i in range(len(df_as_np) - window_size): # don't go out of bounds
        row = [[a] for a in df_as_np[i:i + window_size]] # managing the format
        X.append(row)
        label = df_as_np[i + window_size]
        y.append(label)
    return np.array(X), np.array(y)



WINDOW_SIZE = 5
X, y = df_to_X_y(temp, WINDOW_SIZE)
# X.shape, y.shape

# data splitting
X_train, y_train = X[:60000], y[:60000]
X_val, y_val= X[60000:65000], y[60000:65000]
X_test, y_test= X[65000:], y[65000:]
# X_train.shape, y_train.shape, X_val.shape, y_val.shape, X_test.shape, y_test.shape

model1 = Sequential()
model1.add(InputLayer((WINDOW_SIZE, 1)))

model1.add(LSTM(64)) # Adding LSTM here. GRU has also been recommended for this.
model1.add(Dense(8, 'relu'))
model1.add(Dense(1, 'linear'))

# model1.compile(loss = 'mse', optimizer = Adam(learning_rate = 0.001), metrics = ['mae'])
# checking whether it is working
# model1.summary()

# specifying model callbacks
cp = ModelCheckpoint('model1.keras', save_best_only = True)
model1.compile(loss = MeanSquaredError(), optimizer = Adam(learning_rate = 0.0001), metrics = [RootMeanSquaredError()])

model1.fit(X_train, y_train, validation_data = (X_val, y_val), epochs = 10, callbacks = [cp])



# model test

from tensorflow.keras.models import load_model
model1 = load_model('model1.keras')

train_predictions = model1.predict(X_train).flatten()
train_results = pd.DataFrame(data = {'Train Predictions':train_predictions, 'Actuals':y_train})

plt.plot(train_results['Train Predictions'][:100])
plt.plot(train_results['Actuals'][:100])
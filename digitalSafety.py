# data
from ollama import Client, chat
import numpy as np
import pandas as pd

# machine learning
import keras
import ml_edu.experiment
import ml_edu.results


api_key="b65130f67c384b4f80dbbab045228bfe.YT_tlGJiluBUmVE9sbje9sEf"
client = Client(
    host="https://ollama.com",
    headers={'Authorization': 'Bearer ' +api_key}
)
# data visualization
import plotly.express as px
pd.set_option("display.max_columns",None)
media_dataset = pd.read_csv("privacy_aware_risk_signals.csv")
print(media_dataset.columns)
# Updates dataframe to use specific columns.
training_df = media_dataset.loc[:, ('Signal_Anomaly_Count', 'Cross_Platform_Sync_Rate', 'Encrypted_Msg_Frequency', 'Flagged_Keyword_Density', 'Account_Age_Months', 'XAI_Feature_Weights','Investigator_Priority_Score')]
training_df_sub = training_df[['Signal_Anomaly_Count', 'Flagged_Keyword_Density', 'Account_Age_Months', 'XAI_Feature_Weights','Investigator_Priority_Score']]
print('Read dataset completed successfully.')
print('Total number of rows: {0}\n\n'.format(len(training_df.index)))
training_df.head(20)
training_df['Account_Age_Year']=training_df['Account_Age_Months']/12
print(training_df.describe(include='all'))
#@title Code - View correlation matrix
#Which feature correlates most strongly to the label Investigator_Priority_Score'?
print(training_df.corr(numeric_only = True))


#@title Code - View pairplot
#fig=px.scatter_matrix(training_df, dimensions=["", "", ""])
#fig.show()

#@title Code - Define ML functions

def create_model(
    settings: ml_edu.experiment.ExperimentSettings,
    metrics: list[keras.metrics.Metric],
) -> keras.Model:
 #Create and compile a simple linear regression model.
  # Describe the topography of the model.
  # The topography of a simple linear regression model
  # is a single node in a single layer.
  inputs = {name: keras.Input(shape=(1,), name=name) for name in settings.input_features}
  concatenated_inputs = keras.layers.Concatenate()(list(inputs.values()))
  outputs = keras.layers.Dense(units=1)(concatenated_inputs)
  model = keras.Model(inputs=inputs, outputs=outputs)

  # Compile the model topography into code that Keras can efficiently
  # execute. Configure training to minimize the model's mean squared error.
  model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=settings.learning_rate),
                loss="mean_squared_error",
                metrics=metrics)

  return model


def train_model(
    experiment_name: str,
    model: keras.Model,
    dataset: pd.DataFrame,
    label_name: str,
    settings: ml_edu.experiment.ExperimentSettings,
) -> ml_edu.experiment.Experiment:
  #Train the model by feeding it data.

  # Feed the model the feature and the label.
  # The model will train for the specified number of epochs.
  features = {name: dataset[name].values for name in settings.input_features}
  label = dataset[label_name].values
  history = model.fit(x=features,
                      y=label,
                      batch_size=settings.batch_size,
                      epochs=settings.number_epochs)

  return ml_edu.experiment.Experiment(
      name=experiment_name,
      settings=settings,
      model=model,
      epochs=history.epoch,
      metrics_history=pd.DataFrame(history.history),
  )

print("SUCCESS: defining linear regression functions complete.")


#@title Code - Experiment 1

# The following variables are the hyperparameters.
settings_1 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.1,
    number_epochs = 30,
    batch_size = 50,
    input_features = ['Signal_Anomaly_Count', 'Cross_Platform_Sync_Rate', 'Encrypted_Msg_Frequency', 'Flagged_Keyword_Density', 'Account_Age_Months', 'XAI_Feature_Weights']
)

settings_2 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 1.0,
    number_epochs = 20,
    batch_size = 50,
    input_features = ['Signal_Anomaly_Count', 'Cross_Platform_Sync_Rate', 'Encrypted_Msg_Frequency', 'Flagged_Keyword_Density', 'Account_Age_Months', 'XAI_Feature_Weights']
)
settings_3 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.0001,
    number_epochs = 20,
    batch_size = 50,
    input_features=['Signal_Anomaly_Count', 'Cross_Platform_Sync_Rate', 'Encrypted_Msg_Frequency',
                    'Flagged_Keyword_Density', 'Account_Age_Months', 'XAI_Feature_Weights']
)
settings_4 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.001,
    number_epochs = 20,
    batch_size = 500,
    input_features = ['Signal_Anomaly_Count', 'Cross_Platform_Sync_Rate', 'Encrypted_Msg_Frequency', 'Flagged_Keyword_Density', 'Account_Age_Months', 'XAI_Feature_Weights']
)

metrics = [keras.metrics.RootMeanSquaredError(name='rmse')]

model_1 = create_model(settings_1, metrics)
model_2 = create_model(settings_4, metrics)

experiment_1 = train_model('all_feature', model_1, training_df, 'Investigator_Priority_Score', settings_1)

ml_edu.results.plot_experiment_metrics(experiment_1, ['rmse'])
#ml_edu.results.plot_model_predictions(experiment_1, training_df_sub, 'Investigator_Priority_Score')
#ml_edu.results.compare_experiment([experiment_1, experiment_2], ['rmse'], training_df, training_df['Investigator_Priority_Score''].values)

#@title Code - Define functions to make predictions
def format_output(t,x):
  return t + ": " + str(x)

def build_batch(df, batch_size):
  batch = df.sample(n=batch_size).copy()
  batch.set_index(np.arange(batch_size), inplace=True)
  return batch
"""Sampling from training dataset"""
def predict_Investigator_Priority_Score(model, df, features, label, batch_size=10):
  batch = build_batch(df, batch_size)
  predicted_values = model.predict_on_batch(x={name: batch[name].values for name in features})
  data = {"INCIDENCE PRIORITY SCORE": [],
          features[0]: [], features[1]: [], features[2]: [], features[3]: [],
          features[4]: [], features[5]: []}
  for i in range(batch_size):
    predicted = predicted_values[i][0]
    observed = batch.at[i, label]
    data["INCIDENCE PRIORITY SCORE"].append(predicted)
    data[features[0]].append(batch.at[i, features[0]])
    data[features[1]].append("{:.2f}".format(batch.at[i, features[1]]))
    data[features[2]].append(batch.at[i, features[2]])
    data[features[3]].append(batch.at[i, features[3]])
    data[features[4]].append(batch.at[i, features[4]])
    data[features[5]].append(batch.at[i, features[5]])

  output_df = pd.DataFrame(data)
  return output_df


def get_custom_val(val, features):
    custom_val = {
            features[0]: val[0], features[1]: val[1], features[2]: val[2], features[3]: val[3],
            features[4]: val[4], features[5]: val[5]}
    return custom_val


def predict_single_instance(model, features, custom_values):

    input_data = {
        name: np.array([custom_values[name]], dtype=np.float32)
        for name in features
    }
    predicted_values = model.predict_on_batch(x=input_data)

    return predicted_values
input_features_ = ['Signal_Anomaly_Count', 'Cross_Platform_Sync_Rate', 'Encrypted_Msg_Frequency', 'Flagged_Keyword_Density', 'Account_Age_Months', 'XAI_Feature_Weights']

def show_predictions(output):
  header = "-" * 80
  banner = header + "\n" + "|" + "PREDICTIONS".center(78) + "|" + "\n" + header + "\nID INCIDENCE PRIORITY SCORE"
  print(banner)
  print(output)
  return

def prompt_ollama(query):
   messages = [{
       'role': 'user',
       'content': query,
   }]
   stream = client.chat('gpt-oss:120b', messages=messages, )
   return stream.message.content
#@title Code - Make predictions

#output = predict_Investigator_Priority_Score(experiment_1.model, training_df, experiment_1.settings.input_features, 'Investigator_Priority_Score')
#print(output["INCIDENCE PRIORITY SCORE"])
#show_predictions(output["INCIDENCE PRIORITY SCORE"])

val_ = [16,0.61,0.95,0.93,2,0.65]
# Prompting user inputs
val_[0] = int(input("Enter Signal Anomaly Count (e.g., 5): "))
val_[1] = float(input("Enter Cross Platform Sync Rate (e.g., 0.0 to 1.0): "))
val_[2] = float(input("Enter Encrypted Message Frequency (e.g., 0.0 to 1.0): "))
val_[3] = float(input("Enter Flagged Keyword Density (0.0 to 1.0): "))
val_[4] = int(input("Enter Account Age in Months (e.g., 12): "))
val_[5] = val_[3] * 0.5 + val_[1] *0.3
print("The predicted Investigator Priority Score is: ")
ips=predict_single_instance(experiment_1.model, input_features_,get_custom_val(val_,input_features_))
print(ips)
choice = str(input("Will you will like me to provide you with more insight and recommendation for this incidence. (y - Yes | n - No)"))
#print(output.iloc[0])
if choice.lower() == "y":
    prompt ="you are an AI detector on child abuse and related exploitation on social media, you are given the following metrics Signal_Anomaly_Count,Cross_Platform_Sync_Rate,Encrypted_Msg_Frequency,Flagged_Keyword_Density,Account_Age_Months,XAI_Feature_Weights,Investigator_Priority_Score with their respective scores " + str(val_[0])+","+str(val_[1])+","+str(val_[2])+","+str(val_[3])+","+str(val_[4])+","+str(val_[5])+","+str(ips)+". and your job is to provide an actionable, explainable, and privacy-preserving decision support concisely in the form of insight and recommendation to human investigator"

    print(prompt_ollama(prompt))
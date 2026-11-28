from tkinter import *
import tkinter
from tkinter import filedialog
import numpy as np
from tkinter import simpledialog
from sklearn.model_selection import train_test_split
from tkinter import ttk
from tkinter.filedialog import askopenfilename
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score
import pandas as pd
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import re
from sklearn.preprocessing import StandardScaler
import pickle
import os
import pandas as pd
from sentence_transformers import SentenceTransformer #loading bert sentence model
from keras.models import Sequential, load_model
from keras.layers import Dense
from keras.layers import LSTM #class for LSTM training
import os
from keras.layers import Dropout
from keras.callbacks import ModelCheckpoint
from keras.layers import Bidirectional,GRU
from keras.utils.np_utils import to_categorical
from string import punctuation
from nltk.corpus import stopwords
import nltk
from nltk.stem import WordNetLemmatizer

main = tkinter.Tk()
main.title("FinSentix: Contextual Enrichment in Financial Script through Sentiment and Term Extraction") #designing main screen
main.geometry("1000x650")

labels = ['Positive', 'Neutral', 'Negative']
global filename, X, Y, lstm_model, scaler
global X_train, X_test, y_train, y_test
global accuracy, precision, recall, fscore, dataset, bert
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
bert = SentenceTransformer('nli-distilroberta-base-v2')

def cleanData(doc):
    tokens = doc.split()
    table = str.maketrans('', '', punctuation)
    tokens = [w.translate(table) for w in tokens]
    tokens = [word for word in tokens if word.isalpha()]
    tokens = [w for w in tokens if not w in stop_words]
    tokens = [word for word in tokens if len(word) > 1]
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    tokens = ' '.join(tokens)
    return tokens

def loadDataset():
    global filename, dataset
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n\n")
    dataset = pd.read_csv(filename, encoding='iso-8859-1', sep="@")
    text.insert(END,str(dataset.head()))
    label, count = np.unique(dataset['sentiments'], return_counts = True)
    height = count
    bars = label
    y_pos = np.arange(len(bars))
    plt.figure(figsize = (4, 3)) 
    plt.bar(y_pos, height)
    plt.xticks(y_pos, bars)
    plt.xlabel("Sentiment Types")
    plt.ylabel("Count")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()

def processDataset():
    text.delete('1.0', END)
    global X, Y, dataset
    X = []
    Y = []
    dataset = dataset.values
    for i in range(len(dataset)):
        news = dataset[i,0]
        news = news.strip().lower()
        news = cleanData(news)
        text.insert(END, str(news)+"\n")

def bertEncoding():
    text.delete('1.0', END)
    global X, Y, scaler, dataset
    global X_train, X_test, y_train, y_test, bert
    if os.path.exists("model/bert.npy"):
        X = np.load("model/bert.npy")
        Y = np.load("model/Y.npy")
    else:
        for i in range(len(dataset)):
            news = dataset[i,0]
            news = news.strip().lower()
            news = cleanData(news)
            label = 0
            if dataset[i,1].strip().lower() == 'neutral':
                label = 1
            if dataset[i,1].strip().lower() == 'negative':
                label = 2
            X.append(news)
            Y.append(label)
            print(news+" "+str(label)+" "+str(dataset[i,1]))
        Y = np.asarray(Y)
        embeddings = bert.encode(X, convert_to_tensor=True)
        X = embeddings.numpy()
        np.save("model/bert", X)
        np.save("model/Y", Y)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)#shuffle dataset
    X = X[indices]
    Y = Y[indices]
    scaler = StandardScaler()
    X = scaler.fit_transform(X)#normalized dataset to 0 and 1
    text.insert(END,"BERT NLP Encoding = "+str(X)+"\n\n")
    X = np.reshape(X, (X.shape[0], 48, 16))
    Y = to_categorical(Y) 
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END,"Dataset Train & Test Split Details\n\n")
    text.insert(END,"80% dataset records used fot Training : "+str(X_train.shape[0])+"\n")
    text.insert(END,"20% dataset records used for Testing  : "+str(X_test.shape[0])+"\n\n\n\n\n\n")
    text.update_idletasks()
    

#function to calculate accuracy, precision and other metrics and then plot confusion matrix
def prediction(predict, true_label, algorithm):
    global labels
    p = precision_score(true_label, predict,average='macro') * 100
    r = recall_score(true_label, predict,average='macro') * 100
    f = f1_score(true_label, predict,average='macro') * 100
    a = accuracy_score(true_label,predict)*100
    text.insert(END,algorithm+' Accuracy  : '+str(a)+"\n")
    text.insert(END,algorithm+' Precision : '+str(p)+"\n")
    text.insert(END,algorithm+' Recall    : '+str(r)+"\n")
    text.insert(END,algorithm+' FScore  : '+str(f)+"\n\n\n")
    conf_matrix = confusion_matrix(true_label,predict)
    plt.figure(figsize =(6, 6)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()

def trainLSTM():
    text.delete('1.0', END)
    global X, Y, scaler, dataset, lstm_model
    global X_train, X_test, y_train, y_test
    lstm_model = Sequential()#defining deep learning sequential object
    #adding LSTM layer with 100 filters to filter given input X train data to select relevant features
    lstm_model.add(LSTM(100,input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True))
    lstm_model.add(Dropout(0.2))
    lstm_model.add(Bidirectional(GRU(80, return_sequences=True)))
    #adding dropout layer to remove irrelevant features
    lstm_model.add(Dropout(0.2))
    lstm_model.add(Bidirectional(GRU(64)))
    lstm_model.add(Dropout(0.2))
    #adding another layer
    lstm_model.add(Dense(100, activation='relu'))
    #defining output layer for prediction
    lstm_model.add(Dense(y_train.shape[1], activation='softmax'))
    lstm_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    if os.path.exists("model/lstm_weights.hdf5") == False:
        model_check_point = ModelCheckpoint(filepath='model/lstm_weights.hdf5', verbose = 1, save_best_only = True)
        hist = lstm_model.fit(X_train, y_train, batch_size = 64, epochs = 30, validation_data=(X_test, y_test), callbacks=[model_check_point], verbose=1)
        f = open('model/lstm_history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()    
    else:
        lstm_model = load_model("model/lstm_weights.hdf5")
    predict = lstm_model.predict(X_test)
    predict = np.argmax(predict, axis=1)
    y_test1 = np.argmax(y_test, axis=1)
    prediction(predict, y_test1, "LSTM")
        
def predict():
    text.delete('1.0', END)
    global bert, lstm_model, scaler
    filename = filedialog.askopenfilename(initialdir = "Dataset")
    data = pd.read_csv(filename, encoding='iso-8859-1')
    temp = data.values
    test = []
    for i in range(len(temp)):
        news = str(temp[i]).strip().lower()
        news = cleanData(news)
        test.append(news)
    test = np.asarray(test)
    test = bert.encode(test, convert_to_tensor=True)
    test = test.numpy()
    test = scaler.transform(test)#normalized dataset to 0 and 1
    test = np.reshape(test, (test.shape[0], 48, 16))
    predict = lstm_model.predict(test)
    for i in range(len(predict)):
        matches = re.findall('\d+\.\d+', str(temp[i]))
        percentages = [str(match) for match in matches]
        prices = re.findall(r'[\d\.\d]+', str(temp[i]))
        price = []
        for k in range(len(prices)):
            if prices[k] not in percentages and prices[k] != ".":
                price.append(prices[k])        
        pred = np.argmax(predict[i])
        score = np.amax(predict[i])
        text.insert(END,"Financial News = "+str(temp[i])+"\n")
        text.insert(END,"Extracted % = "+str(percentages)+"\n")
        text.insert(END,"Extracted Prices = "+str(price)+"\n")
        text.insert(END,"Predicted Sentiments = "+str(labels[pred])+"\n")
        text.insert(END,"Sentiments Score = "+str(score)+"\n\n")

def close():
    main.destroy()

font = ('times', 16, 'bold')
title = Label(main, text='FinSentix: Contextual Enrichment in Financial Script through Sentiment and Term Extraction', justify=LEFT)
title.config(bg='lavender blush', fg='DarkOrchid1')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=100,y=5)
title.pack()

font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Financial News Dataset", command=loadDataset)
uploadButton.place(x=10,y=100)
uploadButton.config(font=font1)

processButton = Button(main, text="Preprocess Dataset", command=processDataset)
processButton.place(x=330,y=100)
processButton.config(font=font1) 

bertButton = Button(main, text="Text to Bert NLP Encoding", command=bertEncoding)
bertButton.place(x=620,y=100)
bertButton.config(font=font1) 

lstmButton = Button(main, text="Train LSTM Algorithm", command=trainLSTM)
lstmButton.place(x=10,y=150)
lstmButton.config(font=font1)

predictButton = Button(main, text="Predict Financial Sentiments", command=predict)
predictButton.place(x=330,y=150)
predictButton.config(font=font1)

exitButton = Button(main, text="Exit", command=close)
exitButton.place(x=620,y=150)
exitButton.config(font=font1)

font1 = ('times', 12, 'bold')
text=Text(main,height=22,width=140)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=200)
text.config(font=font1)

main.config(bg='light coral')
main.mainloop()

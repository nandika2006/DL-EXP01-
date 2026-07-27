### Name: Nandika S
### Register Number: 212224230175
# Developing a Neural Network Regression Model
## AIM
To develop a neural network regression model for the given dataset.

## THEORY
Explain the problem statement

## Neural Network Model
Include the neural network model diagram.

## DESIGN STEPS
### STEP 1: 
Create your dataset in a Google sheet with one numeric input and one numeric output.

### STEP 2: 
Split the dataset into training and testing

### STEP 3: 
Create MinMaxScalar objects ,fit the model and transform the data.

### STEP 4: 
Build the Neural Network Model and compile the model.

### STEP 5: 
Train the model with the training data.

### STEP 6: 
Plot the performance plot

### STEP 7: 
Evaluate the model with the testing data.

### STEP 8: 
Use the trained model to predict  for a new input value.

## PROGRAM


      import torch 
      import torch.nn as nn
      import torch.optim as optim
      from sklearn.model_selection import train_test_split
      from sklearn.preprocessing import MinMaxScaler
      import pandas as pd
      import matplotlib.pyplot as plt
      df = pd.read_csv("sample.csv")
      print(df)
      x = df[["Input"]].values
      y = df[["Output"]].values
      xt,xst,yt,yst = train_test_split(x,y,test_size=0.2,random_state=0)
      scale1 = MinMaxScaler()
      scale2=MinMaxScaler()
      xt = scale1.fit_transform(xt)
      xst = scale2.fit_transform(xst)
      xt = torch.FloatTensor(xt)
      xst = torch.FloatTensor(xst)
      yt = torch.FloatTensor(yt)
      yst = torch.FloatTensor(yst)
      class neuralnet(nn.Module):
          def __init__(self):
              super().__init__()
              self.network = nn.Sequential(
                  nn.Linear(1,16),
                  nn.ReLU(), 
                  nn.Linear(16,8), 
                  nn.ReLU(), 
                  nn.Linear(8,1)
              )
          def forward(self,x):
              return self.network(x)
      model = neuralnet()
      criterion = nn.MSELoss()
      optimizer = optim.Adam(model.parameters(), lr = 0.005)
      epochs = 1000
      losses=[]
      for i in range(epochs):
          optimizer.zero_grad()
          pred = model(xt)
          loss = criterion(pred, yt)
          loss.backward()
          optimizer.step()
      
          if i % 50 == 0:
              print(f"{i}/{epochs} Loss: {loss.item():.4f}")
              losses.append(loss.item())
      new = scale1.transform([[16]])
      new = torch.FloatTensor(new)
      
      pred = model(new)
      print(pred.item())
      with torch.no_grad():
          pred=model(xst)
          loss_test=criterion(pred,yst)
          print(loss_test)
      plt.plot(losses)
      plt.xlabel("Epochs")
      plt.ylabel("Loss")
      plt.title("Loss during Training")
      plt.show()
      
### Dataset Information
<img width="263" height="461" alt="image" src="https://github.com/user-attachments/assets/e386d9ef-8a04-4a48-b217-57e3f1dc9772" />
<img width="233" height="372" alt="image" src="https://github.com/user-attachments/assets/6bd21e4d-c89f-4402-a828-b0b362330cc8" />

## OUTPUT

### Training Loss Vs Iteration Plot
<img width="636" height="558" alt="image" src="https://github.com/user-attachments/assets/83b832ff-c179-4e3f-b13d-41b4fa88f10a" />

### New Sample Data Prediction
<img width="201" height="49" alt="image" src="https://github.com/user-attachments/assets/e0f0d618-6b0d-45c1-a437-6f581f4dfb20" />

## RESULT
Thus, a neural network regression model was successfully developed and trained using PyTorch.

# Import the data tools
import random

# Plot visualizatiton
import matplotlib.pyplot as plt

"""I have written extensive comments to both answer the questions on the assignment and 
explain in detail what each line of code is doing. However, further explanation is written 
in the attached word document"""

"""I also wasn't able to properly integrate the dataset in my previous assignment,
so I am submitting a corrected version for partial credit.

When adding the other two datasets, I had to adjust accordingly
"""

"""Part 1: Fetch Datasets"""
#Datasets

from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
iris = fetch_ucirepo(id=53) 
  
# data (as pandas dataframes) 
irisx = iris.data.features 
irisy = iris.data.targets 
    
  
# fetch dataset mushroom 
mushroom = fetch_ucirepo(id=73) 
  
# data (as pandas dataframes) 
mushroomx = mushroom.data.features 
mushroomy = mushroom.data.targets 
 
#Added to fix classification type errors  
mushroomx = mushroomx.apply(lambda col: col.astype("category").cat.codes)
  
# fetch dataset musk  
musk_version_1 = fetch_ucirepo(id=74) 
  
# data (as pandas dataframes) 
muskx = musk_version_1.data.features 
musky = musk_version_1.data.targets 

#Fixing type error here for muskx
muskx = muskx.iloc[:, 2:] 


"""Part 2 Divide testing/Training data"""

#testing/training for iris, musk, mushroom
muskls = []
irisls = []
mushroomls = []

#get the dataset into a list for iris, musk, and mushroom 
for i in range(len(irisx)):
    irisls.append([
        irisx.iloc[i].values,
        irisy.iloc[i][0]
    ])
for i in range(len(mushroomx)):
    mushroomls.append([
        mushroomx.iloc[i].values,
        mushroomy.iloc[i][0]
    ])
for i in range(len(muskx)):
    muskls.append([
        muskx.iloc[i].values,
        musky.iloc[i][0]
    ])
    
"""Convert class labels to +1 and -1 for perceptron"""
# Iris
for row in irisls:

    if row[1] == "Iris-setosa":
        row[1] = 1
    else:
        row[1] = -1


# Mushroom
for row in mushroomls:

    if row[1] == "e":     # edible
        row[1] = 1
    else:                 # poisonous
        row[1] = -1


# Musk
for row in muskls:

    if row[1] == 1:
        row[1] = 1
    else:
        row[1] = -1


"""Part 3 Shuffle and split the datasets:
I originally wanted to do object oriented proogramming for this, 
but then I decided to use structured programming. I knew it would take a little bit longer, but 
it would be easier for me to follow the instructions step by step and make sure I didn't miss anything. 
I can also keep the structure that already works, rather than handle potential calling errors"""

# Shuffle all three datasets separately
random.shuffle(irisls)
random.shuffle(mushroomls)
random.shuffle(muskls)

# split 80/20, 80 train 20 test

irismid = int(0.8 * len(irisls))
mushroommid = int(0.8 * len(mushroomls))
muskmid = int(0.8 * len(muskls))

#Lists for the training and testing data
irisxtrain, irisytrain = [], []
irisxtest, irisytest = [], []

mushroomxtrain, mushroomytrain = [], []
mushroomxtest, mushroomytest = [], []

muskxtrain, muskytrain = [], []
muskxtest, muskytest = [], []


# Iris split
for i in range(len(irisls)):

    features = irisls[i][0]
    label = irisls[i][1]

    if i < irismid:
        irisxtrain.append(features)
        irisytrain.append(label)
    else:
        irisxtest.append(features)
        irisytest.append(label)


# Mushroom split 
for i in range(len(mushroomls)):

    features = mushroomls[i][0]
    label = mushroomls[i][1]

    if i < mushroommid:
        mushroomxtrain.append(features)
        mushroomytrain.append(label)
    else:
        mushroomxtest.append(features)
        mushroomytest.append(label)


# Musk split
for i in range(len(muskls)):

    features = muskls[i][0]
    label = muskls[i][1]

    if i < muskmid:
        muskxtrain.append(features)
        muskytrain.append(label)
    else:
        muskxtest.append(features)
        muskytest.append(label)


"""Part 4 Perceptron"""

# Learning rate to control how big each update will be
lr = 0.01

# epochs = how many times we go through the training data
epochs = 1000

# weight & bias 
w1 = 0
w2 = 0
b = 0

"""I kept this mostly the same, but included the variables for the included data"""
for epoch in range(epochs):

    # Look at each training example
    #Compare the true s predicted label 
    #Update if the true label does not refect the predicted label
    for i in range(len(irisxtrain)):

        x1 = irisxtrain[i][0]   # feature 1
        x2 = irisxtrain[i][1]   # feature 2

        # True class label
        y_true = irisytrain[i]

        # perceptron formula
        formula = w1*x1 + w2*x2 + b

        # prediction
        if formula >= 0:
            y_pred = 1
        else:
            y_pred = -1

        # perceptron update rule
        if y_true != y_pred:

            w1 = w1 + lr * y_true * x1
            w2 = w2 + lr * y_true * x2
            b  = b  + lr * y_true

    


# Print the learned parameters for iris
print("\n")
print("Iris Weights:", w1, w2)
print("Iris Bias:", b)


newiris = []
newmushroom = []
newmusk = []
irisscores = []
muskscores = []
mushroomscores = []

#Iterates, calculates, classifies, and stores raw score for ROC/AUC iris
for i in range(len(irisxtest)):

    x1 = irisxtest[i][0]
    x2 = irisxtest[i][1]

    formula = w1*x1 + w2*x2 + b #Calc

    irisscores.append(formula) #stores

    if formula >= 0: #classifies 
        irisy_pred = 1
    else:
        irisy_pred = -1

    newiris.append(irisy_pred)

for i in range(len(mushroomxtest)):

    x1 = mushroomxtest[i][0]
    x2 = mushroomxtest[i][1]

    formula = w1*x1 + w2*x2 + b #Calc

    mushroomscores.append(formula) #stores

    if formula >= 0: #classifies 
        mushroomy_pred = 1
    else:
        mushroomy_pred = -1

    newmushroom.append(y_pred)

for i in range(len(muskxtest)):

    x1 = muskxtest[i][0]
    x2 = muskxtest[i][1]

    formula = w1*x1 + w2*x2 + b #Calc

    muskscores.append(formula) #stores

    if formula >= 0: #classifies 
        y_pred = 1
    else:
        y_pred = -1

    newmusk.append(y_pred)

"""Part 5 Evaluation metrics iris example visualization"""
#Used to evaluate the training data
#iris
tp = fp = tn = fn = 0

for i in range(len(irisytest)):

    if irisytest[i] == 1 and newiris[i] == 1:
        tp += 1

    elif irisytest[i] == -1 and newiris[i] == -1:
        tn += 1

    elif irisytest[i] == -1 and newiris[i] == 1:
        fp += 1

    elif irisytest[i] == 1 and newiris[i] == -1:
        fn += 1

accuracy = (tp + tn) / len(irisytest)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0

print("IRIS RESULTS")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

#Mushroom 
tp = fp = tn = fn = 0

for i in range(len(mushroomytest)):

    if mushroomytest[i] == 1 and newmushroom[i] == 1:
        tp += 1

    elif mushroomytest[i] == -1 and newmushroom[i] == -1:
        tn += 1

    elif mushroomytest[i] == -1 and newmushroom[i] == 1:
        fp += 1

    elif mushroomytest[i] == 1 and newmushroom[i] == -1:
        fn += 1

accuracy = (tp + tn) / len(mushroomytest)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0

print("\nMUSHROOM RESULTS")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)


#Musk 
tp = fp = tn = fn = 0

for i in range(len(muskytest)):

    if muskytest[i] == 1 and newmusk[i] == 1:
        tp += 1

    elif muskytest[i] == -1 and newmusk[i] == -1:
        tn += 1

    elif muskytest[i] == -1 and newmusk[i] == 1:
        fp += 1

    elif muskytest[i] == 1 and newmusk[i] == -1:
        fn += 1

accuracy = (tp + tn) / len(muskytest)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0

print("\nMUSK RESULTS")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

"""ROC Curve + AUC (Iris)"""

fpr_list = []
tpr_list = []

# thresholds come from perceptron scores
thresholds = sorted(irisscores)

for threshold in thresholds:

    tp = fp = tn = fn = 0

    for i in range(len(irisscores)):

        # classify using threshold
        if irisscores[i] >= threshold:
            pred = 1
        else:
            pred = -1

        true = irisytest[i]

        if true == 1 and pred == 1:
            tp += 1
        elif true == -1 and pred == -1:
            tn += 1
        elif true == -1 and pred == 1:
            fp += 1
        elif true == 1 and pred == -1:
            fn += 1


    # true positive rate
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0

    # false positive rate
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    tpr_list.append(tpr)
    fpr_list.append(fpr)


# calculate AUC
auc = 0
for i in range(1, len(fpr_list)):
    auc += (fpr_list[i] - fpr_list[i-1]) * (tpr_list[i] + tpr_list[i-1]) / 2
print("\n")
print("Iris")
print("Iris AUC:", auc)


# plot ROC curve
plt.plot(fpr_list, tpr_list)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Iris ROC Curve")
plt.show()

"""Scatter Plot of Input Variables (Iris)"""

# Separate the two classes for coloring
x_vals = []
y_vals = []
colors = []

for i in range(len(irisls)):
    
    x_vals.append(irisls[i][0][0])   # first feature
    y_vals.append(irisls[i][0][1])   # second feature
    
    if irisls[i][1] == 1:
        colors.append("blue")
    else:
        colors.append("red")


plt.scatter(x_vals, y_vals, c=colors)

plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.title("Iris Dataset Scatter Plot")

plt.show()
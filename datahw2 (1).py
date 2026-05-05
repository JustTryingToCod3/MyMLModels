import pandas as pd

# Task 1 imports (KNN stuff)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Task 2 imports (SVM stuff)
from sklearn import svm

#Task 3
from sklearn.tree import DecisionTreeClassifier



# load data and drop missing rows
data = pd.read_csv("weather.csv")
data = data.dropna()

#Remove this column because date format issues 
data = data.drop(columns=["Date"]) 

# encode ALL categorical columns so models don't freak out
# basically turning words like "Region4", "NW", etc into numbers
from sklearn.preprocessing import LabelEncoder

for col in data.columns:
    if data[col].dtype == "object":
        # convert to string so few value errors 
        data[col] = LabelEncoder().fit_transform(data[col].astype(str))


# helper function so I dont have to repeat metrics 100 times
def print_metrics(ytest, ypred, yprob):
    acc = accuracy_score(ytest, ypred)
    prec = precision_score(ytest, ypred, zero_division=0) #just in case to avoid error
    rec = recall_score(ytest, ypred)
    f1 = f1_score(ytest, ypred)
    auc = roc_auc_score(ytest, yprob)

    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1 Score:", f1)
    print("AUC Score:", auc)
    print()


def task1(data):
    # trying a few k values
    klist = [1, 5, 11, 19]

    # y is what I want to predict
    y = data["RainTomorrow"]
    # x is everything else
    x = data.drop(columns=["RainTomorrow"])

    # split into train/test sets
    xtrain, xtest, ytrain, ytest = train_test_split(
        x, y, test_size=0.3, random_state=10
    )

    # loop through each k
    for k in klist:
        # make the model
        model = KNeighborsClassifier(n_neighbors=k)

        # train it
        model.fit(xtrain, ytrain)

        # predictions (class + probability)
        ypred = model.predict(xtest)
        yprob = model.predict_proba(xtest)[:, 1]

        # print results for each k
        print("K =", k)
        print_metrics(ytest, ypred, yprob)


def task2(data):
    # testing different C values (for linear + rbf)
    clist = [1, 4, 12, 6, 9]

    # testing different polynomial degrees
    dlist = [2, 3, 4, 5]

    # target and features
    y = data["RainTomorrow"]
    x = data.drop(columns=["RainTomorrow"])

    # split data
    xtrain, xtest, ytrain, ytest = train_test_split(
        x, y, test_size=0.3, random_state=10
    )

    #Linear + Gaussian (RBF)
    for c in clist:
        print("Training Linear SVM with C =", c, "this may take a moment...")

        # linear kernel
        modell = svm.SVC(kernel='linear', C=c)
        modell.fit(xtrain, ytrain)

        ypred = modell.predict(xtest)
        yprob = modell.decision_function(xtest)

        #Print results
        print("Linear Kernel, C =", c)
        print_metrics(ytest, ypred, yprob)

        print("Training RBF SVM with C =", c, "this takes a while...")

        # gaussian (rbf) kernel
        modelr = svm.SVC(kernel='rbf', C=c)
        modelr.fit(xtrain, ytrain)

        ypred = modelr.predict(xtest)
        yprob = modelr.decision_function(xtest)

        #Ptint Results
        print("RBF Kernel, C =", c)
        print_metrics(ytest, ypred, yprob)

    # Polynomial kernel
    for d in dlist:
        print("Training Polynomial SVM degree =", d)

        modelp = svm.SVC(kernel='poly', degree=d, C=1)
        modelp.fit(xtrain, ytrain)

        ypred = modelp.predict(xtest)
        yprob = modelp.decision_function(xtest)

        #Print Results
        print("Polynomial Kernel, degree =", d)
        print_metrics(ytest, ypred, yprob)


def task2_sigma(data):
    # trying different sigma values (spread of the gaussian)
    slist = [0.1, 0.5, 1, 2, 5]

    # target and features
    y = data["RainTomorrow"]
    x = data.drop(columns=["RainTomorrow"])

    # split data (same as before so results are fair)
    xtrain, xtest, ytrain, ytest = train_test_split(
        x, y, test_size=0.3, random_state=10
    )

    for s in slist:
        print("Training RBF with sigma =", s, "this may take a moment...")

        # convert sigma to gamma (this is how sklearn does it)
        g = 1 / (2 * (s ** 2))

        # make gaussian (rbf) model
        model = svm.SVC(kernel='rbf', gamma=g, C=1)

        # train model
        model.fit(xtrain, ytrain)

        # predictions
        ypred = model.predict(xtest)
        yprob = model.decision_function(xtest)

        # print results
        print("Sigma =", s)
        print("Gamma =", g)
        print_metrics(ytest, ypred, yprob)

        print("""\n Answer: \n The small σ values makes the decision boundary more complex and
              it leads to overfitting. The large σ values make the decision boundary smoother
              but it can ead to underfitting and lower accuracy \n """)


def task3(data):
    # same setup as before so results are fair
    y = data["RainTomorrow"]
    x = data.drop(columns=["RainTomorrow"])

    xtrain, xtest, ytrain, ytest = train_test_split(
        x, y, test_size=0.3, random_state=10
    )

    # try a few tree depths (controls how complex the tree is)
    dlist = [3, 5, 10, None]

    for d in dlist:
        # make model (None means no limit & can overfit)
        model = DecisionTreeClassifier(max_depth=d, random_state=10)

        # train it
        model.fit(xtrain, ytrain)

        # predictions
        ypred = model.predict(xtest)
        yprob = model.predict_proba(xtest)[:, 1]

        # print results
        print("Decision Tree depth =", d)
        print_metrics(ytest, ypred, yprob)


#Call funcs
task1(data)
task2(data)
task2_sigma(data)
task3(data)
print("All done ")
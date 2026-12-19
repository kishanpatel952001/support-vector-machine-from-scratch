"""
Support Vector Machine from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - standardize_features
import numpy as np

def standardize_features(x):
    # TODO: rescale each column of x to have mean 0 and std 1 (leave zero-std columns alone).
    x = x.astype(float)
    for col in x.T:
        mu = np.mean(col)
        sigma = np.std(col)
        if np.isclose(sigma,0):
            col[:] = col-mu
        else : 
            col[:] = (col-mu)/sigma
    return x

# Step 2 - initialize_parameters
import numpy as np

def initialize_parameters(n_features):
    """Return a dict with 'w' of shape (n_features,) and scalar 'b'."""
    # TODO: create starting weights and bias for a linear SVM

    return {'w': np.zeros(n_features), 'b' : 0}

# Step 3 - compute_scores
import numpy as np

def compute_scores(x, params):
    """Return raw linear scores x @ w + b, shape (n_samples,)."""
    # TODO: score each example as a linear function of the current weights and bias.
    w = params['w']
    b = params['b']

    w.reshape(-1,1)

    return x@w +b

# Step 4 - predict_from_scores
import numpy as np

def predict_from_scores(scores):
    # TODO: convert a 1-D array of raw scores into +1 / -1 class predictions.
    return np.where(scores<0,-1,1)

# Step 5 - hinge_loss_example
def hinge_loss_example(score, y):
    # TODO: return the hinge loss for a single example with raw score `score` and label y in {-1, +1}.
    l =1-score*y
    return np.where(l<0,0,l)

# Step 6 - svm_objective
def svm_objective(x, y, params, reg_lambda):
    # TODO: return mean hinge loss over the dataset plus reg_lambda * (w dot w)
    score = compute_scores(x,params)
    w = params['w']
    hinge_loss = np.mean(hinge_loss_example(score,y)) + reg_lambda*(w.T@w)

    return float(hinge_loss)

# Step 7 - compute_gradients
import numpy as np

def compute_gradients(x, y, params, reg_lambda):
    """Return {'dw': ndarray shape (n_features,), 'db': float} = gradient of svm_objective."""
    # TODO: compute the gradient of the SVM objective wrt params['w'] and params['b'].
    w = params['w']
    b = params['b']
    n = len(y)

    score = x@w +b
    x1 = x[y*score<1]
    y1 = y[y*score<1]

    dw = -(y1@x1)/n + 2* reg_lambda*w
    db = -np.sum(y1)/n

    return {'dw': dw , 'db': db}

# Step 8 - apply_update
def apply_update(params, grads, learning_rate):
    # TODO: return a new params dict after one gradient-descent step on 'w' and 'b'.
    w=params['w']
    b=params['b']
    dw=grads['dw']
    db = grads['db']
    return {'w': w-learning_rate*dw, 'b':b-learning_rate*db }

# Step 9 - train_svm
def train_svm(x, y, learning_rate, reg_lambda, n_epochs):
    # TODO: fit a linear SVM by repeatedly updating parameters over n_epochs passes.
    m,n = x.shape
    w = np.zeros(n)
    b=0
    n = len(y)

    def computescore(x,w,b):
        return x@w +b

    for i in range(n_epochs):
        score = computescore(x,w,b)
        x1 =x[score*y <1]
        y1 = y[score*y <1]

        dw = -(y1@x1)/n + 2*reg_lambda*w
        db = -np.sum(y1)/n

        w -= learning_rate*dw
        b -= learning_rate*db
    return {'w':w,'b':b}

# Step 10 - predict_labels
import numpy as np

def predict_labels(x, params):
    # TODO: return an array of {-1, +1} labels, one per row of x, using params['w'] and params['b'].
    return np.where(compute_scores(x,params)<0, -1,1)

# Step 11 - accuracy_score
import numpy as np

def accuracy_score(y_pred, y_true):
    # TODO: return the fraction of positions where y_pred equals y_true.
    return np.sum(np.where(y_pred==y_true,1,0))/len(y_true)


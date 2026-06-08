# -*- coding: utf-8 -*-
"""
FTBSVM-CKA: Fuzzy Twin Bounded Support Vector Machine with Centered Kernel Alignment
MFTBSVM-CKA: Modified Fuzzy Twin Bounded Support Vector Machine with Centered Kernel Alignment
Version: 1.0
Author: Princekumar Patel, Indira P. Tripathi 
Year: 2026
"""

import numpy as np
import pandas as pd
from collections import Counter
from itertools import combinations
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import minimize
from sklearn.cluster import MiniBatchKMeans
import warnings
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="MiniBatchKMeans is known to have a memory leak"
)


def TRAIN(X, y, Modified_Constraints=True, kernel_type='linear', c1=5.0, c2=2.0, gamma=0.5, 
                     rbf_sigma=1.5, coef0=1, degree=3, l_bfgs_tol=1e-6, verbose=False):
        
    if Modified_Constraints is True:
        Struc = MFTBSVM_CKA_TRAIN(X, y, kernel_type=kernel_type, c1=c1, c2=c2, gamma=gamma, 
                                rbf_sigma=rbf_sigma, coef0=coef0, degree=degree, l_bfgs_tol=l_bfgs_tol, verbose=verbose)
        
    else:
        Struc = FTBSVM_CKA_TRAIN(X, y, kernel_type=kernel_type, c1=c1, c2=c2, gamma=gamma, 
                                rbf_sigma=rbf_sigma, coef0=coef0, degree=degree, l_bfgs_tol=l_bfgs_tol, verbose=verbose)
        
    return Struc

def FTBSVM_CKA_TRAIN(X, y, kernel_type='linear', c1=5.0, c2=2.0, gamma=0.5, 
                     rbf_sigma=1.5, coef0=1, degree=3, l_bfgs_tol=1e-6, verbose=False):
    """
    Method:
        It's an normal FTBSVM with CKA with the concept of OneVsRest(OVR)/OneAgainstAll(OVA)
        approach.
    """  
    unique_labels = np.unique(y)
    S_train = membership_CKA(X, y, kernel_type=kernel_type, rbf_sigma=rbf_sigma,
                             gamma=gamma, coef0=coef0, degree=degree)
    # Preprocess data based on kernel type
    if kernel_type == 'linear':
        X_new_train = X
    elif kernel_type == 'linear1': 
        X_new_train = linear_kernel(X, X)     
    elif kernel_type == 'polynomial': 
        X_new_train = polynomial_kernel(X, X,gamma=gamma, coef0=coef0, degree=degree)
    elif kernel_type == 'rbf':
        X_new_train = rbf_kernel(X, X, rbf_sigma=rbf_sigma)
    # Combine transformed features and labels into train_data
    train_data = pd.DataFrame(X_new_train)
    train_data['Label'] = y
    train_data['Membership'] = S_train
    
    # Initialize dictionaries to store class-specific data
    A = {}  # Dictionary to store feature data for each class
    S = {}  # Dictionary to store membership values for each class
    E = {}  # Dictionary to store ones column vectors
    # Extract data for each class
    for label in unique_labels:
        class_data = train_data[train_data['Label'] == label]
        if class_data.empty:
            raise ValueError(f"Class {label} has no data points after filtering.")
        # Corrected indentation: Ensure values are always assigned
        A[label] = class_data.drop(columns=['Label', 'Membership']).values  # Feature matrix
        S[label] = class_data['Membership'].values  # Membership values
        E[label] = np.ones((A[label].shape[0], 1))  # Column vector of ones
   
    Sx = {label: np.hstack([S[l] for l in unique_labels if l in S and l != label]) for label in unique_labels}
    H = {label: np.hstack((A[label], E[label])) for label in unique_labels}
    L = {label: np.vstack([v for k, v in H.items() if k != label]) for label in unique_labels}
    
    alpha = {}
    #Coordinate Descent Strategy
    for index_H_main in range(1, len(unique_labels) + 1): 
        selected_label = unique_labels[index_H_main - 1]  
        # Select H_main and H_list based on index_H_main
        H_main = H[selected_label]
        L_mat = L[selected_label] 
    
        # Compute alpha dynamically using LCDS
        alpha[selected_label], _, _ = LCDS(H_main, L_mat, c1, c2 * Sx[selected_label], eps=0.001,
                                           max_iter=200, index_H_main= index_H_main)

    # Identity matrices for regularization
    I = {label: np.eye(H[label].shape[1])  for label in unique_labels}    
    u = {label: -np.linalg.pinv(np.dot(H[label].T, H[label]) + c1 * I[label]).dot(np.dot(L[label].T, alpha[label])) 
         for label in unique_labels}
        
    # Identity matrices for regularization
    w = {label: u[label][:-1] for label in unique_labels}
    b = {label: u[label][-1] for label in unique_labels}

    Struc = {
            'kernel_type':kernel_type, 'X_new_train': X_new_train, 
            'X_train':X, 'y_train':y, 'S_train':S_train,
            'train_data': train_data, 'unique_labels': unique_labels,
            'A': A, 'S':S, 'E':E, 'alpha':alpha,
            'u':u, 'w':w, 'b':b, 'c1':c1, 'c2':c2,
            'gamma':gamma, 'rbf_sigma':rbf_sigma, 
            'coef0':coef0, 'degree':degree
        }
    return Struc
        
def MFTBSVM_CKA_TRAIN(X, y, kernel_type='linear', c1=5.0, c2=2.0, gamma=0.5, 
                    rbf_sigma=1.5, coef0=1, degree=3, l_bfgs_tol=1e-6, verbose=False):

    """
    Method:
        It's an Modifide constraint FTBSVM with CKA, Use class-dependent constraints 
        with predefined constraint strength
    """
    unique_labels = np.unique(y)
    S_train = membership_CKA(X, y, kernel_type=kernel_type, rbf_sigma=rbf_sigma,
                             gamma=gamma, coef0=coef0, degree=degree)
    # Preprocess data based on kernel type
    if kernel_type == 'linear':
        X_new_train = X
    elif kernel_type == 'linear1': 
        X_new_train = linear_kernel(X, X)     
    elif kernel_type == 'polynomial': 
        X_new_train = polynomial_kernel(X, X,gamma=gamma, coef0=coef0, degree=degree)
    elif kernel_type == 'rbf':
        X_new_train = rbf_kernel(X, X, rbf_sigma=rbf_sigma)
    # Combine transformed features and labels into train_data
    train_data = pd.DataFrame(X_new_train)
    train_data['Label'] = y
    train_data['Membership'] = S_train
    
    # Initialize dictionaries to store class-specific data
    A = {}  # Dictionary to store feature data for each class
    S = {}  # Dictionary to store membership values for each class
    E = {}  # Dictionary to store ones column vectors
    
    # Extract data for each class
    for label in unique_labels:
        class_data = train_data[train_data['Label'] == label]
        
        if class_data.empty:
            raise ValueError(f"Class {label} has no data points after filtering.")
            
        # Corrected indentation: Ensure values are always assigned
        A[label] = class_data.drop(columns=['Label', 'Membership']).values  # Feature matrix
        S[label] = class_data['Membership'].values  # Membership values
        E[label] = np.ones((A[label].shape[0], 1))  # Column vector of ones
        
    # Compute membership stacks dynamically
    Sx = {label: np.hstack([S[l] for l in unique_labels if l in S and l != label]) for label in unique_labels}
   
    # Compute H matrices dynamically
    H = {label: np.hstack((A[label], E[label])) for label in unique_labels}    
    # Compute L matrices dynamically
    L = {
        label: np.vstack([
            (-1) ** (i < list(unique_labels).index(label)) * H[l]
            for i, l in enumerate(unique_labels) if l != label
            ])
        for label in unique_labels
        }

    
    alpha = {}
    for index_H_main in range(1, len(unique_labels) + 1):  
        selected_label = unique_labels[index_H_main - 1]  
        
        # Compute membership stacks dynamically
        Sx = {label: np.hstack([S[l] for l in unique_labels if l in S and l != label]) for label in unique_labels}
        # Compute H matrices dynamically
        H = {label: np.hstack((A[label], E[label])) for label in unique_labels}
        # Select H_main and H_list based on index_H_main
        H_main = H[selected_label]  # The chosen main class
        H_list = [H[l] for l in unique_labels if l != selected_label]  # All other classes
        
        # Compute alpha dynamically using LCDS
        alpha[selected_label], _, _ = MC_LCDS(H_main, H_list, c1, c2 * Sx[selected_label], eps=0.001,
                                           max_iter=200, index_H_main= index_H_main)
        
    # Identity matrices for regularization
    I = {label: np.eye(H[label].shape[1])  for label in unique_labels}
    u = {label: -np.linalg.pinv(np.dot(H[label].T, H[label]) + c1 * I[label]).dot(np.dot(L[label].T, alpha[label])) for label in unique_labels}
    w = {label: u[label][:-1] for label in unique_labels}
    b = {label: u[label][-1] for label in unique_labels}

    Struc = {
            'kernel_type':kernel_type, 'X_new_train': X_new_train, 
            'X_train':X, 'y_train':y, 'S_train':S_train,
            'train_data': train_data, 'unique_labels': unique_labels,
            'A': A, 'S':S, 'E':E, 'alpha':alpha,
            'u':u, 'w':w, 'b':b, 'c1':c1, 'c2':c2,
            'gamma':gamma, 'rbf_sigma':rbf_sigma, 
            'coef0':coef0, 'degree':degree
        }
    return Struc    
        
def PREDICT(X_test, Struc):
    kernel_type, rbf_sigma = Struc['kernel_type'], Struc['rbf_sigma']
    X_train, X_new_train = Struc['X_train'] , Struc['X_new_train']
    gamma, coef0, degree = Struc['gamma'], Struc['coef0'], Struc['degree']
    w, b = Struc['w'], Struc['b']
    unique_labels = Struc['unique_labels']
    # Preprocess data based on kernel type
    if kernel_type == 'linear':
        X_new_test = X_test
    elif kernel_type == 'linear1': 
        X_new_test = linear_kernel(X_test, X_train)    
    elif kernel_type == 'polynomial': 
        X_new_test = polynomial_kernel(X_test, X_train,gamma=gamma, coef0=coef0, degree=degree)
    elif kernel_type == 'rbf':
        X_new_test = rbf_kernel(X_test, X_train, rbf_sigma=rbf_sigma)
    y_pred = []
    # Handle linear case (without kernel)
    if kernel_type == 'linear' or kernel_type is None:
        for x in X_new_test:
            f = {}
            for label in unique_labels:
                norm_w = np.linalg.norm(w[label])
                if norm_w == 0:
                    f[label] = np.inf  # or a large number to avoid selecting it
                else:
                    f[label] = (np.dot(w[label], x) + b[label]) / norm_w
            
            # Predict label with minimum absolute distance
            min_label = min(f, key=lambda k: abs(f[k]))
            y_pred.append(min_label)
    
    # Handle nonlinear cases: linear1, polynomial, rbf
    elif kernel_type in ['linear1', 'polynomial', 'rbf']:
        norm_factor = {}
        for label in unique_labels:
            val = w[label].T @ X_new_train @ w[label]
            norm_factor[label] = np.sqrt(max(val, 1e-12))

        for x in X_new_test:
            f = {}
            for label in unique_labels:
                f[label] = (np.dot(w[label], x) + b[label]) / norm_factor[label]
            min_label = min(f, key=lambda k: abs(f[k]))
            y_pred.append(min_label)

    return np.asarray(y_pred)
        
def n_fold_crossvalidation(X, y, Modified_Constraints=True,  kernel_type='linear', cfold=10,
                            noise_rate=0, rbf_sigma=1.5, c1=1.0, c2=1.0, gamma=0.5,
                            coef0=1, degree=3, l_bfgs_tol=1e-6, verbose=False, random_state=4):
    """
    Perform 10-fold cross-validation using FTSVM_CKA_Train and FTSVM_CKA_Test.
    Parameters:
        X: Feature matrix (NumPy array)
        y: Label vector (NumPy array)
        noise_rate: Noise rate to add to training data
        kernel_type: Kernel type for FTSVM ('linear', 'polynomial', 'gaussian')
        gamma: Hyperparameter for Gaussian kernel
        rbf_sigma: Sigma value for RBF kernel
        c1, c2, c3, c4: Hyperparameters for FTSVM_CKA
    Returns:
        avg_accuracy: Average accuracy across the 10 folds
        std_deviation: Standard deviation of the accuracies across the 10 folds
    """
    kf = KFold(n_splits=cfold, shuffle=True, random_state=random_state)  # 10 folds
    accuracies = []
    all_reports  = []
    all_true = []
    all_pred = []
    unique_label = np.sort(np.unique(y))
    fold = 1
    for train_idx, val_idx in kf.split(X):
        # Split the dataset into training and validation sets for this fold
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        y_noisy_fold = add_noise(y_train_fold, noise_rate, unique_label, random_state=random_state)
    
        Struc = TRAIN(X_train_fold, y_noisy_fold, kernel_type=kernel_type, c1=c1, c2=c2, gamma=gamma, 
                                rbf_sigma=rbf_sigma, coef0=coef0, degree=degree, l_bfgs_tol=l_bfgs_tol, verbose=verbose)
        y_pred = PREDICT(X_val_fold, Struc)
        
        all_true.extend(y_val_fold)
        all_pred.extend(y_pred)
        
        # Calculate accuracy for this fold
        accuracy = accuracy_score(y_val_fold, y_pred)
        accuracies.append(accuracy)
        fold += 1
        
    # Calculate the average accuracy
    avg_accuracy = np.mean(accuracies)
    std_deviation = np.std(accuracies, ddof=1)  # Using ddof=1 for sample standard deviation
    
    return avg_accuracy*100, std_deviation*100
       
        
# Kernel Functions
def linear_kernel(x_i, x_j, **kwargs):
    return np.dot(x_i, x_j.T)
def polynomial_kernel(x_i, x_j, gamma=1, coef0=1, degree=3):
    weighted_dot = np.dot(x_i, x_j.T)
    return (gamma * weighted_dot + coef0) ** degree
def gaussian_kernel(x_i, x_j, gamma=1):
    diff = x_i - x_j
    dist = np.dot(diff, diff.T)
    return np.exp(-gamma * dist)
def rbf_kernel(u, v, rbf_sigma=1):
    if rbf_sigma is None or rbf_sigma == 0:
        raise ValueError("RBF sigma must be a positive scalar.")
    if not np.isscalar(rbf_sigma) or not isinstance(rbf_sigma, (int, float)):
        raise ValueError("RBF sigma must be a scalar.")
    u_norm = np.sum(u**2, axis=1).reshape(-1, 1)
    v_norm = np.sum(v**2, axis=1).reshape(1, -1)
    distance_sq = u_norm - 2 * np.dot(u, v.T) + v_norm
    kval = np.exp(-distance_sq / (2 * rbf_sigma**2))
    return kval     
# Weighted Kernel for CKA
def linear_kernel_w(x_i, x_j, P):
    return np.dot(np.dot(x_i, P), np.dot(P, x_j.T))
def polynomial_kernel_w(x_i, x_j, P, gamma=1, coef0=1, degree=3):
    weighted_dot = np.dot(np.dot(x_i, P), np.dot(P, x_j.T))
    return ((gamma * weighted_dot) + coef0) ** degree
def gaussian_kernel_w(x_i, x_j, P, gamma=1):
    diff = np.dot(x_i - x_j, P)
    dist = np.dot(diff, np.dot(P, diff.T))
    return np.exp(-gamma * dist)   
        
#Membership using IFCKA
def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    proportions = counts / len(y)
    return -np.sum(proportions * np.log2(proportions))
def information_gain(X, y, feature_index):
    feature_values = X[:, feature_index]
    unique_values = np.unique(feature_values)
    # Calculate the entropy of the original dataset
    original_entropy = entropy(y)
    # Calculate the weighted sum of entropies for the subsets
    weighted_entropy = 0
    for value in unique_values:
        subset_y = y[feature_values == value]
        weighted_entropy += (len(subset_y) / len(y)) * entropy(subset_y)
    # Information Gain = Original Entropy - Weighted Entropy
    return original_entropy - weighted_entropy
def center_kernel_matrix(K):
    n = K.shape[0]
    H = np.eye(n) - (1/n) * np.ones((n, n))
    return np.dot(np.dot(H, K), H)
def calculate_d_vector(K, y):
    d_vector = np.zeros(K.shape[0])
    for t in range(K.shape[0]):
        d_t = 0
        for i in range(K.shape[0]):
            if y[i] == y[t]:
                d_t += K[t, i]
            else:
                d_t -= K[t, i]
        d_vector[t] = d_t
    return d_vector
def Membership_function(d_vector):
    s_vector = np.zeros(d_vector.shape[0])
    d_max = np.max(d_vector)
    d_min = np.min(d_vector)
    for i in range(d_vector.shape[0]):
        s_t = (d_vector[i] - d_min) / (d_max - d_min + 1e-12)
        s_vector[i] = s_t
    return s_vector
def membership_CKA(X, y, kernel_type, rbf_sigma=1.5, gamma=0.5, coef0=1, degree=3):  
    """
    Compute membership values using the Centered Kernel Alignment (CKA)-based approach.

    Parameters:
    X           : ndarray -> Feature matrix (samples × features)
    y           : ndarray -> Class labels corresponding to samples
    kernel_type : str -> Type of kernel ('linear', 'linear1', 'rbf', or 'polynomial')
    rbf_sigma   : float -> Sigma parameter for RBF kernel (default: 1.5)
    gamma       : float -> Kernel coefficient for RBF and polynomial kernels (default: 0.5)
    coef0       : float -> Independent term in polynomial kernel (default: 1)
    degree      : int -> Degree of polynomial kernel (default: 3)

    Returns:
    s_t         : ndarray -> Membership values computed from the CKA-based distance vector

    Description:
    1. Computes Information Gain for each feature and constructs a diagonal
       feature-weight matrix.
    2. Generates a weighted kernel matrix using the selected kernel function.
    3. Centers the kernel matrix in feature space.
    4. Calculates the distance vector (d_t) based on class labels.
    5. Converts distances into membership values using the membership function.
    6. Returns the computed membership values for all samples.
    """
    info_gain = np.array([information_gain(X, y, i) for i in range(X.shape[1])])
    P = np.diag(info_gain)  

    kernel_matrix = np.zeros((X.shape[0], X.shape[0]))
    for i in range(X.shape[0]):
        for j in range(X.shape[0]):
            if kernel_type == 'rbf':
                kernel_matrix[i, j] = gaussian_kernel_w(X[i], X[j], P, gamma=gamma)
            elif kernel_type == 'polynomial':
                kernel_matrix[i, j] = polynomial_kernel_w(X[i], X[j], P, gamma=gamma, coef0=coef0, degree=degree)
            elif kernel_type in ['linear', 'linear1']:
                kernel_matrix[i, j] = linear_kernel_w(X[i], X[j], P)

    K_centered = center_kernel_matrix(kernel_matrix)

    d_t = calculate_d_vector(K_centered, y)
    s_t = Membership_function(d_t)

    df_X = pd.DataFrame(X, columns=[f'Feature{i+1}' for i in range(X.shape[1])])
    df_y = pd.Series(y, name='Label')
    df_s_t = pd.Series(s_t, name='Membership')
    Data_new = pd.concat([df_X, df_y, df_s_t], axis=1)
    return s_t

# Solvers
def LCDS(H_main, L, c1, S2, eps=0.001, max_iter=200, index_H_main=1): 
    """
    Generalized LCDS function to handle any number of classes.
    
    Parameters:
    H       : ndarray -> Feature matrix of the target class
    *others : list of ndarrays -> Feature matrices of all other classes
    c1      : float -> Regularization parameter
    S2      : ndarray -> Membership values
    eps     : float -> Tolerance for stopping criteria (default: 0.001)
    max_iter: int -> Maximum iterations (default: 200)
    index_H_main: int -> Index where '0' should be inserted (1-based index)
    
    Returns:
    R       : ndarray -> Computed R values
    objective_term : ndarray -> Constructed objective term
    """
    columnH = H_main.shape[1]   # Number of columns in H (feature dimension)
    l = L.shape[0]
    E = np.eye(columnH)
    E[-1,-1] = 0
    
    # Solve for R_bar
    R_bar = np.linalg.solve(H_main.T @ H_main + c1 * E, L.T)
    R = np.array([L[i, :] @ R_bar[:, i] for i in range(l)])
    
    X_new = np.arange(l)  #[0 1 2 3 ... l-1]
    X_old = np.arange(l)

    alpha = np.zeros(l)       
    alpha_old = np.zeros(l)  
    v = np.zeros(columnH)     

    PGmax_old = float('inf')  
    PGmin_old = float('-inf')  

    iter = 0
    while iter < max_iter:  
        PGmax_new = float('-inf')  
        PGmin_new = float('inf')  

        np.random.shuffle(X_old)  
        
        for i in X_old:
            pg = -L[i, :] @ v - 1 
            PG = 0

            if alpha[i] == 0:
                if pg > PGmax_old:
                    X_new = X_new[X_new != i]
                    continue
                elif pg < 0:
                    PG = pg
            elif alpha[i] == S2[i]:
                if pg < PGmin_old:
                    X_new = X_new[X_new != i]
                    continue
                elif pg > 0:
                    PG = pg
            else:
                PG = pg

            PGmax_new = max(PGmax_new, PG)
            PGmin_new = min(PGmin_new, PG)

            if abs(PG) > 1.0e-12:     
                alpha_old[i] = alpha[i]
                alpha[i] = min(max(alpha[i] - pg / R[i], 0.0), S2[i])
                v -= R_bar[:, i] * (alpha[i] - alpha_old[i])
        X_old = X_new.copy()
        iter += 1
        if PGmax_new - PGmin_new <= eps:
            if len(X_old) == l:  
                break  
            else:  
                X_old = np.arange(l)  
                X_new = np.arange(l)
                PGmax_old = float('inf')  
                PGmin_old = float('-inf')
        PGmax_old = max(PGmax_old, PGmax_new) if PGmax_new > 0 else float('inf')
        PGmin_old = min(PGmin_old, PGmin_new) if PGmin_new < 0 else float('-inf')
    return alpha, v, iter
def MC_LCDS(H_main, H_list, c1, S2, eps=0.001, max_iter=200, index_H_main=1): 
    """
    Generalized LCDS function to handle any number of classes.
    
    Parameters:
    H       : ndarray -> Feature matrix of the target class
    *others : list of ndarrays -> Feature matrices of all other classes
    c1      : float -> Regularization parameter
    S2      : ndarray -> Membership values
    eps     : float -> Tolerance for stopping criteria (default: 0.001)
    max_iter: int -> Maximum iterations (default: 200)
    index_H_main: int -> Index where '0' should be inserted (1-based index)
    
    Returns:
    R       : ndarray -> Computed R values
    objective_term : ndarray -> Constructed objective term
    """

    columnH = H_main.shape[1]
    row_counts = [other.shape[0] for other in H_list]
    row_counts.insert(index_H_main - 1, 0)
    Z = np.vstack(H_list)
    total = Z.shape[0]
    E = np.eye(columnH)
    E[-1, -1] = 0

    # Solve for R_bar
    R_bar = np.linalg.solve(H_main.T @ H_main + c1 * E, Z.T)
    R = np.array([Z[i, :] @ R_bar[:, i] for i in range(total)])
    
    # Compute weight factors inline
    index = index_H_main - 1
    num_classes = len(row_counts) 
    weight_factors = np.array([abs(i - index) for i in range(num_classes)])
    # Construct the objective term dynamically
    objective_term = np.concatenate([w * np.ones(rc) for w, rc in zip(weight_factors, row_counts)]) 

    X_new = np.arange(total)  #[0 1 2 3 ... l-1]
    X_old = np.arange(total)

    alpha = np.zeros(total)       
    alpha_old = np.zeros(total)  
    v = np.zeros(columnH)     

    PGmax_old = float('inf')  
    PGmin_old = float('-inf')  

    iter = 0
    while iter < max_iter:  
        PGmax_new = float('-inf')  
        PGmin_new = float('inf')  

        np.random.shuffle(X_old)  
        
        for i in X_old:
            pg = -Z[i, :] @ v - objective_term[i]  # Updated gradient term
            PG = 0

            if alpha[i] == 0:
                if pg > PGmax_old:
                    X_new = X_new[X_new != i]
                    continue
                elif pg < 0:
                    PG = pg
            elif alpha[i] == S2[i]:
                if pg < PGmin_old:
                    X_new = X_new[X_new != i]
                    continue
                elif pg > 0:
                    PG = pg
            else:
                PG = pg

            PGmax_new = max(PGmax_new, PG)
            PGmin_new = min(PGmin_new, PG)

            if abs(PG) > 1.0e-12:     
                alpha_old[i] = alpha[i]
                alpha[i] = min(max(alpha[i] - pg / R[i], 0.0), S2[i])
                v -= R_bar[:, i] * (alpha[i] - alpha_old[i])
        
        X_old = X_new.copy()
        iter += 1

        if PGmax_new - PGmin_new <= eps:
            if len(X_old) == total:  
                break  
            else:  
                X_old = np.arange(total)  
                X_new = np.arange(total)
                PGmax_old = float('inf')  
                PGmin_old = float('-inf')

        PGmax_old = max(PGmax_old, PGmax_new) if PGmax_new > 0 else float('inf')
        PGmin_old = min(PGmin_old, PGmin_new) if PGmin_new < 0 else float('-inf')

    return alpha, v, iter
def LBFGSB(H_main, L, c1, S2, Rvec, C_upper=None, eps_reg=1e-8,
                       tol=1e-6, maxiter=200, verbose=False):
    """
    Solve the dual problem for one one-vs-rest classifier using L-BFGS-B.

    Problem (max form from paper):
        max_a  a^T q - 1/2 a^T Hmat a
        s.t. 0 <= a <= C_upper

    Converted to minimization (for L-BFGS-B):
        minimize f(a) = 1/2 a^T Hmat a - q^T a

    Inputs:
        H_main : ndarray, shape (m_main, d)  -- the 'main' class H matrix [cA e1]
        L      : ndarray, shape (l, d)       -- stacked H matrices of "other classes" (F in paper)
        c1     : float                       -- regularization for (H_main^T H_main + c1*E)
        S2     : ndarray, shape (l,)         -- membership scores for the L rows (used outside; kept for API)
        Rvec   : ndarray, shape (l,)         -- rB-like term in q (radius vector for other-class granular-balls)
        C_upper: ndarray or float or None    -- upper bound(s) for alpha; if None, uses 1.0
        eps_reg: float                       -- tiny ridge to ensure invertibility
        tol    : float                       -- L-BFGS-B tolerance (ftol)
        maxiter: int                         -- max iterations for L-BFGS-B
        verbose: bool                        -- print solver status

    Returns:
        alpha_opt : ndarray, shape (l,)
        info      : dict with keys 'success', 'status', 'nit', 'fun'
    """
    # Validate shapes
    l, d = L.shape
    cols = H_main.shape[1]
    if d != cols:
        raise ValueError("Dimension mismatch: rows of L must have same number of columns as H_main")

    # Build E_reg: identity but do NOT regularize the bias term (last column)
    E_reg = np.eye(cols)
    E_reg[-1, -1] = 0.0

    # Compute inverse: (H_main^T H_main + c1 * E_reg)^{-1}
    A = H_main.T @ H_main + c1 * E_reg
    # safeguard
    A += eps_reg * np.eye(A.shape[0])
    invA = np.linalg.inv(A)

    # Build Hmat = L @ invA @ L.T  (size l x l, symmetric)
    Hmat = L @ (invA @ L.T)

    # Build q = ones(l) + Rvec  (paper uses e + rB)
    q = np.ones(l, dtype=float) + np.asarray(Rvec, dtype=float)

    # Objective and gradient (for minimization)
    def obj_and_grad(alpha):
        # alpha is length l
        # f = 0.5 * alpha^T H alpha - q^T alpha
        Ha = Hmat.dot(alpha)
        f = 0.5 * alpha.dot(Ha) - q.dot(alpha)
        g = Ha - q
        return f, g

    # Bounds: 0 <= alpha_i <= C_upper_i
    if C_upper is None:
        C_upper = np.ones(l, dtype=float)
    else:
        C_upper = np.asarray(C_upper, dtype=float)
        if C_upper.size == 1:
            C_upper = np.full(l, C_upper.item(), dtype=float)
        if C_upper.shape[0] != l:
            raise ValueError("C_upper must be scalar or have shape (l,)")

    bounds = [(0.0, float(C_upper[i])) for i in range(l)]

    # Initial guess
    x0 = np.zeros(l, dtype=float)

    # Wrapper for scipy (needs separate functions)
    def fun(alpha):
        f, _ = obj_and_grad(alpha)
        return f

    def jac(alpha):
        _, g = obj_and_grad(alpha)
        return g

    opts = {'maxiter': maxiter, 'ftol': tol}
    res = minimize(fun, x0, method='L-BFGS-B', jac=jac, bounds=bounds, options=opts)

    if verbose:
        print("L-BFGS-B success:", res.success, "nit:", res.nit, "fun:", res.fun)

    alpha_opt = res.x
    info = {'success': res.success, 'status': res.status, 'nit': res.nit, 'fun': res.fun}
    return alpha_opt, info
def Primal_eigen(H_main, L_mat, S_main, S_rest, c1, c2):
    """
    Primal Eigen-based solver for OVR Intuitionistic Fuzzy TWSVM
    Parameters
    ----------
    H_main : ndarray (m1 × d)
        H matrix of target class (A | e)
    L_mat : ndarray (m2 × d)
        L matrix of other classes stacked
    S_main : ndarray (m1,)
        Membership of target class samples
    S_rest : ndarray (m2,)
        Membership of rest class samples
    c1, c2 : float
        Regularization parameters
    Returns
    -------
    u : ndarray (d,)
        Combined weight + bias vector
    """
    # Apply membership weighting (like your fit() method)
    H1 = H_main * np.sqrt(S_main[:, np.newaxis])
    H2 = L_mat * np.sqrt(S_rest[:, np.newaxis])
    # Identity matrices
    I1 = np.eye(H1.shape[1])
    I2 = np.eye(H2.shape[1])
    # First hyperplane (for class vs rest)
    inv1 = np.linalg.pinv(H1.T @ H1 + c1 * I1)
    G1 = H2 @ inv1 @ H1.T
    G1 = G1 @ G1.T

    # Smallest eigenvector
    eigvals, eigvecs = np.linalg.eigh(G1)
    v = eigvecs[:, 0]
    # Compute u
    u = -inv1 @ (H2.T @ (G1 @ v))
    return u


#Label Noise
def add_noise(y, noise_rate, unique_labels, random_state=4):
    n = len(y)
    if random_state is not None:
        np.random.seed(random_state)
    
    noise_count = int(n * noise_rate)  # Number of labels to be changed
    indices = np.random.choice(range(n), size=noise_count, replace=False)  # Random indices to change
    y_noisy = y.copy()
    
    for idx in indices:
        original_label = y_noisy[idx]
        possible_labels = [label for label in unique_labels if label != original_label]  # Exclude current label
        y_noisy[idx] = np.random.choice(possible_labels)  # Assign a new random label
    
    return y_noisy

#Pre-calculated values of rbf_sigma
def rbfsigma(dataset_name):
    if dataset_name == "DataUCI/iris.xlsx":
        return 1.75
    elif dataset_name == "DataUCI/wine.xlsx":
        return 3.5
    elif dataset_name == "DataUCI/glass.xlsx":
        return 2.5
    elif dataset_name == "DataUCI/dermatology.xlsx":
        return 5.7
    elif dataset_name == "DataUCI/soybean.xlsx":
        return 4.7
    elif dataset_name == "DataUCI/TAESS.xlsx":
        return 2.1
    elif dataset_name == "DataUCI/balance.xlsx":
        return 1.9
    elif dataset_name == "DataUCI/BreastTissue.xlsx":
        return 2.4
    elif dataset_name == "DataUCI/seeds_dataset.xlsx":
        return 2.2
    elif dataset_name == "DataUCI/image.xlsx":
        return 3.7
    elif dataset_name == "DataUCI/car.xlsx":
        return 2.4
    elif dataset_name == "DataUCI/hayes_roth.xlsx":
        return 2.1
    elif dataset_name == "DataUCI/ecoli.xlsx":
        return 2.3
    elif dataset_name == "DataUCI/zoo.xlsx":
        return 4.1
    elif dataset_name == "DataUCI/splice.xlsx":
        return 7.7
    elif dataset_name == "DataUCI/Dry_Bean.xlsx" :
        return 3.3
    elif dataset_name == "DataUCI/page_blocks.xlsx":
        return 1.51
    elif dataset_name == "DataUCI/Student.xlsx":
        return 5.36
    else:
        return None  # or a default value








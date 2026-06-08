# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import time
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from FTBSVM_CKA import n_fold_crossvalidation, rbfsigma

# =============================================================================
# Load Dataset
# =============================================================================

dataset = "DataUCI/iris.xlsx"
print(f"Dataset: {dataset}")
df = pd.read_excel(dataset)

X = df.iloc[:, :-1].to_numpy()
y = df.iloc[:, -1].to_numpy()

# =============================================================================
# Data Scaling
# =============================================================================
ss = StandardScaler()
X = ss.fit_transform(X)

# =============================================================================
# Parameters
# =============================================================================
Modified_Constraints = True
kernel_type = 'linear'      # 'linear', 'polynomial', 'rbf'
noise_rate = 0.0
c1 = 1        #[.015625,.03125,.0625,.125,.25,.5,1,2,4,8,16,32,64,128,256]
c2 = 32

# RBF parameters
#median_sigma = np.median(cdist(X, X, 'euclidean'))
#rbf_sigma = round(median_sigma / np.sqrt(2), 2)
rbf_sigma = rbfsigma(dataset)
gamma = 1
coef0 = 1
degree = 3

# =============================================================================
# Cross Validation
# =============================================================================
start_time = time.time()

average_accuracy, std_deviation = n_fold_crossvalidation(
    X, y, Modified_Constraints=Modified_Constraints, kernel_type=kernel_type,
    cfold=10, noise_rate=noise_rate, rbf_sigma=rbf_sigma, c1=c1, c2=c2,
    gamma=gamma, coef0=coef0, degree=degree, l_bfgs_tol=1e-6,
    verbose=False, random_state=4)

elapsed_time = time.time() - start_time

# =============================================================================
# Results
# =============================================================================

print("\n===== Results =====")
print(f"Kernel Type      : {kernel_type}")
print(f"C1               : {c1}")
print(f"C2               : {c2}")
print(f"RBF Sigma        : {rbf_sigma}")
print(f"Gamma            : {gamma}")
print(f"Noise Rate (%)   : {noise_rate * 100}")
print(f"Accuracy (%)     : {average_accuracy:.2f}")
print(f"Std Deviation    : {std_deviation:.2f}")
print(f"Execution Time   : {elapsed_time:.4f} sec")
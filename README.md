# FTBSVM-CKA and MFTBSVM-CKA

Python implementation of the **Fuzzy Twin Bounded Support Vector Machine with Cenetered Kernel Alignment (FTBSVM-CKA)** and its **Modified Constraint version (MFTBSVM-CKA)**.

This repository accompanies the research work introducing a novel fuzzy membership assignment strategy based on Information Gain and Centered Kernel Alignment (CKA) within the Twin Bounded Support Vector Machine framework.

---

## Overview

The proposed framework combines:

* Twin Bounded Support Vector Machine (TBSVM)
* Fuzzy Membership Learning
* Information Gain based Feature Weighting
* Centered Kernel Alignment (CKA)
* Modified Constraint Optimization (MFTBSVM-CKA)

Two variants are implemented:

### FTBSVM-CKA
The standard formulation using fuzzy memberships generated through the proposed CKA-based weighting strategy.

### MFTBSVM-CKA
A modified constraint formulation of FTBSVM-CKA designed to improve class separation and robustness by altering the optimization constraints.

The desired model can be selected through the parameter:

```python
Modified_Constraints = False   # FTBSVM-CKA
Modified_Constraints = True    # MFTBSVM-CKA
```

---
## Repository Structure

```text
FTBSVM-CKA/
│
├── Code & Data/
│   ├── FTBSVM_CKA.py
│   ├── Crossvalidation_Demo.py
│   ├── DataUCI/
│   │   └── (benchmark datasets)
│   └── __pycache__/
│
├── README.md
├── LICENSE
├── .gitignore
└── .gitattributes
```

### Main Files

| File                    | Description                                            |
| ----------------------- | ------------------------------------------------------ |
| FTBSVM_CKA.py           | Core implementation of FTBSVM-CKA and MFTBSVM-CKA      |
| Crossvalidation_Demo.py | Example script for performing 10-fold cross-validation |
| DataUCI/                | Benchmark datasets used for evaluation                 |

---

## Requirements

Python 3.9+

Install dependencies:
```bash
pip install numpy pandas scipy scikit-learn openpyxl
```

---

## Dataset Format
Datasets should be provided in Excel format (`.xlsx`).

Example:

| Feature1 | Feature2 | Feature3 | Class |
| -------- | -------- | -------- | ----- |
| 5.1      | 3.5      | 1.4      | 0     |
| 4.9      | 3.0      | 1.4      | 0     |
| 6.3      | 3.3      | 6.0      | 2     |

* Rows represent samples.
* Columns represent features.
* The last column must contain class labels.

---

## Running Cross Validation

Example usage:

```python
import pandas as pd
from FTBSVM_CKA import n_fold_crossvalidation

df = pd.read_excel("dataset.xlsx")

X = df.iloc[:, :-1].to_numpy()
y = df.iloc[:, -1].to_numpy()

average_accuracy, std_deviation = n_fold_crossvalidation(
    X,
    y,
    Modified_Constraints=False,
    kernel_type='rbf',
    cfold=10,
    noise_rate=0,
    rbf_sigma=1.5,
    c1=1,
    c2=1,
    gamma=1,
    coef0=1,
    degree=3,
    l_bfgs_tol=1e-6,
    verbose=False,
    random_state=4
)

print("Accuracy:", average_accuracy)
print("Std:", std_deviation)
```
 
---

## FTBSVM-CKA vs MFTBSVM-CKA

### FTBSVM-CKA

```python
average_accuracy, std_deviation = n_fold_crossvalidation(
    X,
    y,
    Modified_Constraints=False,
    kernel_type='rbf'
)
```

### MFTBSVM-CKA

```python
average_accuracy, std_deviation = n_fold_crossvalidation(
    X,
    y,
    Modified_Constraints=True,
    kernel_type='rbf'
)
```

The parameter `Modified_Constraints` controls which optimization model is used:

| Value | Model       |
| ----- | ----------- |
| False | FTBSVM-CKA  |
| True  | MFTBSVM-CKA |

---

## Important Parameters

| Parameter            | Description                                   |
| -------------------- | --------------------------------------------- |
| Modified_Constraints | Select FTBSVM-CKA or MFTBSVM-CKA              |
| kernel_type          | 'linear', 'polynomial', or 'rbf'              |
| c1                   | Regularization parameter                      |
| c2                   | Penalty parameter                             |
| gamma                | Kernel coefficient                            |
| rbf_sigma            | Width of RBF kernel                           |
| degree               | Degree of polynomial kernel                   |
| cfold                | Number of folds for cross-validation          |
| random_state         | Random seed for fold generation               |

---

## Supported Kernels

### Linear Kernel

```python
kernel_type='linear'
```

### Polynomial Kernel

```python
kernel_type='polynomial'
```

### RBF Kernel

```python
kernel_type='rbf'
```


---
## License
This project is distributed under the MIT License.
---

## Author
Prince Patel, Indira P. Tripathi
Department of Mathematics
Sardar Vallabhbhai National Institute of technology,
Surat, Gujarat, India.

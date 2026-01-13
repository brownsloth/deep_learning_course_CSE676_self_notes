**Table of Contents**

1. **What linear algebra studies**: linear equations, linear transformations, hyperplanes
2. **Geometry by dimension**: 0-D space, 1-D space, 2-D space, 3-D space, n-D space
3. **Why this matters in ML**: linear transformations, feature vectors, model pipelines
4. **Fundamental objects**: scalars, vectors, matrices, tensors
5. **Tensors in NumPy (shape intuition)**: ndim, shape, 0-D tensor, 1-D tensor, 2-D tensor, 3-D+ tensors
6. **Transpose**: matrix transpose, diagonal flip, (A^T)
7. **Dot product**: inner product, vector similarity, alignment
8. **Broadcasting**: shape compatibility, implicit replication, elementwise operations
9. **Linear classifier**: (y = Wx + b), weights, bias, linear transformation
10. **Real ML example (recommendation systems)**: user vectors, item vectors, dot-product scoring
11. **Solving linear systems**: (Ax = b), closed-form solution
12. **Methods to find solutions**: matrix inversion, Gaussian elimination, back substitution
13. **Number of solutions**: no solution, unique solution, infinite solutions, linear combinations
14. **Column-space interpretation**: column span, feasibility of (b)
15. **Conditions for a solution to (Ax=b)**: overdetermined systems, underdetermined systems, square matrices
16. **Singular vs non-singular matrices**: invertibility, linear independence
17. **What comes next (Part 2 preview)**: eigen-decomposition, SVD, PCA

====

## 1. What linear algebra studies

* Linear algebra = math of **linear equations / linear transformations**
* General form

  * Equation: (\sum_i a_i x_i = b)
  * Vector form: (a^T x = b)
* Geometric meaning

  * Defines a **hyperplane** in (\mathbb{R}^n)
  * Dimension depends on length of (x)

---

## 2. Geometry by dimension

* **0-D space**

  * Equation: (1 = 1)
  * Object: a single point
* **1-D space**

  * Equation: (a x = b)
  * Object: a point on a line
* **2-D space**

  * Equation: (a x_1 + b x_2 = c)
  * Object: a line in a plane
* **3-D space**

  * Equation: (a x_1 + b x_2 + c x_3 = d)
  * Object: a plane
* **n-D space**

  * Equation: (a^T x = b)
  * Object: a hyperplane

---

## 3. Why this matters in ML

* ML models = **stack of linear transformations + non-linearities**
* Core idea

  * Input vector → linear transform → output vector
* Example

  * (x \rightarrow Wx + b \rightarrow \text{activation} \rightarrow \dots)

---

## 4. Fundamental objects

* **Scalars**

  * Single number
  * Example: (5)
* **Vectors**

  * 1-D array (column by default)
  * Notation: (x = [x_1, x_2, \dots]^T)
* **Matrices**

  * 2-D array
  * (A_i): (i)-th row
  * (A_{:j}): (j)-th column
* **Tensors**

  * Generalization to higher dimensions

---

## 5. Tensors in NumPy (shape intuition)

* **0-D tensor (scalar)**

  * `np.array(23)`
  * `ndim = 0`, `shape = ()`
* **1-D tensor (vector)**

  * `np.array([1, 2])`
  * `ndim = 1`, `shape = (2,)`
* **2-D tensor (matrix)**

  * `np.array([[1, 2], [3, 4]])`
  * `ndim = 2`, `shape = (2, 2)`
* **3-D tensor**

  * `np.array([[[1,2],[3,4]], [[5,6],[7,8]]])`
  * `ndim = 3`, `shape = (2, 2, 2)`
* **4-D+ tensors**

  * Arrays of same-shaped lower-D tensors

---

## 6. Transpose

* Definition

  * Flip matrix around diagonal
* Formula

  * ( (A^T)*{ij} = A*{ji} )
* NumPy

  * `A.T`

---

## 7. Dot product

* Vector dot product

  * Formula: (x^T y = \sum_i x_i y_i)
* Geometric meaning

  * Measures alignment / similarity
* NumPy

  * `np.dot(x, y)`
  * `x @ y`

---

## 8. Broadcasting (important for ML code)

* Rule

  * Smaller tensor can operate with larger one **if it can be replicated along missing dimensions**
* Conceptual view

  * NumPy **logically expands**, does not physically copy
* Example

  * Shapes `(n, d) + (d,) → (n, d)`
* NumPy

  ```python
  X = np.random.randn(100, 10)
  b = np.random.randn(10)
  Y = X + b
  ```

---

## 9. Linear classifier

* Model

  * (y = Wx + b)
* Interpretation

  * Linear transformation of input
* Dimensions

  * (W \in \mathbb{R}^{n \times n})
  * (x \in \mathbb{R}^{n \times 1})
  * (b \in \mathbb{R}^{n \times 1})
* Each row of (W)

  * One linear equation
  * Produces one output dimension

---

## 10. Real ML example (recommendation systems)

* Representations

  * User vector: (u \in \mathbb{R}^d)
  * Item vector: (v \in \mathbb{R}^d)
* Score computation

  * ( \text{score} = u^T v )
* Interpretation

  * Dot product = how well user and item align
* NumPy

  ```python
  score = user_vec @ item_vec
  ```

---

## 11. Solving linear systems

* System

  * (Ax = b)
* Closed-form solution

  * (x = A^{-1} b) (only if inverse exists)

---

## 12. Methods to find solutions

* **Matrix inversion**

  * Requires square, non-singular matrix
* **Gaussian elimination**

  * Augmented matrix: ((A | b))
  * Row operations → identity matrix
* **Back substitution**

  * Solve variables step by step

---

## 13. Number of solutions

* Possible cases

  * No solution
  * Exactly one solution
  * Infinitely many solutions
* Property

  * If (x) and (y) are solutions
  * Any linear combination is also a solution
  * (\alpha x + (1-\alpha) y)

---

## 14. Column-space interpretation

* Rewrite

  * (Ax = b = A_1 x_1 + A_2 x_2 + \dots + A_n x_n)
* Key question

  * Is (b) in the **span of columns of (A)**?

---

## 15. Conditions for solutions (A is (m \times n))

* **General requirement**

  * Column space of (A) must span (\mathbb{R}^m)
* **Case: (m > n)**

  * Columns cannot span (\mathbb{R}^m)
  * No solution (even if independent)
* **Case: (m < n)**

  * If ≥ (m) columns are linearly independent
  * Solution exists (possibly infinite)
* **Case: (m = n)**

  * Solution exists ⇔ columns are linearly independent

---

## 16. Singular vs non-singular matrices

* **Non-singular (invertible)**

  * Square matrix
  * All columns linearly independent
  * Unique solution
* **Singular or non-square**

  * No inverse
  * Need other tools

---

## 17. What comes next (Part 2 preview)

* Eigen-decomposition
* Singular Value Decomposition (SVD)
* PCA
* Why they matter

  * Dimensionality reduction
  * Stability
  * Approximate solutions
  * Modern ML foundations

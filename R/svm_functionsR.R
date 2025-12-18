#' @import microbenchmark
#' @importFrom Rcpp evalCpp
#' @importFrom stats rnorm rgamma
#' @useDynLib SA24204164
#' # 以下是vignettes中用到的R包声明
#' @import knitr
#' @import ggplot2
#' @import dplyr
#' @import tidyr
#' @import VGAM
#' @import boot
#' @import cluster
#' @import forecast
#' @import tseries
#' @import moments
#' @import rbenchmark
#' @import reshape2
#' @import patchwork
#' @import GGally
#' @import gridExtra
#' @import DAAG

# 以下是vignettes中用到的来自stats包的函数
#' @importFrom stats runif rbeta rexp rchisq rbinom rcauchy qexp ppoints
#' @importFrom stats qnorm qt qchisq pnorm pt pchisq pexp pbeta dbeta
#' @importFrom stats dnorm dgamma dexp dchisq dunif dcauchy density sd
#' @importFrom stats var cor cov prcomp lm t.test shapiro.test ks.test
#' @importFrom stats acf pacf arima.sim predict residuals qqnorm qqline
#' @importFrom stats hist

# 以下是vignettes中用到的来自graphics包的函数
#' @importFrom graphics plot par lines abline grid legend text boxplot
#' @importFrom graphics barplot polygon

# 以下是vignettes中用到的来自base包的函数
#' @importFrom base mean sum sqrt abs round format.pval log exp gamma beta
#' @importFrom base cumsum diff sign which.max which sort rank sample
#' @importFrom base replicate seq rep matrix data.frame list c colMeans
#' @importFrom base rowMeans apply sapply lapply t as.data.frame as.matrix
#' @importFrom base as.numeric as.character factor table prop.table nrow
#' @importFrom base ncol length dim names colnames rownames str summary
#' @importFrom base print cat paste paste0 sprintf sub gsub grepl ifelse
#' @importFrom base stop warning message set.seed Sys.time proc.time
#' @importFrom base library require source system.time

# 以下是vignettes中用到的来自其他包的特定函数
#' @importFrom knitr kable
#' @importFrom boot boot boot.ci
#' @importFrom forecast auto.arima forecast
#' @importFrom tseries adf.test
#' @importFrom moments skewness kurtosis
#' @importFrom rbenchmark benchmark
#' @importFrom cluster clusGap silhouette
#' @importFrom VGAM qpareto
#' @importFrom DAAG ironslag
NULL

#' Simple SVM Training Function (R Implementation)
#' 
#' @description Trains a simple linear SVM using gradient descent (Pure R)
#' @param X A numeric matrix of features (n x p)
#' @param y A numeric vector of labels (-1 or 1)
#' @param C Regularization parameter (default: 1)
#' @param learning_rate Learning rate for gradient descent (default: 0.001)
#' @param max_iter Maximum number of iterations (default: 1000)
#' @param tol Convergence tolerance (default: 1e-4)
#' @return A list containing:
#' \itemize{
#'   \item weights: The learned weight vector
#'   \item bias: The learned bias term
#'   \item iterations: Number of iterations performed
#' }
#' @export
#' @examples
#' # Generate sample data
#' set.seed(123)
#' X <- matrix(rnorm(100), ncol = 2)
#' y <- ifelse(X[,1] + X[,2] > 0, 1, -1)
#' 
#' # Train SVM
#' model <- svm_fit_r(X, y, C = 1, learning_rate = 0.001, max_iter = 1000)
svm_fit_r <- function(X, y, C = 1, learning_rate = 0.001, max_iter = 1000, tol = 1e-4) {
  # Input validation
  if (!is.matrix(X)) stop("X must be a matrix")
  if (!is.numeric(y)) stop("y must be numeric")
  if (length(y) != nrow(X)) stop("X and y must have same number of observations")
  
  # Ensure y is -1 or 1
  y <- ifelse(y > 0, 1, -1)
  
  # Initialize weights and bias
  n_features <- ncol(X)
  w <- rep(0, n_features)
  b <- 0
  
  n_samples <- nrow(X)
  
  # Gradient descent
  for (iter in 1:max_iter) {
    total_grad_w <- rep(0, n_features)
    total_grad_b <- 0
    
    for (i in 1:n_samples) {
      margin <- y[i] * (sum(w * X[i,]) + b)
      
      if (margin >= 1) {
        grad_w <- w
        grad_b <- 0
      } else {
        grad_w <- w - C * n_samples * y[i] * X[i,]
        grad_b <- -C * n_samples * y[i]
      }
      
      total_grad_w <- total_grad_w + grad_w
      total_grad_b <- total_grad_b + grad_b
    }
    
    # Update weights and bias
    w_new <- w - learning_rate * total_grad_w / n_samples
    b_new <- b - learning_rate * total_grad_b / n_samples
    
    # Check convergence
    if (sqrt(sum((w_new - w)^2) + (b_new - b)^2) < tol) {
      break
    }
    
    w <- w_new
    b <- b_new
  }
  
  return(list(
    weights = w,
    bias = b,
    iterations = iter
  ))
}

#' SVM Prediction Function (R Implementation)
#' 
#' @description Makes predictions using a trained SVM model (Pure R)
#' @param model A trained SVM model from svm_fit_r()
#' @param X A numeric matrix of features to predict
#' @return A list containing:
#' \itemize{
#'   \item predictions: Predicted labels (-1 or 1)
#'   \item scores: Raw scores before thresholding
#' }
#' @export
#' @examples
#' # Generate sample data
#' set.seed(123)
#' X_train <- matrix(rnorm(100), ncol = 2)
#' y_train <- ifelse(X_train[,1] + X_train[,2] > 0, 1, -1)
#' X_test <- matrix(rnorm(20), ncol = 2)
#' 
#' # Train and predict
#' model <- svm_fit_r(X_train, y_train)
#' predictions <- svm_predict_r(model, X_test)
svm_predict_r <- function(model, X) {
  if (!is.matrix(X)) stop("X must be a matrix")
  if (!all(c("weights", "bias") %in% names(model))) {
    stop("model must contain 'weights' and 'bias' elements")
  }
  
  # Calculate scores
  scores <- X %*% model$weights + model$bias
  
  # Predict labels
  predictions <- ifelse(scores >= 0, 1, -1)
  
  return(list(
    predictions = predictions,
    scores = scores
  ))
}

#' Linear Kernel Matrix Computation (R Implementation)
#' 
#' @description Computes the linear kernel matrix using pure R implementation
#' @param X1 First matrix (n1 x p)
#' @param X2 Second matrix (n2 x p)
#' @return Kernel matrix (n1 x n2)
#' @export
#' @examples
#' X1 <- matrix(rnorm(20), ncol = 2)
#' X2 <- matrix(rnorm(30), ncol = 2)
#' kernel <- linear_kernel_r(X1, X2)
linear_kernel_r <- function(X1, X2) {
  if (!is.matrix(X1) || !is.matrix(X2)) {
    stop("Both inputs must be matrices")
  }
  if (ncol(X1) != ncol(X2)) {
    stop("Matrices must have same number of columns")
  }
  
  # Pure R implementation using matrix multiplication
  # Linear kernel: K = X1 %*% t(X2)
  K <- X1 %*% t(X2)
  
  return(K)
}

#' Linear Kernel Matrix Computation - Loop Version (R Implementation)
#' 
#' @description Computes the linear kernel matrix using triple loops in R
#' This version is algorithmically equivalent to the C++ version for comparison
#' @param X1 First matrix (n1 x p)
#' @param X2 Second matrix (n2 x p)
#' @return Kernel matrix (n1 x n2)
#' @export
#' @examples
#' X1 <- matrix(rnorm(20), ncol = 2)
#' X2 <- matrix(rnorm(30), ncol = 2)
#' kernel <- linear_kernel_r_loop(X1, X2)
linear_kernel_r_loop <- function(X1, X2) {
  if (!is.matrix(X1) || !is.matrix(X2)) {
    stop("Both inputs must be matrices")
  }
  if (ncol(X1) != ncol(X2)) {
    stop("Matrices must have same number of columns")
  }
  
  n1 <- nrow(X1)
  n2 <- nrow(X2)
  p <- ncol(X1)
  
  # Initialize result matrix
  K <- matrix(0, nrow = n1, ncol = n2)
  
  # Triple loop implementation (same algorithm as C++)
  for (i in 1:n1) {
    for (j in 1:n2) {
      sum_val <- 0
      for (k in 1:p) {
        sum_val <- sum_val + X1[i, k] * X2[j, k]
      }
      K[i, j] <- sum_val
    }
  }
  
  return(K)
}

#' Times Two Function (C++ Implementation)
#' 
#' @description Multiplies a vector by two using C++
#' @param x A numeric vector
#' @return A numeric vector with each element multiplied by 2
#' @export
times_two_cpp <- function(x) {
  if (!is.numeric(x)) stop("x must be numeric")
  timesTwo(x)
}

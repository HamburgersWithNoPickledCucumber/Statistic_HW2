# Programming Assignment Starter
# Part I: Regression Workflow
# Data set: Wage (ISLR)
#
# This file is only a starter. You should complete the analysis,
# add your own comments, and move the final code into your PDF report.
# Do not submit this script separately unless your instructor explicitly asks for it.

# Optional packages you may find useful:
# install.packages(c("splines", "mgcv", "glmnet", "rpart", "rpart.plot",
#                    "randomForest", "gbm", "leaps"))

set.seed(2026)

# ----------------------------
# 1. Load data from URL
# ----------------------------
wage_url <- "https://vincentarelbundock.github.io/Rdatasets/csv/ISLR/Wage.csv"
wage <- read.csv(wage_url)

# Rdatasets includes a row-index column named X. Remove it.
wage <- subset(wage, select = -X)

# Convert all character columns to factors.
char_cols <- names(wage)[sapply(wage, is.character)]
wage[char_cols] <- lapply(wage[char_cols], factor)

# Quick checks
str(wage)
summary(wage)

# ----------------------------
# 2. Train / test split
# ----------------------------
n <- nrow(wage)
train_id <- sample(seq_len(n), size = floor(0.70 * n))
train <- wage[train_id, ]
test  <- wage[-train_id, ]

# ----------------------------
# 3. Helper metrics
# ----------------------------
rmse <- function(truth, pred) sqrt(mean((truth - pred)^2))
mae  <- function(truth, pred) mean(abs(truth - pred))
rsq  <- function(truth, pred) 1 - sum((truth - pred)^2) / sum((truth - mean(truth))^2)

# --ion, data = train)

# ----------------------------
# 5. Baseline linear regression
# ----------------------------------------------
# 4. Exploratory data analysis
# ----------------------------
# TODO:
# (a) Create at least two plots.
# (b) At least one plot must focus on age and wage.
# (c) Write a short interpretation in your report.

# Example placeholders:
# plot(train$age, train$wage, pch = 16, cex = 0.5)
# boxplot(wage ~ educat--------
# TODO:
# Fit an additive linear model. Suggested variables include:
# year, age, education, jobclass, health, health_ins, maritl, race
#
# Example placeholder:
# fit_lm <- lm(wage ~ year + age + education + jobclass + health + health_ins,
#              data = train)
# summary(fit_lm)
#
# pred_lm_train <- predict(fit_lm, newdata = train)
# pred_lm_test  <- predict(fit_lm, newdata = test)
#
# data.frame(
#   model = "Baseline LM",
#   train_rmse = rmse(train$wage, pred_lm_train),
#   test_rmse  = rmse(test$wage, pred_lm_test),
#   test_mae   = mae(test$wage, pred_lm_test),
#   test_rsq   = rsq(test$wage, pred_lm_test)
# )

# ----------------------------
# 6. Model selection or regularization
# ----------------------------
# TODO:
# Choose at least one Chapter 6 method:
# - forward selection
# - backward selection
# - ridge regression
# - lasso
#
# Important:
# - tune using the training data only
# - if you use cross-validation, keep the test set untouched
#
# Suggested packages:
# - leaps for subset selection
# - glmnet for ridge or lasso
#
# Place your code below.

# ----------------------------
# 7. Nonlinear modeling for age
# ----------------------------
# TODO:
# Compare at least three nonlinear choices for age using 10-fold CV
# on the training set. Acceptable examples:
# - linear age term
# - polynomial age term
# - step function for age
# - natural spline for age
# - smoothing spline
# - GAM
#
# Keep the rest of the model reasonably comparable.
# Visualize the final selected age effect in your report.

# Example placeholders:
# fit_poly   <- lm(wage ~ poly(age, 3) + year + education, data = train)
# fit_ns     <- 
# Suggested packages:
# - splines
# - mgcv
#lm(wage ~ ns(age, df = 5) + year + education, data = train)
# fit_gam    <- mgcv::gam(wage ~ s(age, k = 8) + year + education, data = train)

# ----------------------------
# 8. Tree-based regression
# ----------------------------
# TODO:
# Fit
# (a) one regression tree
# (b) one ensemble model
#
# Acceptable ensemble choices:
# - bagging
# - random forest
# - boosting
#
# Suggested packages:
# - rpart or tree
# - randomForest
# - gbm
#
# Remember to tune complexity using the training data only.

# Example note:
# Bagging can be approximated with randomForest by setting mtry
# equal to the full number of predictors after preprocessing.

# ----------------------------
# 9. Final comparison table
# ----------------------------
# TODO:
# Create one final table summarizing all fitted regression models.
# At minimum, compare:
# - baseline linear model
# - model selection / regularization model
# - selected nonlinear model
# - regression tree
# - one ensemble tree model
#
# Include train / CV / test metrics as appropriate.

# ----------------------------
# 10. Final comments
# ----------------------------
# TODO:
# In the report, explain:
# - Which model was most interpretable?
# - Which model predicted best?
# - Where do you see a bias-variance trade-off?